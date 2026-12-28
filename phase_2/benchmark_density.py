"""
Florence-2 DETR NAR — Same-GPU Object-Density-Stratified Benchmark (Gap #1 & #2)
================================================================================
Compares autoregressive Florence-2-base (<OD>) vs. non-autoregressive
Florence-2 + DN-DETR NAR head (best_phase2.pth) on the SAME single GPU,
under identical precision, attention implementation, and batch_size=1.

Outputs:
  - Unified class-agnostic mAP (native COCO pixel coords) for AR and NAR
  - 80-class category-aware reference mAP + dropped-box fraction for AR
  - Density-stratified latency & FPS across strata: 1-5, 6-15, >15 GT boxes
  - Linear regression / Pearson r of latency_ms vs. GT count K
  - Aggregated JSON (density_benchmark_results.json) & per-image CSV
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from config import CFG
from model import FlorenceModel
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from scipy import stats as scipy_stats
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor

STRATA_ORDER = ["1-5", "6-15", ">15"]


def assign_stratum(gt_count: int) -> str:
    if gt_count <= 5:
        return "1-5"
    if gt_count <= 15:
        return "6-15"
    return ">15"


def match_coco_category(label: str, cat_dict: dict[str, int]) -> int | None:
    """Fuzzy-match Florence-2 text label to an 80-class COCO category id."""
    norm = label.lower().strip()
    if norm in cat_dict:
        return cat_dict[norm]
    for name, cid in cat_dict.items():
        if name in norm or norm in name:
            return cid
    return None


def select_precision(device: torch.device, requested: str = "auto") -> tuple[torch.dtype, str]:
    """Select identical precision for both AR and NAR."""
    if device.type != "cuda":
        return torch.float32, "float32"
    major, _minor = torch.cuda.get_device_capability(device)
    if requested == "bf16":
        return torch.bfloat16, "bfloat16"
    if requested == "fp16":
        return torch.float16, "float16"
    if major >= 8:
        return torch.bfloat16, "bfloat16"
    return torch.float16, "float16"


def load_coco_records(inst_json: str, img_dir: str, max_samples: int = 0) -> dict[str, Any]:
    """Load COCO val2017 records with >=1 non-crowd GT box in deterministic sorted image_id order."""
    with open(inst_json, "r", encoding="utf-8") as f:
        inst = json.load(f)

    id2img = {im["id"]: im for im in inst["images"]}
    catname_to_id = {c["name"]: c["id"] for c in inst["categories"]}
    categories_80 = [{"id": c["id"], "name": c["name"]} for c in inst["categories"]]

    img2anns: dict[int, list[dict[str, Any]]] = {}
    for ann in inst["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        bbox = ann["bbox"]
        if bbox[2] < 1 or bbox[3] < 1:
            continue
        if ann["image_id"] not in id2img:
            continue
        img2anns.setdefault(ann["image_id"], []).append(ann)

    records = []
    img_root = Path(img_dir)
    for img_id in sorted(img2anns.keys()):
        im = id2img[img_id]
        anns = img2anns[img_id]
        records.append({
            "image_id": int(img_id),
            "file_name": im["file_name"],
            "img_path": str(img_root / im["file_name"]),
            "width": int(im["width"]),
            "height": int(im["height"]),
            "annotations": anns,
            "gt_count": len(anns),
            "stratum": assign_stratum(len(anns)),
        })

    if max_samples > 0 and len(records) > max_samples:
        records = records[:max_samples]

    return {
        "records": records,
        "catname_to_id": catname_to_id,
        "categories_80": categories_80,
    }


def build_stratified_indices(records: list[dict[str, Any]], per_stratum: int = 300, seed: int = 42) -> list[int]:
    """Deterministic stratified indices: ALL >15 images + up to per_stratum from 1-5 and 6-15."""
    rng = np.random.default_rng(seed)
    by_stratum: dict[str, list[int]] = {s: [] for s in STRATA_ORDER}
    for idx, rec in enumerate(records):
        by_stratum[rec["stratum"]].append(idx)

    selected: list[int] = []
    for s in STRATA_ORDER:
        idxs = by_stratum[s]
        if s == ">15" or len(idxs) <= per_stratum:
            selected.extend(idxs)
        else:
            chosen = rng.choice(idxs, size=per_stratum, replace=False)
            selected.extend(sorted(int(x) for x in chosen))
    return sorted(selected)


def compute_coco_metrics(
    images: list[dict[str, Any]],
    gt_annotations: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    categories: list[dict[str, Any]],
) -> dict[str, float]:
    """Run pycocotools COCOeval and return full standard metrics (x100)."""
    keys = ["mAP", "AP50", "AP75", "AP_S", "AP_M", "AP_L", "AR100"]
    if not predictions or not gt_annotations:
        return {k: 0.0 for k in keys}

    coco_gt = COCO()
    coco_gt.dataset = {
        "images": images,
        "annotations": gt_annotations,
        "categories": categories,
    }
    coco_gt.createIndex()
    coco_dt = coco_gt.loadRes(predictions)
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.params.imgIds = sorted(im["id"] for im in images)
    ev.params.catIds = sorted(c["id"] for c in categories)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()

    return {
        "mAP": float(ev.stats[0]) * 100.0,
        "AP50": float(ev.stats[1]) * 100.0,
        "AP75": float(ev.stats[2]) * 100.0,
        "AP_S": float(ev.stats[3]) * 100.0,
        "AP_M": float(ev.stats[4]) * 100.0,
        "AP_L": float(ev.stats[5]) * 100.0,
        "AR100": float(ev.stats[8]) * 100.0,
    }


def summarize_latencies(values_ms: list[float]) -> dict[str, float]:
    if not values_ms:
        return {}
    arr = np.asarray(values_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "n_images": int(arr.size),
        "mean_ms": mean_ms,
        "std_ms": float(arr.std()),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "fps": float(1000.0 / mean_ms) if mean_ms > 0 else 0.0,
    }


def compute_scaling_regression(k_vals: list[int], y_vals: list[float]) -> dict[str, float]:
    if len(k_vals) < 3:
        return {}
    x = np.asarray(k_vals, dtype=np.float64)
    y = np.asarray(y_vals, dtype=np.float64)
    if np.std(x) == 0 or np.std(y) == 0:
        return {"slope": 0.0, "intercept": float(y.mean()), "r": 0.0, "r2": 0.0, "p_value": 1.0}
    res = scipy_stats.linregress(x, y)
    return {
        "slope": float(res.slope),
        "intercept": float(res.intercept),
        "r": float(res.rvalue),
        "r2": float(res.rvalue ** 2),
        "p_value": float(res.pvalue),
    }


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _load_image(path: str) -> Image.Image:
    with Image.open(path) as f:
        return f.convert("RGB")


@torch.inference_mode()
def run_ar_benchmark(
    records: list[dict[str, Any]],
    indices: list[int],
    catname_to_id: dict[str, int],
    model_id: str,
    device: torch.device,
    dtype: torch.dtype,
    attn_impl: str,
    num_beams: int,
    max_new_tokens: int,
    warmup: int,
) -> dict[str, Any]:
    """Run Florence-2-base <OD> AR inference at batch_size=1 on the target indices."""
    print(f"\n{'='*70}")
    print(f"  AR BASELINE (<OD>, num_beams={num_beams}, n={len(indices)}, dtype={dtype}, attn={attn_impl})")
    print(f"{'='*70}")

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            torch_dtype=dtype,
            attn_implementation=attn_impl,
        ).to(device)
        used_attn = attn_impl
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"  [WARN] attn_implementation={attn_impl!r} failed ({exc}); falling back to 'eager'")
        used_attn = "eager"
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            torch_dtype=dtype,
            attn_implementation="eager",
        ).to(device)
    model.eval()

    # Warmup on >=10 real images (not timed)
    n_warmup = min(max(warmup, 10), len(indices))
    for w_i in range(n_warmup):
        rec = records[indices[w_i]]
        img = _load_image(rec["img_path"])
        inputs = processor(text="<OD>", images=img, return_tensors="pt")
        pv = inputs["pixel_values"].to(device, dtype=dtype)
        iids = inputs["input_ids"].to(device)
        with torch.amp.autocast(device.type, enabled=(device.type == "cuda"), dtype=dtype):
            _ = model.generate(
                input_ids=iids,
                pixel_values=pv,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                do_sample=False,
                early_stopping=True,
            )
    _sync(device)

    per_image: dict[int, dict[str, Any]] = {}
    preds_agnostic: list[dict[str, Any]] = []
    preds_80cls: list[dict[str, Any]] = []
    total_parsed_boxes = 0
    dropped_unmatched_boxes = 0

    for idx in tqdm(indices, desc=f"AR <OD> beams={num_beams}"):
        rec = records[idx]
        img = _load_image(rec["img_path"])
        orig_w, orig_h = img.size
        inputs = processor(text="<OD>", images=img, return_tensors="pt")
        pv = inputs["pixel_values"].to(device, dtype=dtype)
        iids = inputs["input_ids"].to(device)
        attn_mask = inputs.get("attention_mask")
        if attn_mask is not None:
            attn_mask = attn_mask.to(device)

        _sync(device)
        t0 = time.perf_counter()
        with torch.amp.autocast(device.type, enabled=(device.type == "cuda"), dtype=dtype):
            gen_ids = model.generate(
                input_ids=iids,
                pixel_values=pv,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                do_sample=False,
                early_stopping=True,
            )
        _sync(device)
        t_model_end = time.perf_counter()

        text = processor.batch_decode(gen_ids, skip_special_tokens=False)[0]
        parsed = processor.post_process_generation(
            text, task="<OD>", image_size=(orig_w, orig_h)
        )
        t_e2e_end = time.perf_counter()

        model_ms = (t_model_end - t0) * 1000.0
        e2e_ms = (t_e2e_end - t0) * 1000.0
        t_gen = int(gen_ids.shape[1])

        od_data = parsed.get("<OD>", {})
        bboxes = od_data.get("bboxes", [])
        labels = od_data.get("labels", [])

        n_valid_boxes = 0
        for box_idx, (bbox, label) in enumerate(zip(bboxes, labels)):
            x1, y1, x2, y2 = bbox
            w = float(x2 - x1)
            h = float(y2 - y1)
            if w <= 0 or h <= 0:
                continue
            n_valid_boxes += 1
            total_parsed_boxes += 1
            score = max(0.01, 1.0 - box_idx / max(len(bboxes), 1))

            preds_agnostic.append({
                "image_id": rec["image_id"],
                "category_id": 0,
                "bbox": [float(x1), float(y1), w, h],
                "score": round(float(score), 4),
            })

            cat_id = match_coco_category(label, catname_to_id)
            if cat_id is None:
                dropped_unmatched_boxes += 1
            else:
                preds_80cls.append({
                    "image_id": rec["image_id"],
                    "category_id": int(cat_id),
                    "bbox": [float(x1), float(y1), w, h],
                    "score": round(float(score), 4),
                })

        per_image[rec["image_id"]] = {
            "model_ms": model_ms,
            "e2e_ms": e2e_ms,
            "tokens": t_gen,
            "boxes": n_valid_boxes,
            "gt_count": rec["gt_count"],
            "stratum": rec["stratum"],
        }

    del model, processor
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    dropped_fraction = (
        float(dropped_unmatched_boxes / total_parsed_boxes) if total_parsed_boxes > 0 else 0.0
    )
    return {
        "attn_implementation": used_attn,
        "per_image": per_image,
        "preds_agnostic": preds_agnostic,
        "preds_80cls": preds_80cls,
        "total_parsed_boxes": total_parsed_boxes,
        "dropped_unmatched_boxes": dropped_unmatched_boxes,
        "dropped_fraction": dropped_fraction,
    }


@torch.inference_mode()
def run_nar_benchmark(
    records: list[dict[str, Any]],
    indices: list[int],
    ckpt_path: str,
    model_id: str,
    device: torch.device,
    dtype: torch.dtype,
    attn_impl: str,
    warmup: int,
    score_thresh: float = 0.001,
) -> dict[str, Any]:
    """Run FlorenceModel + DETR NAR inference at batch_size=1 on the target indices."""
    print(f"\n{'='*70}")
    print(f"  NAR MODEL (best_phase2.pth, n={len(indices)}, dtype={dtype}, attn={attn_impl})")
    print(f"{'='*70}")

    cfg = {**CFG, "MODEL_ID": model_id}
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    num_image_tokens = processor.image_processor.image_seq_length
    try:
        base = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            torch_dtype=dtype,
            attn_implementation=attn_impl,
        )
        used_attn = attn_impl
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"  [WARN] attn_implementation={attn_impl!r} failed ({exc}); falling back to 'eager'")
        used_attn = "eager"
        base = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            torch_dtype=dtype,
            attn_implementation="eager",
        )
    text_hidden = base.config.text_config.d_model
    model = FlorenceModel(base, cfg, num_image_tokens=num_image_tokens, text_hidden=text_hidden)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"  Loaded checkpoint: {ckpt_path} (missing={len(missing)}, unexpected={len(unexpected)})")
    del ckpt, sd
    gc.collect()

    model = model.to(device=device, dtype=dtype)
    model.eval()

    # Warmup on >=10 real images (not timed)
    n_warmup = min(max(warmup, 10), len(indices))
    for w_i in range(n_warmup):
        rec = records[indices[w_i]]
        img = _load_image(rec["img_path"])
        inputs = processor(text="<CAPTION>", images=img, return_tensors="pt")
        pv = inputs["pixel_values"].to(device, dtype=dtype)
        with torch.amp.autocast(device.type, enabled=(device.type == "cuda"), dtype=dtype):
            _ = model.predict_boxes(pv)
    _sync(device)

    per_image: dict[int, dict[str, Any]] = {}
    preds_agnostic_native: list[dict[str, Any]] = []
    preds_agnostic_1000: list[dict[str, Any]] = []

    for idx in tqdm(indices, desc="NAR DETR"):
        rec = records[idx]
        img = _load_image(rec["img_path"])
        orig_w, orig_h = img.size
        inputs = processor(text="<CAPTION>", images=img, return_tensors="pt")
        pv = inputs["pixel_values"].to(device, dtype=dtype)

        _sync(device)
        t0 = time.perf_counter()
        with torch.amp.autocast(device.type, enabled=(device.type == "cuda"), dtype=dtype):
            logits, pred_xyxy = model.predict_boxes(pv)
        _sync(device)
        t_model_end = time.perf_counter()

        fg_scores = logits[0, :, 0].sigmoid().float().cpu().numpy()
        boxes_norm = pred_xyxy[0].float().cpu().numpy()
        keep = fg_scores > score_thresh
        kept_scores = fg_scores[keep]
        kept_boxes = boxes_norm[keep]
        native_xywh = np.empty_like(kept_boxes)
        if kept_boxes.size > 0:
            native_xywh[:, 0] = kept_boxes[:, 0] * orig_w
            native_xywh[:, 1] = kept_boxes[:, 1] * orig_h
            native_xywh[:, 2] = (kept_boxes[:, 2] - kept_boxes[:, 0]) * orig_w
            native_xywh[:, 3] = (kept_boxes[:, 3] - kept_boxes[:, 1]) * orig_h
        t_e2e_end = time.perf_counter()

        model_ms = (t_model_end - t0) * 1000.0
        e2e_ms = (t_e2e_end - t0) * 1000.0

        for s_val, box_n, box_raw in zip(kept_scores, native_xywh, kept_boxes):
            w_px, h_px = float(box_n[2]), float(box_n[3])
            if w_px > 0 and h_px > 0:
                preds_agnostic_native.append({
                    "image_id": rec["image_id"],
                    "category_id": 0,
                    "bbox": [float(box_n[0]), float(box_n[1]), w_px, h_px],
                    "score": float(s_val),
                })
            w_1k = float((box_raw[2] - box_raw[0]) * 1000.0)
            h_1k = float((box_raw[3] - box_raw[1]) * 1000.0)
            if w_1k > 0 and h_1k > 0:
                preds_agnostic_1000.append({
                    "image_id": rec["image_id"],
                    "category_id": 0,
                    "bbox": [
                        float(box_raw[0] * 1000.0),
                        float(box_raw[1] * 1000.0),
                        w_1k,
                        h_1k,
                    ],
                    "score": float(s_val),
                })

        per_image[rec["image_id"]] = {
            "model_ms": model_ms,
            "e2e_ms": e2e_ms,
            "gt_count": rec["gt_count"],
            "stratum": rec["stratum"],
        }

    del model, processor
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "attn_implementation": used_attn,
        "per_image": per_image,
        "preds_agnostic_native": preds_agnostic_native,
        "preds_agnostic_1000": preds_agnostic_1000,
    }


def build_gt_dicts(
    records: list[dict[str, Any]], indices: list[int]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build native-pixel GT (agnostic & 80-class) and 1000x1000 reference GT."""
    images_native = []
    images_1000 = []
    gt_agnostic_native = []
    gt_80cls_native = []
    gt_agnostic_1000 = []
    aid = 1
    for idx in indices:
        rec = records[idx]
        w, h = rec["width"], rec["height"]
        images_native.append({"id": rec["image_id"], "width": w, "height": h})
        images_1000.append({"id": rec["image_id"], "width": 1000, "height": 1000})
        for ann in rec["annotations"]:
            bx, by, bw, bh = ann["bbox"]
            area = float(ann.get("area", bw * bh))
            gt_agnostic_native.append({
                "id": aid,
                "image_id": rec["image_id"],
                "category_id": 0,
                "bbox": [float(bx), float(by), float(bw), float(bh)],
                "area": area,
                "iscrowd": 0,
            })
            gt_80cls_native.append({
                "id": aid,
                "image_id": rec["image_id"],
                "category_id": int(ann["category_id"]),
                "bbox": [float(bx), float(by), float(bw), float(bh)],
                "area": area,
                "iscrowd": 0,
            })
            bx_1k = (bx / w) * 1000.0
            by_1k = (by / h) * 1000.0
            bw_1k = (bw / w) * 1000.0
            bh_1k = (bh / h) * 1000.0
            gt_agnostic_1000.append({
                "id": aid,
                "image_id": rec["image_id"],
                "category_id": 0,
                "bbox": [float(bx_1k), float(by_1k), float(bw_1k), float(bh_1k)],
                "area": float(bw_1k * bh_1k),
                "iscrowd": 0,
            })
            aid += 1
    return images_native, images_1000, gt_agnostic_native, gt_80cls_native, gt_agnostic_1000


def aggregate_latency_by_stratum(
    per_image: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for stratum in STRATA_ORDER + ["overall"]:
        if stratum == "overall":
            items = list(per_image.values())
        else:
            items = [v for v in per_image.values() if v["stratum"] == stratum]
        out[stratum] = {
            "model_ms": summarize_latencies([x["model_ms"] for x in items]),
            "e2e_ms": summarize_latencies([x["e2e_ms"] for x in items]),
        }
        if items and "tokens" in items[0]:
            toks = np.asarray([x["tokens"] for x in items], dtype=np.float64)
            out[stratum]["tokens"] = {
                "mean": float(toks.mean()),
                "std": float(toks.std()),
                "median": float(np.median(toks)),
                "p95": float(np.percentile(toks, 95)),
                "min": int(toks.min()),
                "max": int(toks.max()),
            }

    k_vals = [v["gt_count"] for v in per_image.values()]
    out["scaling_model_ms_vs_k"] = compute_scaling_regression(
        k_vals, [v["model_ms"] for v in per_image.values()]
    )
    out["scaling_e2e_ms_vs_k"] = compute_scaling_regression(
        k_vals, [v["e2e_ms"] for v in per_image.values()]
    )
    if per_image and "tokens" in next(iter(per_image.values())):
        out["scaling_tokens_vs_k"] = compute_scaling_regression(
            k_vals, [v["tokens"] for v in per_image.values()]
        )
    return out


def compute_speedups(
    ar_stats: dict[str, Any], nar_stats: dict[str, Any]
) -> dict[str, dict[str, float]]:
    speedups: dict[str, dict[str, float]] = {}
    for stratum in STRATA_ORDER + ["overall"]:
        ar_m = ar_stats.get(stratum, {}).get("model_ms", {}).get("mean_ms", 0.0)
        nar_m = nar_stats.get(stratum, {}).get("model_ms", {}).get("mean_ms", 0.0)
        ar_e = ar_stats.get(stratum, {}).get("e2e_ms", {}).get("mean_ms", 0.0)
        nar_e = nar_stats.get(stratum, {}).get("e2e_ms", {}).get("mean_ms", 0.0)
        speedups[stratum] = {
            "model_speedup": float(ar_m / nar_m) if nar_m > 0 else 0.0,
            "e2e_speedup": float(ar_e / nar_e) if nar_e > 0 else 0.0,
        }
    return speedups


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Same-GPU Object-Density-Stratified Benchmark (AR <OD> vs DETR NAR)"
    )
    data_root = os.environ.get("DATA_ROOT", "./data")
    parser.add_argument("--ckpt", type=str, default="phase_2/best_phase2.pth")
    parser.add_argument("--model_id", type=str, default=CFG["MODEL_ID"])
    parser.add_argument("--coco_val_img", type=str, default=f"{data_root}/coco2017/val2017")
    parser.add_argument(
        "--coco_val_inst",
        type=str,
        default=f"{data_root}/coco2017/annotations/instances_val2017.json",
    )
    parser.add_argument("--max_samples", type=int, default=0, help="0 = all 4,952 images")
    parser.add_argument(
        "--beams3_samples",
        type=int,
        default=0,
        help="0 = all evaluated images; >0 = stratified cap per 1-5 & 6-15 strata (+ all >15)",
    )
    parser.add_argument("--skip_beams3", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--attn_implementation", type=str, default="sdpa")
    parser.add_argument("--precision", type=str, default="auto", choices=["auto", "bf16", "fp16"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out_json", type=str, default="docs/results/density_benchmark_results.json"
    )
    parser.add_argument(
        "--out_csv", type=str, default="docs/results/density_per_image_samples.csv"
    )
    parser.add_argument("--allow_cpu", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA GPU required for density benchmark (pass --allow_cpu only for tests).")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype, dtype_name = select_precision(device, args.precision)

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        if device.type == "cuda"
        else 0.0
    )

    data = load_coco_records(args.coco_val_inst, args.coco_val_img, max_samples=args.max_samples)
    records = data["records"]
    full_indices = list(range(len(records)))

    if not records:
        raise RuntimeError(f"No valid COCO val records loaded from {args.coco_val_inst}")

    strata_counts = {s: sum(1 for r in records if r["stratum"] == s) for s in STRATA_ORDER}
    print(f"Loaded {len(records)} COCO val2017 images | Strata counts: {strata_counts}")

    # 1. Run AR num_beams=1 on full evaluated set
    ar_b1 = run_ar_benchmark(
        records=records,
        indices=full_indices,
        catname_to_id=data["catname_to_id"],
        model_id=args.model_id,
        device=device,
        dtype=dtype,
        attn_impl=args.attn_implementation,
        num_beams=1,
        max_new_tokens=args.max_new_tokens,
        warmup=args.warmup,
    )

    # 2. Run AR num_beams=3 (full or stratified subset)
    ar_b3 = None
    b3_indices: list[int] = []
    if not args.skip_beams3:
        if args.beams3_samples > 0:
            b3_indices = build_stratified_indices(
                records, per_stratum=args.beams3_samples, seed=args.seed
            )
        else:
            b3_indices = full_indices
        ar_b3 = run_ar_benchmark(
            records=records,
            indices=b3_indices,
            catname_to_id=data["catname_to_id"],
            model_id=args.model_id,
            device=device,
            dtype=dtype,
            attn_impl=args.attn_implementation,
            num_beams=3,
            max_new_tokens=args.max_new_tokens,
            warmup=args.warmup,
        )

    # 3. Run NAR on full evaluated set
    nar = run_nar_benchmark(
        records=records,
        indices=full_indices,
        ckpt_path=args.ckpt,
        model_id=args.model_id,
        device=device,
        dtype=dtype,
        attn_impl=args.attn_implementation,
        warmup=args.warmup,
    )

    # 4. Compute unified class-agnostic mAP (native pixels) & 80-class AR reference mAP
    imgs_nat, imgs_1k, gt_agn_nat, gt_80_nat, gt_agn_1k = build_gt_dicts(records, full_indices)
    agn_cats = [{"id": 0, "name": "object"}]

    print("\n--- Evaluating Unified Class-Agnostic mAP (Native Pixel Coords) ---")
    nar_map_native = compute_coco_metrics(imgs_nat, gt_agn_nat, nar["preds_agnostic_native"], agn_cats)
    nar_map_1000 = compute_coco_metrics(imgs_1k, gt_agn_1k, nar["preds_agnostic_1000"], agn_cats)
    ar_b1_map_agn = compute_coco_metrics(imgs_nat, gt_agn_nat, ar_b1["preds_agnostic"], agn_cats)
    ar_b1_map_80 = compute_coco_metrics(imgs_nat, gt_80_nat, ar_b1["preds_80cls"], data["categories_80"])

    ar_b3_map_agn = None
    ar_b3_map_80 = None
    if ar_b3 is not None:
        b3_imgs_nat, _, b3_gt_agn_nat, b3_gt_80_nat, _ = build_gt_dicts(records, b3_indices)
        ar_b3_map_agn = compute_coco_metrics(b3_imgs_nat, b3_gt_agn_nat, ar_b3["preds_agnostic"], agn_cats)
        ar_b3_map_80 = compute_coco_metrics(b3_imgs_nat, b3_gt_80_nat, ar_b3["preds_80cls"], data["categories_80"])

    # 5. Aggregate density-stratified latency & speedups
    nar_lat = aggregate_latency_by_stratum(nar["per_image"])
    ar_b1_lat = aggregate_latency_by_stratum(ar_b1["per_image"])
    speedup_b1 = compute_speedups(ar_b1_lat, nar_lat)

    ar_b3_lat = aggregate_latency_by_stratum(ar_b3["per_image"]) if ar_b3 is not None else None
    speedup_b3 = None
    if ar_b3 is not None and ar_b3_lat is not None:
        nar_b3_sub = {
            records[i]["image_id"]: nar["per_image"][records[i]["image_id"]]
            for i in b3_indices
        }
        nar_b3_lat = aggregate_latency_by_stratum(nar_b3_sub)
        speedup_b3 = compute_speedups(ar_b3_lat, nar_b3_lat)

    # 6. Write per-image CSV
    csv_path = Path(args.out_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_fields = [
        "image_id", "file_name", "orig_w", "orig_h", "gt_count", "stratum",
        "nar_model_ms", "nar_e2e_ms",
        "ar_b1_model_ms", "ar_b1_e2e_ms", "ar_b1_tokens", "ar_b1_boxes",
        "ar_b3_model_ms", "ar_b3_e2e_ms", "ar_b3_tokens", "ar_b3_boxes",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for idx in full_indices:
            rec = records[idx]
            iid = rec["image_id"]
            n_row = nar["per_image"][iid]
            b1_row = ar_b1["per_image"][iid]
            b3_row = ar_b3["per_image"].get(iid) if ar_b3 is not None else None
            writer.writerow({
                "image_id": iid,
                "file_name": rec["file_name"],
                "orig_w": rec["width"],
                "orig_h": rec["height"],
                "gt_count": rec["gt_count"],
                "stratum": rec["stratum"],
                "nar_model_ms": f"{n_row['model_ms']:.4f}",
                "nar_e2e_ms": f"{n_row['e2e_ms']:.4f}",
                "ar_b1_model_ms": f"{b1_row['model_ms']:.4f}",
                "ar_b1_e2e_ms": f"{b1_row['e2e_ms']:.4f}",
                "ar_b1_tokens": b1_row["tokens"],
                "ar_b1_boxes": b1_row["boxes"],
                "ar_b3_model_ms": f"{b3_row['model_ms']:.4f}" if b3_row else "",
                "ar_b3_e2e_ms": f"{b3_row['e2e_ms']:.4f}" if b3_row else "",
                "ar_b3_tokens": b3_row["tokens"] if b3_row else "",
                "ar_b3_boxes": b3_row["boxes"] if b3_row else "",
            })

    # 7. Write summary JSON
    summary = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
            "gpu_name": gpu_name,
            "vram_gb": vram_gb,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "precision": dtype_name,
            "requested_attn_implementation": args.attn_implementation,
            "ar_b1_attn_implementation": ar_b1["attn_implementation"],
            "ar_b3_attn_implementation": ar_b3["attn_implementation"] if ar_b3 else None,
            "nar_attn_implementation": nar["attn_implementation"],
            "batch_size": 1,
            "warmup_images": args.warmup,
            "seed": args.seed,
            "n_images_total": len(records),
            "n_images_beams3": len(b3_indices) if ar_b3 else 0,
            "strata_counts": strata_counts,
            "ckpt": args.ckpt,
            "model_id": args.model_id,
        },
        "accuracy": {
            "nar_class_agnostic_native_px": nar_map_native,
            "nar_class_agnostic_1000x1000_ref": nar_map_1000,
            "ar_b1_class_agnostic_native_px": ar_b1_map_agn,
            "ar_b1_80class_ref_native_px": ar_b1_map_80,
            "ar_b1_box_stats": {
                "total_parsed_boxes": ar_b1["total_parsed_boxes"],
                "dropped_unmatched_boxes": ar_b1["dropped_unmatched_boxes"],
                "dropped_fraction": ar_b1["dropped_fraction"],
            },
            "ar_b3_class_agnostic_native_px": ar_b3_map_agn,
            "ar_b3_80class_ref_native_px": ar_b3_map_80,
            "ar_b3_box_stats": {
                "total_parsed_boxes": ar_b3["total_parsed_boxes"],
                "dropped_unmatched_boxes": ar_b3["dropped_unmatched_boxes"],
                "dropped_fraction": ar_b3["dropped_fraction"],
            } if ar_b3 else None,
        },
        "latency": {
            "nar": nar_lat,
            "ar_beams1": ar_b1_lat,
            "ar_beams3": ar_b3_lat,
            "speedup_vs_beams1": speedup_b1,
            "speedup_vs_beams3": speedup_b3,
        },
    }

    json_path = Path(args.out_json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved summary JSON -> {json_path}")
    print(f"Saved per-image CSV -> {csv_path}")
    print("\n=== HEADLINE RESULTS ===")
    print(
        f"NAR native-px class-agnostic mAP={nar_map_native['mAP']:.2f} "
        f"(1000x1000 ref={nar_map_1000['mAP']:.2f}) | "
        f"AR(b=1) class-agnostic mAP={ar_b1_map_agn['mAP']:.2f} "
        f"(80-cls ref={ar_b1_map_80['mAP']:.2f}, dropped={ar_b1['dropped_fraction']*100:.1f}%)"
    )
    for st in STRATA_ORDER + ["overall"]:
        n_m = nar_lat[st]["model_ms"]["mean_ms"]
        a_m = ar_b1_lat[st]["model_ms"]["mean_ms"]
        sp = speedup_b1[st]["model_speedup"]
        print(f"  Stratum {st:<7s}: NAR={n_m:6.2f} ms | AR(b=1)={a_m:7.2f} ms | Speedup={sp:5.2f}x")


if __name__ == "__main__":
    main()
