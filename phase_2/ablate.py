"""
Florence-2 DETR NAR — Reproducible Ablation Study Runner (Gap #5)
===================================================================
Runs three controlled ablation suites on COCO 2017 under identical seeds,
deterministic splits, and hardware-adaptive precision (BF16 on sm>=8.0,
FP16 + GradScaler fallback on sm<8.0):

  Suite 1 (--suite loss_dn):
    1A: vanilla_ce   (cls_loss_type="ce",    use_dn=False, use_pos_embed=True)
    1B: focal_no_dn  (cls_loss_type="focal", use_dn=False, use_pos_embed=True)
    1C: focal_dn     (cls_loss_type="focal", use_dn=True,  use_pos_embed=True)
    -> Logs All-Background Collapse diagnostics (fg_prob_mean, fg_prob_max_mean,
       fg_gt05_per_img) + mAP/AP50/AP75/AR100.

  Suite 2 (--suite pos_embed):
    2A: no_pos_embed   (cls_loss_type="focal", use_dn=True, use_pos_embed=False)
    2B: with_pos_embed (cls_loss_type="focal", use_dn=True, use_pos_embed=True)
        (Automatically reuses Arm 1C when run via --suite all with same budget.)

  Suite 3 (--suite unfreeze):
    Initialized from Phase 1 checkpoint (phase1_florence_detr_ep049_step33340.pt).
    3A: epoch0_unfreeze      (ALL FlorenceModel params unfrozen from Epoch 0, caption=True)
    3B: progressive_unfreeze (4-stage schedule matching phase_2/config.py)
    -> Logs val_mAP, val_AP50, val_AR100, val_CIDEr, grad norms, nan_cap_batches.

Usage:
    python phase_2/ablate.py --suite all
    python phase_2/ablate.py --suite loss_dn --epochs_s12 15 --train_samples 12000
"""
from __future__ import annotations

import argparse
import copy
import csv
import functools
import gc
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from config import CFG
from model import (
    FlorenceModel,
    apply_unfreeze_stage,
    box_cxcywh_to_xyxy,
    build_phase2_optimizer,
)
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm.auto import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    get_cosine_schedule_with_warmup,
)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def detect_amp_setup(device: torch.device) -> tuple[bool, torch.dtype, bool, str]:
    """Return (use_amp, amp_dtype, use_scaler, label)."""
    if device.type != "cuda":
        return False, torch.float32, False, "fp32_cpu"
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8:
        return True, torch.bfloat16, False, "bf16"
    return True, torch.float16, True, "fp16_scaler"


class DeterministicCocoDataset(Dataset):
    """Deterministic COCO 2017 dataset with native dimensions for exact reproducibility."""

    def __init__(
        self,
        inst_json: str,
        cap_json: str,
        img_dir: str,
        max_samples: int = 0,
        seed: int = 42,
        split: str = "train",
    ) -> None:
        with open(inst_json, "r", encoding="utf-8") as f:
            inst = json.load(f)
        with open(cap_json, "r", encoding="utf-8") as f:
            caps = json.load(f)

        id2img = {im["id"]: im for im in inst["images"]}
        id2cat = {c["id"]: c["name"] for c in inst["categories"]}
        img2caps: dict[int, list[str]] = {}
        for c in caps["annotations"]:
            img2caps.setdefault(c["image_id"], []).append(c["caption"])

        img2anns: dict[int, dict[str, Any]] = {}
        for ann in inst["annotations"]:
            im = id2img.get(ann["image_id"])
            if im is None or ann.get("iscrowd", 0):
                continue
            bbox = ann["bbox"]
            if bbox[2] < 1 or bbox[3] < 1:
                continue
            iw, ih = im["width"], im["height"]
            box_norm = (
                bbox[0] / iw,
                bbox[1] / ih,
                min((bbox[0] + bbox[2]) / iw, 1.0),
                min((bbox[1] + bbox[3]) / ih, 1.0),
            )
            iid = int(ann["image_id"])
            if iid not in img2anns:
                img2anns[iid] = {
                    "image_id": iid,
                    "file_name": im["file_name"],
                    "width": int(iw),
                    "height": int(ih),
                    "boxes_norm": [],
                    "boxes_xywh_px": [],
                    "areas_px": [],
                    "categories": [],
                    "all_captions": img2caps.get(iid, ["an image"]),
                }
            img2anns[iid]["boxes_norm"].append(box_norm)
            img2anns[iid]["boxes_xywh_px"].append(
                [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])]
            )
            img2anns[iid]["areas_px"].append(float(ann.get("area", bbox[2] * bbox[3])))
            img2anns[iid]["categories"].append(id2cat.get(ann["category_id"], "object"))

        records = [img2anns[k] for k in sorted(img2anns.keys())]
        if max_samples > 0 and len(records) > max_samples:
            rng = random.Random(seed)
            indices = rng.sample(range(len(records)), max_samples)
            records = [records[i] for i in sorted(indices)]

        self.records = records
        self.img_dir = Path(img_dir)
        del inst, caps, img2anns, id2img, id2cat, img2caps
        gc.collect()
        total_boxes = sum(len(r["boxes_norm"]) for r in self.records)
        print(f"  [COCO {split}] {len(self.records)} images, {total_boxes} boxes (seed={seed})")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.records[idx]
        try:
            with Image.open(self.img_dir / r["file_name"]) as f:
                img = f.convert("RGB")
        except (OSError, ValueError):
            img = Image.new("RGB", (224, 224), (128, 128, 128))
        boxes = torch.tensor(r["boxes_norm"], dtype=torch.float32)
        classes = torch.zeros(len(r["boxes_norm"]), dtype=torch.long)
        return {
            "image_id": r["image_id"],
            "width": r["width"],
            "height": r["height"],
            "image": img,
            "boxes": boxes,
            "boxes_xywh_px": r["boxes_xywh_px"],
            "areas_px": r["areas_px"],
            "classes": classes,
            "all_captions": r["all_captions"],
        }


def ablate_collate_fn(batch: list[dict[str, Any]], processor: Any, max_gt: int = 50) -> dict[str, Any]:
    images = [b["image"] for b in batch]
    captions = [b["all_captions"][0] for b in batch]
    all_captions = [b["all_captions"] for b in batch]
    bsz = len(batch)

    proc = processor(text=["<CAPTION>"] * bsz, images=images, return_tensors="pt", padding=True)
    cap_tok = processor.tokenizer(
        captions,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128,
    )
    labels = cap_tok["input_ids"].clone()
    labels[cap_tok["attention_mask"] == 0] = -100
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is not None:
        labels[labels == pad_id] = -100

    gt_boxes = torch.zeros(bsz, max_gt, 4)
    gt_cls = torch.full((bsz, max_gt), -1, dtype=torch.long)
    for i, b in enumerate(batch):
        n = min(b["boxes"].shape[0], max_gt)
        if n > 0:
            gt_boxes[i, :n] = b["boxes"][:n]
            gt_cls[i, :n] = b["classes"][:n]

    return {
        **proc,
        "labels": labels,
        "gt_boxes": gt_boxes,
        "gt_cls": gt_cls,
        "all_captions": all_captions,
        "image_ids": [b["image_id"] for b in batch],
        "widths": [b["width"] for b in batch],
        "heights": [b["height"] for b in batch],
        "boxes_xywh_px": [b["boxes_xywh_px"] for b in batch],
        "areas_px": [b["areas_px"] for b in batch],
    }


def compute_cider_score(all_cands: list[str], all_refs: list[list[str]]) -> float:
    if not all_cands:
        return 0.0
    try:
        from pycocoevalcap.cider.cider import Cider

        gts = {i: refs for i, refs in enumerate(all_refs)}
        res = {i: [c] for i, c in enumerate(all_cands)}
        score, _ = Cider().compute_score(gts, res)
        return float(score) * 100.0
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"  [WARN] CIDEr failed ({exc})")
        return 0.0


class ShardedMemmap:
    """Read-only view over contiguous [start, end) float16 memmap shards."""

    def __init__(self, shards: list[tuple[int, int, np.memmap]]) -> None:
        self.shards = sorted(shards, key=lambda x: x[0])

    def __getitem__(self, idx: int) -> np.ndarray:
        for start, end, mm in self.shards:
            if start <= idx < end:
                return mm[idx - start]
        raise IndexError(f"Index {idx} out of sharded memmap bounds")


class FrozenVisionFeatureCache:
    """Disk-backed float16 memmap cache of frozen DaViT features for Suite 1/2."""

    def __init__(
        self,
        ds: DeterministicCocoDataset,
        cache_file: Path,
        model_id: str,
        device: torch.device,
        use_amp: bool,
        amp_dtype: torch.dtype,
        batch_size: int = 16,
        num_workers: int = 4,
        shard_start: int = 0,
        shard_end: int = -1,
    ) -> None:
        self.ds = ds
        self.cache_file = cache_file
        total_n = len(ds)
        actual_end = total_n if shard_end < 0 or shard_end > total_n else shard_end
        is_sharded = shard_start > 0 or actual_end < total_n
        if shard_start < 0 or shard_start >= actual_end:
            raise ValueError(f"Invalid shard range [{shard_start}, {actual_end}) for N={total_n}")

        target_file = (
            cache_file.with_name(f"{cache_file.stem}.shard_{shard_start}_{actual_end}.dat")
            if is_sharded
            else cache_file
        )
        meta_file = target_file.with_suffix(".meta.json")
        expected_n = actual_end - shard_start

        if target_file.is_file() and meta_file.is_file():
            with open(meta_file, encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("n") == expected_n:
                self.shape = tuple(meta["shape"])
                self.arr: np.memmap | ShardedMemmap = np.memmap(
                    target_file, dtype=np.float16, mode="r", shape=self.shape
                )
                print(f"  [VT Cache] Reusing {target_file.name} shape={self.shape}")
                return

        if not is_sharded:
            shard_metas = sorted(cache_file.parent.glob(f"{cache_file.stem}.shard_*_*.meta.json"))
            if shard_metas:
                loaded_shards: list[tuple[int, int, np.memmap]] = []
                for sm_path in shard_metas:
                    with open(sm_path, encoding="utf-8") as f:
                        sm = json.load(f)
                    if sm.get("total_n") != total_n:
                        continue
                    dat_path = sm_path.with_suffix(".dat")
                    if dat_path.is_file():
                        mm_s = np.memmap(
                            dat_path, dtype=np.float16, mode="r", shape=tuple(sm["shape"])
                        )
                        loaded_shards.append((int(sm["start"]), int(sm["end"]), mm_s))
                loaded_shards.sort(key=lambda x: x[0])
                if (
                    loaded_shards
                    and loaded_shards[0][0] == 0
                    and loaded_shards[-1][1] == total_n
                    and all(
                        loaded_shards[i][1] == loaded_shards[i + 1][0]
                        for i in range(len(loaded_shards) - 1)
                    )
                ):
                    self.shape = (total_n, loaded_shards[0][2].shape[1], loaded_shards[0][2].shape[2])
                    self.arr = ShardedMemmap(loaded_shards)
                    print(
                        f"  [VT Cache] Reusing {len(loaded_shards)} shards for {cache_file.name} "
                        f"total_n={total_n}"
                    )
                    return

        target_file.parent.mkdir(parents=True, exist_ok=True)
        extract_ds: Dataset = (
            Subset(ds, range(shard_start, actual_end)) if is_sharded else ds
        )
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        base = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True).to(device)
        base.eval()
        vt_mod = base.vision_tower
        loader = DataLoader(
            extract_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=functools.partial(ablate_collate_fn, processor=processor),
        )
        mm: np.memmap | None = None
        offset = 0
        with torch.no_grad():
            for batch in tqdm(loader, desc=f"Extract VT ({target_file.stem})"):
                pv = batch["pixel_values"].to(device)
                with torch.amp.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
                    vt = vt_mod.forward_features_unpool(pv)
                vt_np = vt.half().cpu().numpy()
                if mm is None:
                    self.shape = (expected_n, vt_np.shape[1], vt_np.shape[2])
                    mm = np.memmap(target_file, dtype=np.float16, mode="w+", shape=self.shape)
                bsz = vt_np.shape[0]
                mm[offset : offset + bsz] = vt_np
                offset += bsz
        if mm is not None:
            mm.flush()
        del base, vt_mod, processor, mm
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "n": expected_n,
                    "total_n": total_n,
                    "start": shard_start,
                    "end": actual_end,
                    "shape": list(self.shape),
                },
                f,
            )
        self.arr = np.memmap(target_file, dtype=np.float16, mode="r", shape=self.shape)
        print(f"  [VT Cache] Built {target_file.name} shape={self.shape}")


class CachedVtDataset(Dataset):
    """Wraps DeterministicCocoDataset with pre-extracted frozen DaViT features."""

    def __init__(self, base_ds: DeterministicCocoDataset, vt_memmap: np.memmap) -> None:
        self.base_ds = base_ds
        self.vt = vt_memmap

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.base_ds.records[idx]
        return {
            "image_id": r["image_id"],
            "width": r["width"],
            "height": r["height"],
            "vt": torch.from_numpy(np.array(self.vt[idx])),
            "boxes": torch.tensor(r["boxes_norm"], dtype=torch.float32),
            "boxes_xywh_px": r["boxes_xywh_px"],
            "areas_px": r["areas_px"],
            "classes": torch.zeros(len(r["boxes_norm"]), dtype=torch.long),
        }


def vt_collate_fn(batch: list[dict[str, Any]], max_gt: int = 50) -> dict[str, Any]:
    bsz = len(batch)
    vts = torch.stack([b["vt"] for b in batch], dim=0)
    gt_boxes = torch.zeros(bsz, max_gt, 4)
    gt_cls = torch.full((bsz, max_gt), -1, dtype=torch.long)
    for i, b in enumerate(batch):
        n = min(b["boxes"].shape[0], max_gt)
        if n > 0:
            gt_boxes[i, :n] = b["boxes"][:n]
            gt_cls[i, :n] = b["classes"][:n]
    return {
        "vt": vts,
        "gt_boxes": gt_boxes,
        "gt_cls": gt_cls,
        "image_ids": [b["image_id"] for b in batch],
        "widths": [b["width"] for b in batch],
        "heights": [b["height"] for b in batch],
        "boxes_xywh_px": [b["boxes_xywh_px"] for b in batch],
        "areas_px": [b["areas_px"] for b in batch],
    }


def forward_ground_from_vt(
    model: FlorenceModel,
    vt: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_cls: torch.Tensor,
    training: bool = True,
) -> torch.Tensor:
    if vt.dtype != model.linear_proj[0].weight.dtype and not torch.is_autocast_enabled():
        vt = vt.to(model.linear_proj[0].weight.dtype)
    v_tokens = model.linear_proj(vt)
    if model.use_pos_embed:
        v_tokens = v_tokens + model.pos_embed_generator(vt)
    if training:
        logits, pred_cxcywh, loss_dn = model.detr(
            v_tokens, gt_boxes_xyxy=gt_boxes, gt_cls=gt_cls, training=True
        )
    else:
        logits, pred_cxcywh = model.detr(v_tokens, training=False)
        loss_dn = torch.tensor(0.0, device=vt.device)
    loss_match = model._hungarian_loss(logits, pred_cxcywh, gt_boxes, gt_cls)
    return loss_match + model.cfg.get("LAMBDA_DN", 1.0) * loss_dn


def predict_boxes_from_vt(
    model: FlorenceModel, vt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if vt.dtype != model.linear_proj[0].weight.dtype and not torch.is_autocast_enabled():
        vt = vt.to(model.linear_proj[0].weight.dtype)
    v_tokens = model.linear_proj(vt)
    if model.use_pos_embed:
        v_tokens = v_tokens + model.pos_embed_generator(vt)
    logits, pred_cxcywh = model.detr(v_tokens, training=False)
    return logits, box_cxcywh_to_xyxy(pred_cxcywh)


@torch.no_grad()
def evaluate_ablation_model(
    model: FlorenceModel,
    processor: Any,
    val_ds: Dataset,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    batch_size: int = 16,
    num_workers: int = 2,
    eval_captioning: bool = False,
    eval_beams: int = 3,
) -> dict[str, float]:
    """Evaluate native-px class-agnostic mAP, collapse diagnostics, and optional CIDEr."""
    model.eval()
    is_vt_ds = isinstance(val_ds, CachedVtDataset)
    loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0 if is_vt_ds else num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=vt_collate_fn if is_vt_ds else (lambda b: ablate_collate_fn(b, processor)),
    )

    coco_gt_dict: dict[str, Any] = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 0, "name": "object"}],
    }
    coco_preds: list[dict[str, Any]] = []
    aid = 1

    fg_means: list[float] = []
    fg_maxes: list[float] = []
    fg_gt05_counts: list[int] = []

    all_cands: list[str] = []
    all_refs: list[list[str]] = []

    for batch in tqdm(loader, desc="Eval", leave=False):
        if is_vt_ds:
            vt = batch["vt"].to(device)
            with torch.amp.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
                logits, pred_xyxy = predict_boxes_from_vt(model, vt)
                fg_probs = model.get_fg_probs(logits).float().cpu().numpy()
                pb_norm = pred_xyxy.float().cpu().numpy()
            bsz = vt.size(0)
        else:
            pv = batch["pixel_values"].to(device)
            with torch.amp.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
                logits, pred_xyxy = model.predict_boxes(pv)
                fg_probs = model.get_fg_probs(logits).float().cpu().numpy()
                pb_norm = pred_xyxy.float().cpu().numpy()
            bsz = pv.size(0)

        if eval_captioning and not is_vt_ds:
            iids = batch["input_ids"].to(device)
            amask = batch.get("attention_mask")
            if amask is not None:
                amask = amask.to(device)
            with torch.amp.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
                gen_ids = model.florence.generate(
                    input_ids=iids,
                    pixel_values=pv,
                    attention_mask=amask,
                    max_new_tokens=64,
                    num_beams=eval_beams,
                    early_stopping=True,
                )
            texts = processor.batch_decode(gen_ids, skip_special_tokens=True)
            all_cands.extend(t.replace("<CAPTION>", "").strip() for t in texts)
            all_refs.extend(batch["all_captions"])

        for i in range(bsz):
            img_id = int(batch["image_ids"][i])
            w = int(batch["widths"][i])
            h = int(batch["heights"][i])
            coco_gt_dict["images"].append({"id": img_id, "width": w, "height": h})

            for bx, area in zip(batch["boxes_xywh_px"][i], batch["areas_px"][i]):
                coco_gt_dict["annotations"].append({
                    "id": aid,
                    "image_id": img_id,
                    "category_id": 0,
                    "bbox": bx,
                    "area": area,
                    "iscrowd": 0,
                })
                aid += 1

            fg_i = fg_probs[i]
            pb_i = pb_norm[i]
            fg_means.append(float(fg_i.mean()))
            fg_maxes.append(float(fg_i.max()))
            fg_gt05_counts.append(int((fg_i > 0.5).sum()))

            for q in range(len(fg_i)):
                if fg_i[q] > 0.001:
                    x1 = float(pb_i[q, 0] * w)
                    y1 = float(pb_i[q, 1] * h)
                    bw = float((pb_i[q, 2] - pb_i[q, 0]) * w)
                    bh = float((pb_i[q, 3] - pb_i[q, 1]) * h)
                    if bw > 0 and bh > 0:
                        coco_preds.append({
                            "image_id": img_id,
                            "category_id": 0,
                            "bbox": [x1, y1, bw, bh],
                            "score": float(fg_i[q]),
                        })

    mAP = AP50 = AP75 = AR100 = 0.0
    if coco_preds and coco_gt_dict["annotations"]:
        try:
            coco_gt = COCO()
            coco_gt.dataset = coco_gt_dict
            coco_gt.createIndex()
            coco_dt = coco_gt.loadRes(coco_preds)
            ev = COCOeval(coco_gt, coco_dt, "bbox")
            ev.params.imgIds = sorted(im["id"] for im in coco_gt_dict["images"])
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
            mAP = float(ev.stats[0]) * 100.0
            AP50 = float(ev.stats[1]) * 100.0
            AP75 = float(ev.stats[2]) * 100.0
            AR100 = float(ev.stats[8]) * 100.0
        except (KeyError, RuntimeError, ValueError, ZeroDivisionError) as exc:
            print(f"  [WARN] COCOeval failed: {exc}")

    cider = compute_cider_score(all_cands, all_refs) if eval_captioning else 0.0

    model.train()
    return {
        "mAP": mAP,
        "AP50": AP50,
        "AP75": AP75,
        "AR100": AR100,
        "CIDEr": cider,
        "fg_prob_mean": float(np.mean(fg_means)) if fg_means else 0.0,
        "fg_prob_max_mean": float(np.mean(fg_maxes)) if fg_maxes else 0.0,
        "fg_gt05_per_img": float(np.mean(fg_gt05_counts)) if fg_gt05_counts else 0.0,
    }


def compute_module_grad_stats(mod: torch.nn.Module) -> tuple[float, float, int]:
    """Return (mean_norm, max_norm, nonfinite_param_count) across finite grads."""
    norms: list[float] = []
    nonfinite = 0
    for p in mod.parameters():
        if p.requires_grad and p.grad is not None:
            val = float(p.grad.data.float().norm(2).item())
            if np.isfinite(val):
                norms.append(val)
            else:
                nonfinite += 1
    if not norms:
        return 0.0, 0.0, nonfinite
    return float(np.mean(norms)), float(np.max(norms)), nonfinite


def build_phase1_style_arm_model(
    model_id: str,
    cfg: dict[str, Any],
    device: torch.device,
    cls_loss_type: str,
    use_dn: bool,
    use_pos_embed: bool,
    focal_alpha: float = 0.75,
) -> tuple[Any, FlorenceModel, torch.optim.Optimizer]:
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    nit = processor.image_processor.image_seq_length
    base = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)
    th = base.config.text_config.d_model

    arm_cfg = {
        **cfg,
        "CLS_LOSS_TYPE": cls_loss_type,
        "USE_DN": use_dn,
        "USE_POS_EMBED": use_pos_embed,
        "FOCAL_ALPHA": focal_alpha,
    }
    model = FlorenceModel(base, arm_cfg, num_image_tokens=nit, text_hidden=th).to(device)

    for p in model.florence.parameters():
        p.requires_grad = False
    for p in model.bart_adapter.parameters():
        p.requires_grad = False
    for p in model.linear_proj.parameters():
        p.requires_grad = True
    for p in model.detr.parameters():
        p.requires_grad = True
    model.train_caption = False

    groups = [
        {"params": [p for p in model.detr.parameters() if p.requires_grad], "lr": arm_cfg["LR_DETR"], "name": "detr"},
        {"params": [p for p in model.linear_proj.parameters() if p.requires_grad], "lr": arm_cfg["LR_LINEAR"], "name": "linear"},
    ]
    optim = torch.optim.AdamW(groups, weight_decay=arm_cfg["WEIGHT_DECAY"])
    return processor, model, optim


def build_phase2_style_arm_model(
    model_id: str,
    phase1_ckpt: str,
    cfg: dict[str, Any],
    device: torch.device,
    epoch0_all_unfreeze: bool,
) -> tuple[Any, FlorenceModel, torch.optim.Optimizer]:
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    nit = processor.image_processor.image_seq_length
    base = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)
    th = base.config.text_config.d_model

    model = FlorenceModel(base, cfg, num_image_tokens=nit, text_hidden=th).to(device)
    if not os.path.isfile(phase1_ckpt):
        raise FileNotFoundError(f"Phase 1 checkpoint not found: {phase1_ckpt}")
    ckpt = torch.load(phase1_ckpt, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    print(f"  Loaded Phase 1 ckpt: {phase1_ckpt} (missing={len(missing)}, unexpected={len(unexpected)})")
    del ckpt
    gc.collect()

    if epoch0_all_unfreeze:
        for p in model.parameters():
            p.requires_grad = True
        model.train_caption = True
        if cfg.get("USE_GRAD_CHECKPOINTING", True):
            model.enable_grad_checkpointing(True, bart=True)
            lm = model.florence.language_model
            enc_layers = getattr(getattr(getattr(lm, "model", lm), "encoder", None), "layers", None)
            if enc_layers is not None:
                from torch.utils.checkpoint import checkpoint as _gc

                for layer in enc_layers:
                    if not getattr(layer, "_ckpt_wrapped", False):
                        _orig_fwd = layer.forward

                        def _make_enc_ckpt(orig: Any, lyr: Any) -> Any:
                            def _ckpt_fwd(*args: Any, **kwargs: Any) -> Any:
                                if lyr.training:
                                    return _gc(orig, *args, use_reentrant=False, **kwargs)
                                return orig(*args, **kwargs)

                            return _ckpt_fwd

                        layer.forward = _make_enc_ckpt(_orig_fwd, layer)
                        layer._ckpt_wrapped = True
        optim = build_phase2_optimizer(model, cfg)
        covered = {id(p) for pg in optim.param_groups for p in pg["params"]}
        extra_p = [p for p in model.parameters() if p.requires_grad and id(p) not in covered]
        if extra_p:
            optim.add_param_group({"params": extra_p, "lr": cfg["LR_BART_DEC"], "name": "florence_misc"})
    else:
        stage1 = build_progressive_schedule(16)[0]
        optim = apply_unfreeze_stage(model, stage1, cfg, rebuild_optimizer=True)

    return processor, model, optim


def build_progressive_schedule(total_epochs: int) -> dict[int, dict[str, Any]]:
    """Proportional 4-stage schedule matching phase_2/config.py UNFREEZE_SCHEDULE."""
    q1 = max(1, total_epochs // 4)
    q2 = max(q1 + 1, total_epochs // 2)
    q3 = max(q2 + 1, (3 * total_epochs) // 4)
    return {
        0: {"stage": 1, "desc": "DETR + proj only", "davit_stages": 0, "bart_layers": 0, "lm_head": False, "caption": False},
        q1: {"stage": 2, "desc": "+ DaViT last stage", "davit_stages": 1, "bart_layers": 0, "lm_head": False, "caption": False},
        q2: {"stage": 3, "desc": "+ BART top-2 layers", "davit_stages": 1, "bart_layers": 2, "lm_head": False, "caption": True},
        q3: {"stage": 4, "desc": "+ BART top-4 + lm_head + full caption", "davit_stages": 1, "bart_layers": 4, "lm_head": True, "caption": True},
    }


def get_stage_for_epoch(schedule: dict[int, dict[str, Any]], epoch: int) -> dict[str, Any]:
    current = schedule[0]
    for th in sorted(schedule.keys()):
        if epoch >= th:
            current = schedule[th]
    return current


def run_phase1_ablation_arm(
    arm_name: str,
    suite_name: str,
    cls_loss_type: str,
    use_dn: bool,
    use_pos_embed: bool,
    train_ds: Dataset,
    val_sub_ds: Dataset,
    val_full_ds: Dataset | None,
    args: argparse.Namespace,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    use_scaler: bool,
    out_dir: Path,
) -> dict[str, Any]:
    print(f"\n{'='*70}")
    print(f"  [{suite_name}] ARM: {arm_name} | cls={cls_loss_type} dn={use_dn} pos={use_pos_embed}")
    print(f"{'='*70}")
    set_all_seeds(args.seed)

    arm_cfg = {
        **CFG,
        "MODEL_ID": args.model_id,
        "LR_DETR": args.lr_detr_s12,
        "LR_LINEAR": args.lr_linear_s12,
        "WEIGHT_DECAY": 0.01,
        "MAX_GRAD_NORM": 1.0,
        "LAMBDA_DN": 1.0,
        "FOCAL_ALPHA": args.focal_alpha_s12,
    }
    processor, model, optim = build_phase1_style_arm_model(
        args.model_id,
        arm_cfg,
        device,
        cls_loss_type,
        use_dn,
        use_pos_embed,
        focal_alpha=args.focal_alpha_s12,
    )

    is_vt_train = isinstance(train_ds, CachedVtDataset)
    bs = args.batch_size_s12
    ga = args.grad_accum_s12
    steps_per_ep = max(1, (len(train_ds) // bs) // ga)
    total_steps = max(1, steps_per_ep * args.epochs_s12)
    warmup_steps = max(10, int(0.05 * total_steps))
    scheduler = get_cosine_schedule_with_warmup(optim, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_scaler else None

    csv_path = out_dir / f"ablation_{suite_name}_{arm_name}.csv"
    fields = [
        "epoch", "train_loss", "mAP", "AP50", "AP75", "AR100",
        "fg_prob_mean", "fg_prob_max_mean", "fg_gt05_per_img", "epoch_sec",
    ]
    epoch_rows: list[dict[str, Any]] = []
    best_map = -1.0
    best_ep = -1
    best_state_cpu: dict[str, torch.Tensor] | None = None
    start_epoch = 0

    resume_ckpt_path: Path | None = None
    if getattr(args, "resume_ckpt_dir", ""):
        resume_dir = Path(args.resume_ckpt_dir)
        resume_dir.mkdir(parents=True, exist_ok=True)
        resume_ckpt_path = resume_dir / f"ckpt_{suite_name}_{arm_name}_last.pt"
        if resume_ckpt_path.is_file():
            ckpt = torch.load(resume_ckpt_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model_trainable"], strict=False)
            optim.load_state_dict(ckpt["optim"])
            scheduler.load_state_dict(ckpt["scheduler"])
            if scaler is not None and ckpt.get("scaler") is not None:
                scaler.load_state_dict(ckpt["scaler"])
            start_epoch = int(ckpt["epoch"]) + 1
            best_map = float(ckpt.get("best_map", -1.0))
            best_ep = int(ckpt.get("best_ep", -1))
            best_state_cpu = ckpt.get("best_state_cpu")
            epoch_rows = list(ckpt.get("epoch_rows", []))
            print(f"  [{arm_name}] Resumed from {resume_ckpt_path.name} at epoch {start_epoch}")

    if start_epoch == 0 or not csv_path.is_file():
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()
            for r_prev in epoch_rows:
                csv.DictWriter(f, fieldnames=fields).writerow(r_prev)

    for epoch in range(start_epoch, args.epochs_s12):
        ep_t0 = time.perf_counter()
        model.train()
        g = torch.Generator()
        g.manual_seed(args.seed + epoch)
        loader = DataLoader(
            train_ds,
            batch_size=bs,
            shuffle=True,
            generator=g,
            num_workers=0 if is_vt_train else args.num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
            collate_fn=vt_collate_fn if is_vt_train else (lambda b: ablate_collate_fn(b, processor)),
        )

        tot_loss = 0.0
        n_batches = 0
        optim.zero_grad(set_to_none=True)
        for step, batch in enumerate(tqdm(loader, desc=f"{arm_name} ep{epoch}", leave=False)):
            gb = batch["gt_boxes"].to(device)
            gc_ = batch["gt_cls"].to(device)

            if is_vt_train:
                vt = batch["vt"].to(device)
                with torch.amp.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
                    loss_det = forward_ground_from_vt(model, vt, gb, gc_, training=True)
                    loss = loss_det / ga
            else:
                pv = batch["pixel_values"].to(device)
                with torch.amp.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
                    loss_det = model.forward_ground(pv, gb, gc_, training=True)
                    loss = loss_det / ga

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % ga == 0:
                if scaler is not None:
                    scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], arm_cfg["MAX_GRAD_NORM"]
                )
                if scaler is not None:
                    scaler.step(optim)
                    scaler.update()
                else:
                    optim.step()
                scheduler.step()
                optim.zero_grad(set_to_none=True)

            tot_loss += float(loss_det.item())
            n_batches += 1

        avg_train_loss = tot_loss / max(n_batches, 1)
        val_m = evaluate_ablation_model(
            model, processor, val_sub_ds, device, use_amp, amp_dtype,
            batch_size=args.eval_batch_size, num_workers=args.num_workers, eval_captioning=False,
        )
        ep_sec = time.perf_counter() - ep_t0

        row = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 5),
            "mAP": round(val_m["mAP"], 4),
            "AP50": round(val_m["AP50"], 4),
            "AP75": round(val_m["AP75"], 4),
            "AR100": round(val_m["AR100"], 4),
            "fg_prob_mean": round(val_m["fg_prob_mean"], 6),
            "fg_prob_max_mean": round(val_m["fg_prob_max_mean"], 6),
            "fg_gt05_per_img": round(val_m["fg_gt05_per_img"], 4),
            "epoch_sec": round(ep_sec, 2),
        }
        epoch_rows.append(row)
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(row)

        print(
            f"  [{arm_name}] ep={epoch:02d} loss={avg_train_loss:.4f} "
            f"mAP={val_m['mAP']:.2f} AP50={val_m['AP50']:.2f} AR100={val_m['AR100']:.2f} | "
            f"fg_mean={val_m['fg_prob_mean']:.4f} fg_max={val_m['fg_prob_max_mean']:.4f} "
            f"gt05={val_m['fg_gt05_per_img']:.2f} ({ep_sec:.1f}s)"
        )

        if val_m["mAP"] >= best_map:
            best_map = val_m["mAP"]
            best_ep = epoch
            best_state_cpu = {
                k: v.detach().cpu()
                for k, v in model.state_dict().items()
                if not k.startswith("florence.")
            }

        if resume_ckpt_path is not None:
            torch.save(
                {
                    "epoch": epoch,
                    "model_trainable": {
                        k: v.detach().cpu()
                        for k, v in model.state_dict().items()
                        if not k.startswith("florence.")
                    },
                    "optim": optim.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict() if scaler is not None else None,
                    "best_map": best_map,
                    "best_ep": best_ep,
                    "best_state_cpu": best_state_cpu,
                    "epoch_rows": epoch_rows,
                },
                resume_ckpt_path,
            )

    final_full_metrics = None
    if val_full_ds is not None and len(val_full_ds) > 0:
        if best_state_cpu is not None:
            model.load_state_dict(best_state_cpu, strict=False)
        final_full_metrics = evaluate_ablation_model(
            model, processor, val_full_ds, device, use_amp, amp_dtype,
            batch_size=args.eval_batch_size, num_workers=args.num_workers, eval_captioning=False,
        )
        print(
            f"  [{arm_name}] FULL val2017 (best ep={best_ep}): "
            f"mAP={final_full_metrics['mAP']:.2f}, AP50={final_full_metrics['AP50']:.2f}, "
            f"fg_max={final_full_metrics['fg_prob_max_mean']:.4f}"
        )

    del model, optim, scheduler, best_state_cpu
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "arm": arm_name,
        "config": {
            "cls_loss_type": cls_loss_type,
            "use_dn": use_dn,
            "use_pos_embed": use_pos_embed,
            "focal_alpha": args.focal_alpha_s12 if cls_loss_type == "focal" else None,
            "epochs": args.epochs_s12,
            "batch_size": bs,
            "grad_accum": ga,
            "lr_detr": arm_cfg["LR_DETR"],
            "lr_linear": arm_cfg["LR_LINEAR"],
        },
        "best_epoch": best_ep,
        "best_val_subset_mAP": best_map,
        "final_val_full": final_full_metrics,
        "epochs": epoch_rows,
        "csv_path": str(csv_path),
    }


def run_suite3_arm(
    arm_name: str,
    epoch0_all_unfreeze: bool,
    train_ds: DeterministicCocoDataset,
    val_sub_ds: DeterministicCocoDataset,
    val_full_ds: DeterministicCocoDataset | None,
    args: argparse.Namespace,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    use_scaler: bool,
    out_dir: Path,
) -> dict[str, Any]:
    print(f"\n{'='*70}")
    print(f"  [unfreeze] ARM: {arm_name} | epoch0_all_unfreeze={epoch0_all_unfreeze}")
    print(f"{'='*70}")
    set_all_seeds(args.seed)

    arm_cfg = {
        **CFG,
        "MODEL_ID": args.model_id,
        "LR_DAVIT": 1e-6,
        "LR_BART_DEC": 5e-6,
        "LR_BART_ADAPTER": 5e-5,
        "LR_LINEAR": 5e-5,
        "LR_DETR": 5e-5,
        "WEIGHT_DECAY": 0.01,
        "MAX_GRAD_NORM": 0.5,
        "LAMBDA_CAPTION": 1.0,
        "LAMBDA_GROUND": 1.0,
        "LAMBDA_DN": 1.0,
        "USE_GRAD_CHECKPOINTING": True,
    }
    processor, model, optim = build_phase2_style_arm_model(
        args.model_id, args.phase1_ckpt, arm_cfg, device, epoch0_all_unfreeze
    )

    bs = args.batch_size_s3
    ga = args.grad_accum_s3
    schedule = build_progressive_schedule(args.epochs_s3)
    steps_per_ep = max(1, (len(train_ds) // bs) // ga)
    total_steps = max(1, steps_per_ep * args.epochs_s3)
    warmup_steps = min(500, max(10, int(0.05 * total_steps)))
    scheduler = get_cosine_schedule_with_warmup(optim, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_scaler else None

    csv_path = out_dir / f"ablation_unfreeze_{arm_name}.csv"
    fields = [
        "epoch", "stage", "caption_on", "train_loss_det", "train_loss_cap",
        "val_mAP", "val_AP50", "val_AR100", "val_CIDEr",
        "fg_prob_mean", "fg_prob_max_mean", "fg_gt05_per_img",
        "mean_grad_norm_davit", "max_grad_norm_davit",
        "mean_grad_norm_bart", "max_grad_norm_bart",
        "nan_cap_batches", "grad_overflow_steps", "epoch_sec",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()

    epoch_rows: list[dict[str, Any]] = []
    current_stage = 1 if not epoch0_all_unfreeze else 0
    best_map = -1.0
    best_ep = -1
    best_ckpt_tmp = out_dir / f"_tmp_best_{arm_name}.pt"

    for epoch in range(args.epochs_s3):
        ep_t0 = time.perf_counter()
        if not epoch0_all_unfreeze:
            stg_cfg = get_stage_for_epoch(schedule, epoch)
            if stg_cfg["stage"] != current_stage:
                print(f"\n  [Progressive] Stage {current_stage} -> {stg_cfg['stage']} ({stg_cfg['desc']})")
                optim = apply_unfreeze_stage(model, stg_cfg, arm_cfg, rebuild_optimizer=True)
                if stg_cfg["stage"] >= 2 and arm_cfg["USE_GRAD_CHECKPOINTING"]:
                    model.enable_grad_checkpointing(True, bart=(stg_cfg["stage"] >= 3))
                rem_steps = max(1, steps_per_ep * (args.epochs_s3 - epoch))
                scheduler = get_cosine_schedule_with_warmup(
                    optim, min(warmup_steps, max(1, rem_steps // 4)), rem_steps
                )
                current_stage = stg_cfg["stage"]
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        else:
            current_stage = 0

        model.train()
        g = torch.Generator()
        g.manual_seed(args.seed + epoch)
        loader = DataLoader(
            train_ds,
            batch_size=bs,
            shuffle=True,
            generator=g,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
            collate_fn=lambda b: ablate_collate_fn(b, processor),
        )

        tot_det = 0.0
        tot_cap = 0.0
        n_batches = 0
        nan_cap_batches = 0
        grad_overflow_steps = 0
        davit_max_gn = 0.0
        bart_max_gn = 0.0
        davit_mean_gns: list[float] = []
        bart_mean_gns: list[float] = []

        optim.zero_grad(set_to_none=True)
        for step, batch in enumerate(tqdm(loader, desc=f"{arm_name} ep{epoch}", leave=False)):
            pv = batch["pixel_values"].to(device)
            iid = batch["input_ids"].to(device)
            am = batch["attention_mask"].to(device)
            lb = batch["labels"].to(device)
            gb = batch["gt_boxes"].to(device)
            gc_ = batch["gt_cls"].to(device)

            with torch.amp.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
                lc, ld = model(pv, iid, am, lb, gb, gc_)
                lc_mean = lc.mean()
                ld_mean = ld.mean()
                if model.train_caption and (
                    not torch.isfinite(lc_mean)
                    or (lc_mean.item() == 0.0 and not lc_mean.requires_grad and bool((lb != -100).any()))
                ):
                    nan_cap_batches += 1
                    lc_mean = torch.tensor(0.0, device=device)
                loss = (arm_cfg["LAMBDA_CAPTION"] * lc_mean + arm_cfg["LAMBDA_GROUND"] * ld_mean) / ga

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % ga == 0:
                if scaler is not None:
                    scaler.unscale_(optim)
                dm, dx, d_nf = compute_module_grad_stats(model.florence.vision_tower)
                bm, bx, b_nf = compute_module_grad_stats(model.florence.language_model)
                if d_nf > 0 or b_nf > 0:
                    grad_overflow_steps += 1
                if dx > 0:
                    davit_mean_gns.append(dm)
                    davit_max_gn = max(davit_max_gn, dx)
                if bx > 0:
                    bart_mean_gns.append(bm)
                    bart_max_gn = max(bart_max_gn, bx)

                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], arm_cfg["MAX_GRAD_NORM"]
                )
                if scaler is not None:
                    scaler.step(optim)
                    scaler.update()
                else:
                    optim.step()
                scheduler.step()
                optim.zero_grad(set_to_none=True)

            tot_det += float(ld_mean.item()) if torch.isfinite(ld_mean) else 0.0
            tot_cap += float(lc_mean.item()) if torch.isfinite(lc_mean) else 0.0
            n_batches += 1

        avg_det = tot_det / max(n_batches, 1)
        avg_cap = tot_cap / max(n_batches, 1)
        if device.type == "cuda":
            torch.cuda.empty_cache()

        val_m = evaluate_ablation_model(
            model, processor, val_sub_ds, device, use_amp, amp_dtype,
            batch_size=args.eval_batch_size, num_workers=args.num_workers,
            eval_captioning=True, eval_beams=args.eval_beams,
        )
        ep_sec = time.perf_counter() - ep_t0

        row = {
            "epoch": epoch,
            "stage": current_stage,
            "caption_on": int(model.train_caption),
            "train_loss_det": round(avg_det, 5),
            "train_loss_cap": round(avg_cap, 5),
            "val_mAP": round(val_m["mAP"], 4),
            "val_AP50": round(val_m["AP50"], 4),
            "val_AR100": round(val_m["AR100"], 4),
            "val_CIDEr": round(val_m["CIDEr"], 4),
            "fg_prob_mean": round(val_m["fg_prob_mean"], 6),
            "fg_prob_max_mean": round(val_m["fg_prob_max_mean"], 6),
            "fg_gt05_per_img": round(val_m["fg_gt05_per_img"], 4),
            "mean_grad_norm_davit": round(float(np.mean(davit_mean_gns)) if davit_mean_gns else 0.0, 5),
            "max_grad_norm_davit": round(davit_max_gn, 5),
            "mean_grad_norm_bart": round(float(np.mean(bart_mean_gns)) if bart_mean_gns else 0.0, 5),
            "max_grad_norm_bart": round(bart_max_gn, 5),
            "nan_cap_batches": nan_cap_batches,
            "grad_overflow_steps": grad_overflow_steps,
            "epoch_sec": round(ep_sec, 2),
        }
        epoch_rows.append(row)
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(row)

        print(
            f"  [{arm_name}] ep={epoch:02d} stg={current_stage} det={avg_det:.3f} cap={avg_cap:.3f} | "
            f"mAP={val_m['mAP']:.2f} CIDEr={val_m['CIDEr']:.2f} | "
            f"max_gn(dv={davit_max_gn:.2f}, bart={bart_max_gn:.2f}) nan_cap={nan_cap_batches} ({ep_sec:.1f}s)"
        )

        if val_m["mAP"] >= best_map:
            best_map = val_m["mAP"]
            best_ep = epoch
            if val_full_ds is not None:
                torch.save(model.state_dict(), best_ckpt_tmp)

    final_full_metrics = None
    if val_full_ds is not None and len(val_full_ds) > 0:
        if best_ckpt_tmp.exists():
            sd = torch.load(best_ckpt_tmp, map_location="cpu", weights_only=False)
            model.load_state_dict(sd, strict=False)
            del sd
        final_full_metrics = evaluate_ablation_model(
            model, processor, val_full_ds, device, use_amp, amp_dtype,
            batch_size=args.eval_batch_size, num_workers=args.num_workers, eval_captioning=True,
        )
        print(
            f"  [{arm_name}] FULL val2017 (best ep={best_ep}): "
            f"mAP={final_full_metrics['mAP']:.2f}, CIDEr={final_full_metrics['CIDEr']:.2f}"
        )

    if best_ckpt_tmp.exists():
        best_ckpt_tmp.unlink()

    del model, optim, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "arm": arm_name,
        "config": {
            "epoch0_all_unfreeze": epoch0_all_unfreeze,
            "epochs": args.epochs_s3,
            "batch_size": bs,
            "grad_accum": ga,
            "phase1_ckpt": args.phase1_ckpt,
        },
        "best_epoch": best_ep,
        "best_val_subset_mAP": best_map,
        "final_val_full": final_full_metrics,
        "epochs": epoch_rows,
        "csv_path": str(csv_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Gap #5 Reproducible Ablation Runner")
    data_root = os.environ.get("DATA_ROOT", "./data")
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=["all", "loss_dn", "pos_embed", "unfreeze"],
    )
    parser.add_argument(
        "--arm",
        type=str,
        default="all",
        help="Optional single arm filter (e.g. vanilla_ce, focal_no_dn, focal_dn, no_pos_embed, with_pos_embed, epoch0_unfreeze, progressive_unfreeze)",
    )
    parser.add_argument("--model_id", type=str, default=CFG["MODEL_ID"])
    parser.add_argument(
        "--phase1_ckpt",
        type=str,
        default="phase_1/migration/phase1_florence_detr_ep049_step33340.pt",
    )
    parser.add_argument("--coco_train_img", type=str, default=f"{data_root}/coco2017/train2017")
    parser.add_argument("--coco_val_img", type=str, default=f"{data_root}/coco2017/val2017")
    parser.add_argument(
        "--coco_train_inst",
        type=str,
        default=f"{data_root}/coco2017/annotations/instances_train2017.json",
    )
    parser.add_argument(
        "--coco_val_inst",
        type=str,
        default=f"{data_root}/coco2017/annotations/instances_val2017.json",
    )
    parser.add_argument(
        "--coco_train_cap",
        type=str,
        default=f"{data_root}/coco2017/annotations/captions_train2017.json",
    )
    parser.add_argument(
        "--coco_val_cap",
        type=str,
        default=f"{data_root}/coco2017/annotations/captions_val2017.json",
    )
    parser.add_argument("--train_samples", type=int, default=16000)
    parser.add_argument("--val_samples", type=int, default=1000)
    parser.add_argument("--skip_full_val", action="store_true")
    parser.add_argument("--epochs_s12", type=int, default=36)
    parser.add_argument("--epochs_s3", type=int, default=16)
    parser.add_argument("--batch_size_s12", type=int, default=16)
    parser.add_argument("--grad_accum_s12", type=int, default=2)
    parser.add_argument("--focal_alpha_s12", type=float, default=0.75)
    parser.add_argument("--lr_linear_s12", type=float, default=5e-4)
    parser.add_argument("--lr_detr_s12", type=float, default=1e-4)
    parser.add_argument("--cache_frozen_vision", action="store_true")
    parser.add_argument("--vt_cache_dir", type=str, default="/content/vt_cache")
    parser.add_argument("--extract_vt_only", action="store_true")
    parser.add_argument("--vt_splits", type=str, default="train,val_sub,val_full")
    parser.add_argument("--shard_start", type=int, default=0)
    parser.add_argument("--shard_end", type=int, default=-1)
    parser.add_argument("--batch_size_s3", type=int, default=8)
    parser.add_argument("--grad_accum_s3", type=int, default=4)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--eval_beams", type=int, default=3)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="docs/results")
    parser.add_argument("--out_json", type=str, default="")
    parser.add_argument("--resume_ckpt_dir", type=str, default="")
    parser.add_argument("--allow_cpu", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA GPU required for ablation study (pass --allow_cpu only for tests).")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype, use_scaler, amp_label = detect_amp_setup(device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        if device.type == "cuda"
        else 0.0
    )
    print(f"Ablation Runner | Device={device} ({gpu_name}, {vram_gb} GB) | AMP={amp_label}")

    train_ds = DeterministicCocoDataset(
        args.coco_train_inst, args.coco_train_cap, args.coco_train_img,
        max_samples=args.train_samples, seed=args.seed, split="train",
    )
    val_sub_ds = DeterministicCocoDataset(
        args.coco_val_inst, args.coco_val_cap, args.coco_val_img,
        max_samples=args.val_samples, seed=args.seed, split="val_sub",
    )
    val_full_ds = None
    if not args.skip_full_val:
        val_full_ds = DeterministicCocoDataset(
            args.coco_val_inst, args.coco_val_cap, args.coco_val_img,
            max_samples=0, seed=args.seed, split="val_full",
        )

    out_json = Path(args.out_json) if args.out_json else (out_dir / "ablation_results.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
            "gpu_name": gpu_name,
            "vram_gb": vram_gb,
            "precision": amp_label,
            "seed": args.seed,
            "train_samples": len(train_ds),
            "val_subset_samples": len(val_sub_ds),
            "val_full_samples": len(val_full_ds) if val_full_ds is not None else 0,
            "focal_alpha_s12": args.focal_alpha_s12,
            "model_id": args.model_id,
            "phase1_ckpt": args.phase1_ckpt,
        },
        "suites": {},
    }
    if out_json.is_file():
        try:
            with open(out_json, encoding="utf-8") as f:
                prev = json.load(f)
            if isinstance(prev.get("suites"), dict):
                results["suites"].update(prev["suites"])
        except (OSError, json.JSONDecodeError):
            pass

    def _flush_json() -> None:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, allow_nan=False)

    focal_dn_ref: dict[str, Any] | None = results["suites"].get("loss_dn", {}).get("focal_dn")

    def _want(arm_name: str) -> bool:
        return args.arm in ("all", arm_name)

    if args.extract_vt_only:
        vt_dir = Path(args.vt_cache_dir)
        splits = {s.strip() for s in args.vt_splits.split(",") if s.strip()}
        if "train" in splits:
            FrozenVisionFeatureCache(
                train_ds, vt_dir / f"train_{len(train_ds)}_s{args.seed}.dat",
                args.model_id, device, use_amp, amp_dtype,
                batch_size=args.eval_batch_size, num_workers=args.num_workers,
                shard_start=args.shard_start, shard_end=args.shard_end,
            )
        if "val_sub" in splits:
            FrozenVisionFeatureCache(
                val_sub_ds, vt_dir / f"valsub_{len(val_sub_ds)}_s{args.seed}.dat",
                args.model_id, device, use_amp, amp_dtype,
                batch_size=args.eval_batch_size, num_workers=args.num_workers,
            )
        if "val_full" in splits and val_full_ds is not None:
            FrozenVisionFeatureCache(
                val_full_ds, vt_dir / f"valfull_{len(val_full_ds)}_s{args.seed}.dat",
                args.model_id, device, use_amp, amp_dtype,
                batch_size=args.eval_batch_size, num_workers=args.num_workers,
            )
        print("VT extraction complete (--extract_vt_only).")
        return

    need_s12 = args.suite in ("all", "loss_dn", "pos_embed")
    s12_train_ds: Dataset = train_ds
    s12_val_sub_ds: Dataset = val_sub_ds
    s12_val_full_ds: Dataset | None = val_full_ds
    if need_s12 and args.cache_frozen_vision:
        vt_dir = Path(args.vt_cache_dir)
        tr_cache = FrozenVisionFeatureCache(
            train_ds, vt_dir / f"train_{len(train_ds)}_s{args.seed}.dat",
            args.model_id, device, use_amp, amp_dtype, batch_size=args.eval_batch_size, num_workers=args.num_workers,
        )
        vs_cache = FrozenVisionFeatureCache(
            val_sub_ds, vt_dir / f"valsub_{len(val_sub_ds)}_s{args.seed}.dat",
            args.model_id, device, use_amp, amp_dtype, batch_size=args.eval_batch_size, num_workers=args.num_workers,
        )
        s12_train_ds = CachedVtDataset(train_ds, tr_cache.arr)
        s12_val_sub_ds = CachedVtDataset(val_sub_ds, vs_cache.arr)
        if val_full_ds is not None:
            vf_cache = FrozenVisionFeatureCache(
                val_full_ds, vt_dir / f"valfull_{len(val_full_ds)}_s{args.seed}.dat",
                args.model_id, device, use_amp, amp_dtype, batch_size=args.eval_batch_size, num_workers=args.num_workers,
            )
            s12_val_full_ds = CachedVtDataset(val_full_ds, vf_cache.arr)

    if args.suite in ("all", "loss_dn"):
        s1: dict[str, Any] = dict(results["suites"].get("loss_dn", {}))
        if _want("vanilla_ce"):
            s1["vanilla_ce"] = run_phase1_ablation_arm(
                "vanilla_ce", "loss_dn", "ce", False, True,
                s12_train_ds, s12_val_sub_ds, s12_val_full_ds, args, device, use_amp, amp_dtype, use_scaler, out_dir,
            )
            results["suites"]["loss_dn"] = s1
            _flush_json()
        if _want("focal_no_dn"):
            s1["focal_no_dn"] = run_phase1_ablation_arm(
                "focal_no_dn", "loss_dn", "focal", False, True,
                s12_train_ds, s12_val_sub_ds, s12_val_full_ds, args, device, use_amp, amp_dtype, use_scaler, out_dir,
            )
            results["suites"]["loss_dn"] = s1
            _flush_json()
        if _want("focal_dn"):
            s1["focal_dn"] = run_phase1_ablation_arm(
                "focal_dn", "loss_dn", "focal", True, True,
                s12_train_ds, s12_val_sub_ds, s12_val_full_ds, args, device, use_amp, amp_dtype, use_scaler, out_dir,
            )
            focal_dn_ref = s1["focal_dn"]
            results["suites"]["loss_dn"] = s1
            _flush_json()

    if args.suite in ("all", "pos_embed"):
        s2: dict[str, Any] = dict(results["suites"].get("pos_embed", {}))
        if _want("no_pos_embed"):
            s2["no_pos_embed"] = run_phase1_ablation_arm(
                "no_pos_embed", "pos_embed", "focal", True, False,
                s12_train_ds, s12_val_sub_ds, s12_val_full_ds, args, device, use_amp, amp_dtype, use_scaler, out_dir,
            )
            results["suites"]["pos_embed"] = s2
            _flush_json()
        if _want("with_pos_embed"):
            if (
                focal_dn_ref is not None
                and focal_dn_ref.get("config", {}).get("epochs") == args.epochs_s12
                and results.get("metadata", {}).get("train_samples") == len(train_ds)
            ):
                reused = copy.deepcopy(focal_dn_ref)
                reused["arm"] = "with_pos_embed"
                reused["reused_from"] = "loss_dn.focal_dn"
                s2["with_pos_embed"] = reused
            else:
                s2["with_pos_embed"] = run_phase1_ablation_arm(
                    "with_pos_embed", "pos_embed", "focal", True, True,
                    s12_train_ds, s12_val_sub_ds, s12_val_full_ds, args, device, use_amp, amp_dtype, use_scaler, out_dir,
                )
            results["suites"]["pos_embed"] = s2
            _flush_json()

    if args.suite in ("all", "unfreeze"):
        s3: dict[str, Any] = dict(results["suites"].get("unfreeze", {}))
        if _want("epoch0_unfreeze"):
            s3["epoch0_unfreeze"] = run_suite3_arm(
                "epoch0_unfreeze", True,
                train_ds, val_sub_ds, val_full_ds, args, device, use_amp, amp_dtype, use_scaler, out_dir,
            )
            results["suites"]["unfreeze"] = s3
            _flush_json()
        if _want("progressive_unfreeze"):
            s3["progressive_unfreeze"] = run_suite3_arm(
                "progressive_unfreeze", False,
                train_ds, val_sub_ds, val_full_ds, args, device, use_amp, amp_dtype, use_scaler, out_dir,
            )
            results["suites"]["unfreeze"] = s3
            _flush_json()

    print(f"\nSaved ablation results -> {out_json}")


if __name__ == "__main__":
    main()
