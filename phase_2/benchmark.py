"""
Florence-2 DETR NAR — Phase 2 Standalone Benchmark
====================================================
Load a Phase 2 checkpoint and evaluate:
  • Grounding  → mAP / AP50 / AR100  (pycocotools)
  • Captioning → CIDEr               (pycocoevalcap)
  • Latency    → per-sample min / max / avg  (with sample IDs)

Usage:
    python benchmark.py
    python benchmark.py --ckpt ./phase2_florence_detr_ep024_step37125.pt
    python benchmark.py --ckpt ./phase2_florence_detr_ep024_step37125.pt --max_samples 1000
"""
import argparse
import gc
import os
import random
import time

import numpy as np
import torch
import torch.utils.data
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor

from config import CFG, DEVICE
from datasets import CocoGroundingDataset, collate_fn
from model import FlorenceModel


# ── Model builder (mirrors train.py exactly) ─────────────────────────────

def build_model_for_eval(cfg, ckpt_path, device):
    """Rebuild the *exact* fine-tuned architecture and load checkpoint."""
    print(f"\n{'='*60}")
    print(f"  Building model from: {cfg['MODEL_ID']}")
    print(f"  Checkpoint:          {ckpt_path}")
    print(f"{'='*60}")

    processor = AutoProcessor.from_pretrained(cfg["MODEL_ID"], trust_remote_code=True)
    num_image_tokens = processor.image_processor.image_seq_length

    base = AutoModelForCausalLM.from_pretrained(cfg["MODEL_ID"], trust_remote_code=True)
    text_hidden = base.config.text_config.d_model

    model = FlorenceModel(base, cfg, num_image_tokens=num_image_tokens,
                          text_hidden=text_hidden).to(device)

    # Load checkpoint
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    ep = ckpt.get("epoch", "?")
    gs = ckpt.get("global_step", "?")
    extra = ckpt.get("extra", {})
    print(f"  Loaded: epoch={ep}, step={gs}")
    if extra:
        print(f"  Train stats: {extra}")
    if missing:
        print(f"  Missing keys ({len(missing)}): {missing[:5]}{'...' if len(missing)>5 else ''}")
    if unexpected:
        print(f"  Unexpected keys ({len(unexpected)}): {unexpected[:5]}{'...' if len(unexpected)>5 else ''}")

    del ckpt, sd
    gc.collect()
    model.eval()
    model.train_caption = True  # ensure caption path is active for generation
    return processor, model


# ── Grounding evaluation ─────────────────────────────────────────────────

@torch.no_grad()
def evaluate_grounding(model, processor, dataset, cfg, device, max_samples):
    """COCO-style mAP evaluation with per-sample latency."""
    print(f"\n{'='*60}")
    eval_count = len(dataset) if max_samples <= 0 else min(len(dataset), max_samples)
    print(f"  GROUNDING EVALUATION  ({eval_count} samples)")
    print(f"{'='*60}")

    n = len(dataset) if max_samples <= 0 else min(len(dataset), max_samples)
    indices = random.sample(range(len(dataset)), n)
    subset = torch.utils.data.Subset(dataset, indices)
    loader = torch.utils.data.DataLoader(
        subset,
        batch_size=cfg.get("EVAL_BATCH_SIZE", 8),
        shuffle=False, num_workers=0,
        collate_fn=lambda b: collate_fn(b, processor),
    )

    coco_gt_dict = {"images": [], "annotations": [],
                    "categories": [{"id": 0, "name": "object"}]}
    coco_pred_list = []
    gid = 0
    aid = 0

    # Latency tracking: list of (sample_global_idx, latency_seconds)
    latencies = []

    # Warm-up GPU
    dummy = torch.randn(1, 3, 224, 224, device=device)
    for _ in range(3):
        with torch.amp.autocast('cuda', enabled=cfg["BF16"], dtype=torch.bfloat16):
            _ = model.encode_image_tokens(dummy)
    del dummy
    torch.cuda.synchronize()

    for batch in tqdm(loader, desc="Grounding eval", leave=True):
        pv = batch["pixel_values"].to(device)
        gt_boxes = batch["gt_boxes"].to(device)
        gt_cls = batch["gt_cls"].to(device)
        bsz = pv.size(0)

        # Per-sample inference + timing
        for i in range(bsz):
            pv_i = pv[i:i+1]
            sample_idx = indices[gid]

            torch.cuda.synchronize()
            t0 = time.perf_counter()

            with torch.amp.autocast('cuda', enabled=cfg["BF16"], dtype=torch.bfloat16):
                logits_i, pred_xyxy_i = model.predict_boxes(pv_i)

            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            latencies.append((sample_idx, gid, dt))

            # Build COCO GT
            coco_gt_dict["images"].append({"id": gid, "width": 1000, "height": 1000})
            vg = int((gt_cls[i] >= 0).sum().item())
            for j in range(vg):
                g = gt_boxes[i, j].cpu().numpy() * 1000
                coco_gt_dict["annotations"].append({
                    "id": aid, "image_id": gid, "category_id": 0,
                    "bbox": [float(g[0]), float(g[1]),
                             float(g[2] - g[0]), float(g[3] - g[1])],
                    "area": float((g[2] - g[0]) * (g[3] - g[1])),
                    "iscrowd": 0,
                })
                aid += 1

            # Build COCO predictions
            fg = logits_i[0, :, 0].sigmoid().float().cpu().numpy()
            pb = pred_xyxy_i[0].float().cpu().numpy()
            for q in range(len(fg)):
                if fg[q] > 0.001:
                    b = pb[q] * 1000
                    coco_pred_list.append({
                        "image_id": gid, "category_id": 0,
                        "bbox": [float(b[0]), float(b[1]),
                                 float(b[2] - b[0]), float(b[3] - b[1])],
                        "score": float(fg[q]),
                    })
            gid += 1

        torch.cuda.empty_cache()

    # Compute mAP
    map_s = ap50 = ar100 = 0.0
    if coco_pred_list and coco_gt_dict["annotations"]:
        try:
            coco_gt = COCO()
            coco_gt.dataset = coco_gt_dict
            coco_gt.createIndex()
            coco_dt = coco_gt.loadRes(coco_pred_list)
            ev = COCOeval(coco_gt, coco_dt, "bbox")
            ev.params.imgIds = list(range(gid))
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
            map_s = ev.stats[0] * 100
            ap50 = ev.stats[1] * 100
            ar100 = ev.stats[8] * 100
        except Exception as e:
            print(f"  [ERR] COCOeval failed: {e}")

    # Latency stats
    lat_info = _compute_latency_stats(latencies, "Grounding")

    results = {
        "mAP": map_s, "AP50": ap50, "AR100": ar100,
        "num_samples": gid,
        "num_predictions": len(coco_pred_list),
        "num_gt_annotations": len(coco_gt_dict["annotations"]),
        "latency": lat_info,
    }

    print(f"\n  ┌─────────────────────────────────────────┐")
    print(f"  │  GROUNDING RESULTS                      │")
    print(f"  ├─────────────────────────────────────────┤")
    print(f"  │  mAP      : {map_s:>8.2f}                    │")
    print(f"  │  AP50     : {ap50:>8.2f}                    │")
    print(f"  │  AR100    : {ar100:>8.2f}                    │")
    print(f"  │  Samples  : {gid:>8d}                    │")
    print(f"  │  Preds    : {len(coco_pred_list):>8d}                    │")
    print(f"  │  GT boxes : {aid:>8d}                    │")
    print(f"  └─────────────────────────────────────────┘")

    return results


# ── Captioning evaluation ─────────────────────────────────────────────────

@torch.no_grad()
def evaluate_captioning(model, processor, dataset, cfg, device, max_samples):
    """CIDEr evaluation with per-sample latency."""
    print(f"\n{'='*60}")
    eval_count = len(dataset) if max_samples <= 0 else min(len(dataset), max_samples)
    print(f"  CAPTIONING EVALUATION  ({eval_count} samples)")
    print(f"{'='*60}")

    n = len(dataset) if max_samples <= 0 else min(len(dataset), max_samples)
    indices = random.sample(range(len(dataset)), n)
    subset = torch.utils.data.Subset(dataset, indices)
    loader = torch.utils.data.DataLoader(
        subset,
        batch_size=cfg.get("EVAL_BATCH_SIZE", 8),
        shuffle=False, num_workers=0,
        collate_fn=lambda b: collate_fn(b, processor),
    )

    all_cands = []
    all_refs = []
    latencies = []
    sample_counter = 0

    # Warm-up
    torch.cuda.synchronize()

    for batch in tqdm(loader, desc="Captioning eval", leave=True):
        pv = batch["pixel_values"].to(device)
        input_ids = batch["input_ids"].to(device)
        batch_refs = batch["all_captions"]
        bsz = pv.size(0)

        # Per-sample generation + timing
        for i in range(bsz):
            pv_i = pv[i:i+1]
            iid_i = input_ids[i:i+1]
            sample_idx = indices[sample_counter]

            torch.cuda.synchronize()
            t0 = time.perf_counter()

            with torch.amp.autocast('cuda', enabled=cfg["BF16"], dtype=torch.bfloat16):
                gen_ids = model.florence.generate(
                    input_ids=iid_i, pixel_values=pv_i,
                    max_new_tokens=80,
                    num_beams=5,
                    early_stopping=True,
                )

            torch.cuda.synchronize()
            dt = time.perf_counter() - t0

            text = processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
            text = text.replace("<CAPTION>", "").strip()

            latencies.append((sample_idx, sample_counter, dt))
            all_cands.append(text)
            all_refs.append(batch_refs[i])
            sample_counter += 1

        torch.cuda.empty_cache()

    # Compute CIDEr
    cider_score = 0.0
    if all_cands:
        try:
            from pycocoevalcap.cider.cider import Cider
            gts = {i: refs for i, refs in enumerate(all_refs)}
            res = {i: [c] for i, c in enumerate(all_cands)}
            cider_score, per_sample_cider = Cider().compute_score(gts, res)
            cider_score *= 100
        except ImportError:
            print("  [ERR] pycocoevalcap not installed — pip install pycocoevalcap")
        except Exception as e:
            print(f"  [ERR] CIDEr computation failed: {e}")

    # Latency stats
    lat_info = _compute_latency_stats(latencies, "Captioning")

    # Show a few example captions
    print("\n  Example captions (first 5):")
    for i in range(min(5, len(all_cands))):
        print(f"    [{i}] PRED: {all_cands[i][:100]}")
        print(f"         REF : {all_refs[i][0][:100] if all_refs[i] else 'N/A'}")

    results = {
        "CIDEr": cider_score,
        "num_samples": sample_counter,
        "latency": lat_info,
    }

    print(f"\n  ┌─────────────────────────────────────────┐")
    print(f"  │  CAPTIONING RESULTS                     │")
    print(f"  ├─────────────────────────────────────────┤")
    print(f"  │  CIDEr    : {cider_score:>8.2f}                    │")
    print(f"  │  Samples  : {sample_counter:>8d}                    │")
    print(f"  └─────────────────────────────────────────┘")

    return results


# ── Latency helpers ───────────────────────────────────────────────────────

def _compute_latency_stats(latencies, task_name):
    """Compute and print min/max/avg latency with specific sample info."""
    if not latencies:
        return {}

    times = np.array([t for _, _, t in latencies])
    avg_ms = times.mean() * 1000
    std_ms = times.std() * 1000

    # Fastest
    idx_min = int(np.argmin(times))
    ds_idx_min, eval_idx_min, t_min = latencies[idx_min]

    # Slowest
    idx_max = int(np.argmax(times))
    ds_idx_max, eval_idx_max, t_max = latencies[idx_max]

    # Median
    median_ms = float(np.median(times)) * 1000

    info = {
        "avg_ms": float(avg_ms),
        "std_ms": float(std_ms),
        "median_ms": float(median_ms),
        "min_ms": float(t_min * 1000),
        "min_dataset_idx": int(ds_idx_min),
        "min_eval_idx": int(eval_idx_min),
        "max_ms": float(t_max * 1000),
        "max_dataset_idx": int(ds_idx_max),
        "max_eval_idx": int(eval_idx_max),
        "total_samples": len(latencies),
    }

    print(f"\n  {task_name} Latency:")
    print(f"    Average : {avg_ms:>8.2f} ms  (± {std_ms:.2f} ms)")
    print(f"    Median  : {median_ms:>8.2f} ms")
    print(f"    Fastest : {t_min*1000:>8.2f} ms  (dataset_idx={ds_idx_min}, eval_idx={eval_idx_min})")
    print(f"    Slowest : {t_max*1000:>8.2f} ms  (dataset_idx={ds_idx_max}, eval_idx={eval_idx_max})")

    return info


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Phase 2 Benchmark (mAP + CIDEr + Latency)")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Path to Phase 2 checkpoint .pt file")
    parser.add_argument("--max_samples", type=int, default=1000,
                        help="Max eval samples (default: 1000)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_grounding", action="store_true")
    parser.add_argument("--skip_captioning", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = DEVICE
    print(f"  Device: {device}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"  VRAM: {vram:.1f} GB")

    # Auto-detect checkpoint if not provided
    ckpt_path = args.ckpt
    if ckpt_path is None:
        # Find the latest .pt file in the current directory
        import glob
        pts = sorted(glob.glob("phase2_florence_detr_*.pt"), key=os.path.getmtime, reverse=True)
        if not pts:
            pts = sorted(glob.glob("checkpoints/phase2/phase2_*.pt"),
                         key=os.path.getmtime, reverse=True)
        if pts:
            ckpt_path = pts[0]
            print(f"  Auto-detected checkpoint: {ckpt_path}")
        else:
            print("  ERROR: No checkpoint found! Use --ckpt to specify.")
            return

    # Build model
    processor, model = build_model_for_eval(CFG, ckpt_path, device)

    # Build eval dataset (COCO val)
    from pathlib import Path
    if not Path(CFG["COCO_VAL_INST"]).is_file():
        print(f"  ERROR: COCO val annotations not found at {CFG['COCO_VAL_INST']}")
        return

    print("\n=== Building evaluation dataset ===")
    eval_dataset = CocoGroundingDataset(
        CFG["COCO_VAL_INST"], CFG["COCO_VAL_CAP"], CFG["COCO_VAL_IMG"],
        max_samples=args.max_samples if args.max_samples > 0 else 0, split="val",
    )

    results = {}

    # ── Task 1: Grounding ──
    if not args.skip_grounding:
        results["grounding"] = evaluate_grounding(
            model, processor, eval_dataset, CFG, device, args.max_samples)

    # ── Task 2: Captioning ──
    if not args.skip_captioning:
        results["captioning"] = evaluate_captioning(
            model, processor, eval_dataset, CFG, device, args.max_samples)

    # ── Summary ──
    print(f"\n{'='*60}")
    print(f"  BENCHMARK SUMMARY")
    print(f"{'='*60}")
    print(f"  Checkpoint : {ckpt_path}")
    print(f"  Samples    : {args.max_samples}")

    if "grounding" in results:
        g = results["grounding"]
        gl = g.get("latency", {})
        print(f"\n  [Grounding]")
        print(f"    mAP          : {g['mAP']:.2f}")
        print(f"    AP50         : {g['AP50']:.2f}")
        print(f"    AR100        : {g['AR100']:.2f}")
        print(f"    Latency avg  : {gl.get('avg_ms', 0):.2f} ms")
        print(f"    Latency min  : {gl.get('min_ms', 0):.2f} ms  (dataset_idx={gl.get('min_dataset_idx')})")
        print(f"    Latency max  : {gl.get('max_ms', 0):.2f} ms  (dataset_idx={gl.get('max_dataset_idx')})")

    if "captioning" in results:
        c = results["captioning"]
        cl = c.get("latency", {})
        print(f"\n  [Captioning]")
        print(f"    CIDEr        : {c['CIDEr']:.2f}")
        print(f"    Latency avg  : {cl.get('avg_ms', 0):.2f} ms")
        print(f"    Latency min  : {cl.get('min_ms', 0):.2f} ms  (dataset_idx={cl.get('min_dataset_idx')})")
        print(f"    Latency max  : {cl.get('max_ms', 0):.2f} ms  (dataset_idx={cl.get('max_dataset_idx')})")

    print(f"\n{'='*60}")
    print(f"  Benchmark complete.")
    print(f"{'='*60}")
    
    # Visualizing extreme latency samples
    save_latency_visualizations(results, eval_dataset)

    return results

def save_latency_visualizations(results, dataset, output_path="latency_samples.jpg"):
    from PIL import Image, ImageDraw
    
    images_to_concat = []
    
    def add_label(img_idx, label, time_ms):
        if img_idx is None or img_idx < 0 or img_idx >= len(dataset):
            return None
        try:
            item = dataset[img_idx]
            img = item["image"].copy().resize((400, 400))
            draw = ImageDraw.Draw(img)
            text = f"{label}\nIdx: {img_idx}\nTime: {time_ms:.1f}ms"
            draw.rectangle([(5, 5), (150, 60)], fill="black")
            draw.text((10, 10), text, fill="white")
            return img
        except Exception as e:
            print(f"Error drawing latency img {img_idx}: {e}")
            return None

    if "grounding" in results and "latency" in results["grounding"]:
        gl = results["grounding"]["latency"]
        if "min_dataset_idx" in gl:
            img = add_label(gl["min_dataset_idx"], "Grounding FASTEST", gl["min_ms"])
            if img: images_to_concat.append(img)
        if "max_dataset_idx" in gl:
            img = add_label(gl["max_dataset_idx"], "Grounding SLOWEST", gl["max_ms"])
            if img: images_to_concat.append(img)
            
    if "captioning" in results and "latency" in results["captioning"]:
        cl = results["captioning"]["latency"]
        if "min_dataset_idx" in cl:
            img = add_label(cl["min_dataset_idx"], "Caption FASTEST", cl["min_ms"])
            if img: images_to_concat.append(img)
        if "max_dataset_idx" in cl:
            img = add_label(cl["max_dataset_idx"], "Caption SLOWEST", cl["max_ms"])
            if img: images_to_concat.append(img)
            
    if not images_to_concat:
        return
        
    total_width = sum(img.width for img in images_to_concat)
    max_height = max(img.height for img in images_to_concat)
    
    combined = Image.new("RGB", (total_width, max_height))
    x_offset = 0
    for img in images_to_concat:
        combined.paste(img, (x_offset, 0))
        x_offset += img.width
        
    combined.save(output_path)
    print(f"\n  [Visualized] Saved latency extreme samples to: {output_path}")

if __name__ == "__main__":
    main()
