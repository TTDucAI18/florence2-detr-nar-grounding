"""
Florence-2 DETR NAR — Final Evaluation (Multi-GPU)
===================================================
Evaluates a Phase 2 checkpoint on COCO, Flickr30k, NoCaps, and TextCaps.
Tasks: Captioning (CIDEr), Grounding (mAP).
Uses multiprocessing to distribute evaluation across multiple GPUs.
"""

import argparse
import gc
import json
import os
import random
import time
import glob
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm.auto import tqdm
from PIL import Image

# Fix OpenMP error
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from config import CFG
from datasets import CocoGroundingDataset, Flickr30kDataset, collate_fn
from benchmark import build_model_for_eval


# ── HuggingFace Dataset Wrapper ──────────────────────────────────────────

def import_hf_datasets():
    """Safely import HuggingFace datasets without being shadowed by local datasets.py."""
    import sys, os, importlib
    old_path = sys.path.copy()
    try:
        # Temporarily remove local directory from sys.path
        sys.path = [p for p in sys.path if p not in ('', os.getcwd(), os.path.dirname(os.path.abspath(__file__)))]
        
        # Pop the local module if it's already loaded
        local_ds = sys.modules.pop('datasets', None)
        
        # Now import the global HuggingFace datasets module
        import datasets as hf_datasets
        
        # Restore the local module so rest of code works
        if local_ds is not None:
            sys.modules['datasets'] = local_ds
            
        return hf_datasets
    finally:
        sys.path = old_path

hf_datasets = import_hf_datasets()

class HFDatasetWrapper(torch.utils.data.Dataset):
    """Wrapper for HuggingFace datasets (NoCaps, TextCaps) for Captioning."""
    def __init__(self, dataset_path, split="validation", max_samples=0):
        import sys
        local_ds = sys.modules.get('datasets')
        sys.modules['datasets'] = hf_datasets
        try:
            self.ds = hf_datasets.load_dataset(dataset_path, split=split)
        finally:
            if local_ds is not None:
                sys.modules['datasets'] = local_ds
                
        self.dataset_path = dataset_path
        
        if max_samples > 0 and len(self.ds) > max_samples:
            indices = random.sample(range(len(self.ds)), max_samples)
            self.ds = self.ds.select(indices)
            
        print(f"  [{dataset_path}] loaded {len(self.ds)} samples")

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx]
        
        # Image extraction
        img = None
        for k in ["image", "jpg", "img"]:
            if k in item:
                img = item[k]
                break
                
        if img is None:
            img = Image.new("RGB", (224, 224))
        elif not isinstance(img, Image.Image):
            try:
                img = Image.open(img).convert("RGB")
            except:
                img = Image.new("RGB", (224, 224))
        else:
            img = img.convert("RGB")
            
        # Caption extraction
        captions = []
        if "annotations_captions" in item:
            captions = item["annotations_captions"]
        elif "reference_strs" in item:
            captions = item["reference_strs"]
        elif "annotations_dict" in item and "caption" in item["annotations_dict"]:
            captions = item["annotations_dict"]["caption"]
        elif "annotations" in item:
            if isinstance(item["annotations"], list):
                captions = item["annotations"]
            elif isinstance(item["annotations"], dict) and "caption" in item["annotations"]:
                captions = item["annotations"]["caption"]
        elif "caption_str" in item:
            captions = item["caption_str"]
        elif "caption" in item:
            captions = item["caption"]
        elif "text" in item:
            captions = item["text"]
                
        if not isinstance(captions, list):
            if isinstance(captions, (tuple, np.ndarray)):
                captions = list(captions)
            else:
                captions = [captions]
                
        # Ensure all elements are strings and flatten if necessary
        clean_captions = []
        for c in captions:
            if isinstance(c, list):
                clean_captions.extend([str(x) for x in c])
            else:
                clean_captions.append(str(c))
                
        if not clean_captions:
            clean_captions = ["an image"]
            
        return {
            "image": img,
            "boxes": torch.zeros(0, 4, dtype=torch.float32),
            "classes": torch.full((0,), -1, dtype=torch.long),
            "caption": clean_captions[0],
            "all_captions": clean_captions,
            "source": self.dataset_path
        }


# ── Worker Function ───────────────────────────────────────────────────────

@torch.inference_mode()
def eval_worker(rank, num_gpus, cfg, ckpt_path, datasets_info, tmp_dir, args):
    """Worker process for evaluating a shard of the datasets."""
    # ── Deterministic seed (CRITICAL for fair comparison with zero-shot) ──
    # Both eval_worker and zeroshot_worker MUST use the same seed so that
    # CocoGroundingDataset / HFDatasetWrapper max_samples shuffle selects
    # the EXACT same 1000 samples in both runs. Without this, the two
    # evaluations run on different subsets → comparison is invalid.
    seed = args.seed + rank  # rank offset avoids identical worker states
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device(f"cuda:{rank}")
    print(f"[Worker {rank}] Starting on {device} (seed={seed})")

    # Load model
    processor, model = build_model_for_eval(cfg, ckpt_path, device)
    if cfg.get("BF16", True):
        model = model.bfloat16()
    model.eval()
    
    # Re-instantiate datasets in worker to avoid serialization issues
    eval_datasets = {}
    ms = args.max_samples
    
    for ds_name, ds_type in datasets_info.items():
        if ds_type == "coco":
            eval_datasets[ds_name] = CocoGroundingDataset(
                cfg["COCO_VAL_INST"], cfg["COCO_VAL_CAP"], cfg["COCO_VAL_IMG"],
                max_samples=ms, split="val")
        elif ds_type == "flickr":
            eval_datasets[ds_name] = Flickr30kDataset(
                cfg["FLICKR_IMG"], cfg["FLICKR_ANN"], max_samples=ms)
        elif ds_type == "nocaps":
            eval_datasets[ds_name] = HFDatasetWrapper("lmms-lab/nocaps", split="validation", max_samples=ms)
        elif ds_type == "textcaps":
            eval_datasets[ds_name] = HFDatasetWrapper("lmms-lab/TextCaps", split="val", max_samples=ms)
    
    worker_results = {}
    
    # Dummy warm-up
    dummy = torch.randn(1, 3, 224, 224, device=device)
    for _ in range(3):
        with torch.amp.autocast('cuda', enabled=cfg["BF16"], dtype=torch.bfloat16):
            _ = model.encode_image_tokens(dummy)
    del dummy
    torch.cuda.synchronize(device)

    for ds_name, ds in eval_datasets.items():
        total_len = len(ds)
        if total_len == 0:
            continue
            
        shard_size = (total_len + num_gpus - 1) // num_gpus
        start_idx = rank * shard_size
        end_idx = min(total_len, start_idx + shard_size)
        
        if start_idx >= total_len:
            continue
            
        print(f"[Worker {rank}] {ds_name}: evaluating samples {start_idx} to {end_idx-1} (total: {total_len})")
        
        subset = torch.utils.data.Subset(ds, list(range(start_idx, end_idx)))
        from functools import partial
        loader = torch.utils.data.DataLoader(
            subset, batch_size=args.batch_size,
            shuffle=False, num_workers=args.num_workers, pin_memory=True, 
            prefetch_factor=2 if args.num_workers > 0 else None,
            collate_fn=partial(collate_fn, processor=processor)
        )
        
        # Results to gather
        coco_pred_list = []
        coco_gt_list = [] # annotations
        coco_images = []
        all_cands = []
        all_refs = []
        latencies = []
        
        # Task support: COCO has grounding. Others are captioning only (or we skip grounding for them).
        do_grounding = ds_name in ["COCO"]
        do_captioning = True # All support captioning
        
        sample_idx_offset = start_idx
        aid_offset = start_idx * 100 # arbitrary large multiplier to avoid ID collision
        
        for batch in tqdm(loader, desc=f"W{rank} {ds_name}", position=rank, leave=False):
            pv = batch["pixel_values"].to(device)
            bsz = pv.size(0)
            input_ids = batch["input_ids"].to(device)
            batch_refs = batch["all_captions"]
            gt_boxes = batch.get("gt_boxes", None)
            gt_cls = batch.get("gt_cls", None)
            
            t0 = time.perf_counter()
            
            # Batched Grounding Inference
            if do_grounding:
                with torch.amp.autocast('cuda', enabled=cfg["BF16"], dtype=torch.bfloat16):
                    logits, pred_xyxy = model.predict_boxes(pv)
                fg_all = logits[..., 0].sigmoid().float().cpu().numpy()
                pb_all = pred_xyxy.float().cpu().numpy()
                
            # Batched Captioning Inference
            if do_captioning:
                with torch.amp.autocast('cuda', enabled=cfg["BF16"], dtype=torch.bfloat16):
                    gen_ids = model.florence.generate(
                        input_ids=input_ids, pixel_values=pv,
                        max_new_tokens=80,
                        num_beams=5,
                        early_stopping=True,
                    )
                texts = processor.batch_decode(gen_ids, skip_special_tokens=True)
                
            torch.cuda.synchronize(device)
            dt_batch = time.perf_counter() - t0
            latencies.extend([dt_batch / bsz] * bsz)
            
            # Record results
            for i in range(bsz):
                global_img_id = sample_idx_offset + i
                
                if do_grounding:
                    coco_images.append({"id": global_img_id, "width": 1000, "height": 1000})
                    
                    # Store GT
                    if gt_cls is not None:
                        vg = int((gt_cls[i] >= 0).sum().item())
                        for j in range(vg):
                            g = gt_boxes[i, j].cpu().numpy() * 1000
                            coco_gt_list.append({
                                "id": aid_offset, "image_id": global_img_id, "category_id": 0,
                                "bbox": [float(g[0]), float(g[1]), float(g[2] - g[0]), float(g[3] - g[1])],
                                "area": float((g[2] - g[0]) * (g[3] - g[1])),
                                "iscrowd": 0,
                            })
                            aid_offset += 1
                            
                    # Store Pred
                    fg = fg_all[i]
                    pb = pb_all[i]
                    for q in range(len(fg)):
                        if fg[q] > 0.001:
                            b = pb[q] * 1000
                            coco_pred_list.append({
                                "image_id": global_img_id, "category_id": 0,
                                "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])],
                                "score": float(fg[q]),
                            })
                            
                if do_captioning:
                    text = texts[i]
                    # Strip Florence task token and leading/trailing whitespace
                    for tok in ["<CAPTION>", "</s>", "<s>"]:
                        text = text.replace(tok, "")
                    text = text.strip()
                    all_cands.append(text)
                    all_refs.append(batch_refs[i])
                    
            sample_idx_offset += bsz
            torch.cuda.empty_cache()
            
        worker_results[ds_name] = {
            "coco_images": coco_images,
            "coco_gt_list": coco_gt_list,
            "coco_pred_list": coco_pred_list,
            "all_cands": all_cands,
            "all_refs": all_refs,
            "latencies": latencies,
        }
        
    out_file = os.path.join(tmp_dir, f"worker_{rank}_results.pt")
    torch.save(worker_results, out_file)
    print(f"[Worker {rank}] Finished, saved to {out_file}")


# ── Main Process ─────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Final Evaluation")
    parser.add_argument("--ckpt", type=str, default=None, help="Path to checkpoint")
    parser.add_argument("--max_samples", type=int, default=0, help="Max samples per dataset (0 = full dataset)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size per GPU")
    parser.add_argument("--num_workers", type=int, default=4, help="Dataloader workers per GPU")
    args = parser.parse_args()
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        print("ERROR: No GPUs found!")
        return
        
    print(f"Using {num_gpus} GPUs for multiprocessing evaluation.")
    
    ckpt_path = args.ckpt
    if ckpt_path is None:
        # Priority order: best phase2 checkpoint → latest ep*.pt in phase2 dir
        candidates = [
            "./checkpoints/phase2/best_phase2.pth",
        ]
        for c in candidates:
            if os.path.isfile(c):
                ckpt_path = c
                print(f"Auto-detected checkpoint: {ckpt_path}")
                break
        if ckpt_path is None:
            pts = sorted(glob.glob("phase2_florence_detr_*.pt"), key=os.path.getmtime, reverse=True)
            if not pts:
                pts = sorted(glob.glob("checkpoints/phase2/phase2_*.pt"), key=os.path.getmtime, reverse=True)
            if pts:
                ckpt_path = pts[0]
                print(f"Auto-detected checkpoint: {ckpt_path}")
            else:
                print("ERROR: No checkpoint found! Use --ckpt to specify.")
                return

    datasets_info = {
        "COCO": "coco",
        "Flickr30k": "flickr",
        "NoCaps": "nocaps",
        "TextCaps": "textcaps"
    }
    
    tmp_dir = "./eval_tmp"
    os.makedirs(tmp_dir, exist_ok=True)
    
    # Spawn workers
    mp.spawn(eval_worker, args=(num_gpus, CFG, ckpt_path, datasets_info, tmp_dir, args), nprocs=num_gpus, join=True)
    
    # Gather results
    print("\nGathering results from all workers...")
    merged_results = {ds: {
        "coco_images": [], "coco_gt_list": [], "coco_pred_list": [],
        "all_cands": [], "all_refs": [], "latencies": []
    } for ds in datasets_info}
    
    for rank in range(num_gpus):
        res_file = os.path.join(tmp_dir, f"worker_{rank}_results.pt")
        if not os.path.exists(res_file):
            print(f"WARNING: No result file from worker {rank}")
            continue
        wr = torch.load(res_file, map_location="cpu", weights_only=False)
        for ds_name, data in wr.items():
            merged_results[ds_name]["coco_images"].extend(data["coco_images"])
            merged_results[ds_name]["coco_gt_list"].extend(data["coco_gt_list"])
            merged_results[ds_name]["coco_pred_list"].extend(data["coco_pred_list"])
            merged_results[ds_name]["all_cands"].extend(data["all_cands"])
            merged_results[ds_name]["all_refs"].extend(data["all_refs"])
            merged_results[ds_name]["latencies"].extend(data["latencies"])
            
    # Compute metrics
    final_metrics = {}
    
    try:
        from pycocoevalcap.cider.cider import Cider
        cider_available = True
    except ImportError:
        cider_available = False
        print("[WARN] pycocoevalcap not installed, CIDEr will be 0")
        
    print("\n" + "="*60)
    print("  FINAL EVALUATION RESULTS")
    print("="*60)
    
    for ds_name in datasets_info:
        data = merged_results[ds_name]
        n_samples = len(data["latencies"])
        if n_samples == 0:
            continue
            
        print(f"\n[{ds_name}] Samples: {n_samples}")
        avg_latency = np.mean(data["latencies"]) * 1000
        print(f"  Latency (avg): {avg_latency:.2f} ms")
        
        ds_metrics = {"latency_ms": avg_latency}
        
        # Grounding
        if ds_name == "COCO" and data["coco_pred_list"] and data["coco_gt_list"]:
            try:
                coco_gt = COCO()
                coco_gt.dataset = {
                    "images": data["coco_images"], 
                    "annotations": data["coco_gt_list"],
                    "categories": [{"id": 0, "name": "object"}]
                }
                coco_gt.createIndex()
                coco_dt = coco_gt.loadRes(data["coco_pred_list"])
                ev = COCOeval(coco_gt, coco_dt, "bbox")
                ev.params.imgIds = [img["id"] for img in data["coco_images"]]
                ev.evaluate()
                ev.accumulate()
                ev.summarize()
                
                ds_metrics["mAP"] = ev.stats[0] * 100
                print(f"  mAP: {ds_metrics['mAP']:.2f}")
            except Exception as e:
                print(f"  [ERR] COCOeval failed: {e}")
                
        # Captioning
        if cider_available and data["all_cands"]:
            gts = {i: refs for i, refs in enumerate(data["all_refs"])}
            res = {i: [c] for i, c in enumerate(data["all_cands"])}
            cider_score, _ = Cider().compute_score(gts, res)
            ds_metrics["CIDEr"] = cider_score * 100
            print(f"  CIDEr: {ds_metrics['CIDEr']:.2f}")
            
            # Show a few examples
            print("  Examples:")
            for i in range(min(2, len(data["all_cands"]))):
                print(f"    - Ref: {data['all_refs'][i][0]}")
                print(f"    - Prd: {data['all_cands'][i]}")
                
        final_metrics[ds_name] = ds_metrics

    # Markdown Table format
    print("\n" + "="*60)
    print("  SUMMARY TABLE (matches Florence paper style)")
    print("="*60)
    
    print("| Dataset | Task | Metric | Score | Avg Latency (ms) |")
    print("|---|---|---|---|---|")
    
    if "COCO" in final_metrics:
        m = final_metrics["COCO"]
        print(f"| COCO 2017 val | Captioning | CIDEr | {m.get('CIDEr', 0):.1f} | {m['latency_ms']:.1f} |")
        print(f"| COCO 2017 val | Grounding  | mAP   | {m.get('mAP', 0):.1f} | {m['latency_ms']:.1f} |")
        
    if "Flickr30k" in final_metrics:
        m = final_metrics["Flickr30k"]
        print(f"| Flickr30k val | Captioning | CIDEr | {m.get('CIDEr', 0):.1f} | {m['latency_ms']:.1f} |")
        
    if "NoCaps" in final_metrics:
        m = final_metrics["NoCaps"]
        print(f"| NoCaps val    | Captioning | CIDEr | {m.get('CIDEr', 0):.1f} | {m['latency_ms']:.1f} |")
        
    if "TextCaps" in final_metrics:
        m = final_metrics["TextCaps"]
        print(f"| TextCaps val  | Captioning | CIDEr | {m.get('CIDEr', 0):.1f} | {m['latency_ms']:.1f} |")

    # ── Zero-shot baseline comparison ─────────────────────────────────────
    # Moved to zero_shot_eval.py — run it separately:
    #   python zero_shot_eval.py [--max_samples N] [--batch_size N]



# ── Entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    main()
