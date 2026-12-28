"""
Florence-2 DETR NAR — Zero-Shot Evaluation (Multi-GPU)
=======================================================
Evaluates the **base** microsoft/Florence-2-base model (no fine-tuned
checkpoint) on all tasks reported in the Florence-2 paper:

  Table 3 — Zero-shot generalist model performance:
    • COCO Caption   (val2017)    → CIDEr
    • NoCaps         (val)        → CIDEr
    • TextCaps       (val)        → CIDEr
    • COCO Detection (val2017)    → mAP / AP50 / AR100  (via <OD> task token)
    • Flickr30k      (test)       → CIDEr  (R@1 needs retrieval setup;
                                             CIDEr reported here instead)

Reference scores from the paper (Florence-2-B, 0.23B params):
  COCO Caption CIDEr : 133.0
  NoCaps CIDEr       : 118.7
  TextCaps CIDEr     :  70.1
  COCO Det mAP       :  34.7
  Flickr30k R@1      :  83.6  (retrieval, not replicated here)

Usage:
    python zero_shot_eval.py
    python zero_shot_eval.py --max_samples 1000 --batch_size 16
    python zero_shot_eval.py --max_samples 0           # full dataset
    python zero_shot_eval.py --model_id microsoft/Florence-2-large

Notes:
    • For OD evaluation the model generates text like
      "cat<loc_350><loc_250><loc_700><loc_850>…"
      By default, boxes are fuzzy-matched to the 80 COCO categories
      (category-aware COCOeval; unmatched labels are dropped). Pass
      --class_agnostic to map all parsed boxes and GT to category_id=0
      (matching our class-agnostic DETR NAR head).
    • Requires: pycocoevalcap, pycocotools, transformers, datasets (HF).
"""

import argparse
import gc
import json
import os
import random
import re
import time
import glob
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm.auto import tqdm
from PIL import Image

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

class CocoGroundingDataset(torch.utils.data.Dataset):
    """COCO 2017 — instances + captions, grouped by image."""
    def __init__(self, inst_json, cap_json, img_dir, max_samples=0, split="train"):
        with open(inst_json) as f:
            inst = json.load(f)
        with open(cap_json) as f:
            caps = json.load(f)
        id2img = {im["id"]: im for im in inst["images"]}
        id2cat = {c["id"]: c["name"] for c in inst["categories"]}
        img2caps = {}
        for c in caps["annotations"]:
            img2caps.setdefault(c["image_id"], []).append(c["caption"])
        img2anns = {}
        for ann in inst["annotations"]:
            im = id2img.get(ann["image_id"])
            if im is None or ann.get("iscrowd", 0):
                continue
            bbox = ann["bbox"]
            if bbox[2] < 1 or bbox[3] < 1:
                continue
            iw, ih = im["width"], im["height"]
            box_norm = (bbox[0]/iw, bbox[1]/ih,
                        min((bbox[0]+bbox[2])/iw, 1.0), min((bbox[1]+bbox[3])/ih, 1.0))
            if ann["image_id"] not in img2anns:
                img2anns[ann["image_id"]] = {
                    "file_name": im["file_name"], "boxes": [], "categories": [],
                    "all_captions": img2caps.get(ann["image_id"], ["an image"]),
                }
            img2anns[ann["image_id"]]["boxes"].append(box_norm)
            img2anns[ann["image_id"]]["categories"].append(id2cat.get(ann["category_id"], "object"))
        self.records = list(img2anns.values())
        if max_samples > 0 and len(self.records) > max_samples:
            random.shuffle(self.records)
            self.records = self.records[:max_samples]
        self.img_dir = Path(img_dir)
        del inst, caps, img2anns, id2img, id2cat, img2caps; gc.collect()
        total_boxes = sum(len(r["boxes"]) for r in self.records)
        print(f"  [COCO {split}] {len(self.records)} images, {total_boxes} boxes")

    def __len__(self): return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        try:
            with Image.open(self.img_dir / r["file_name"]) as f:
                img = f.convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), (128, 128, 128))
        boxes = torch.tensor(r["boxes"], dtype=torch.float32)
        classes = torch.zeros(len(r["boxes"]), dtype=torch.long)
        caption = ", ".join(list(set(r["categories"]))[:5])
        return {"image": img, "boxes": boxes, "classes": classes,
                "caption": caption, "all_captions": r["all_captions"],
                "source": "coco"}


class Flickr30kDataset(torch.utils.data.Dataset):
    """Flickr30k — captioning only (no bounding boxes)."""
    def __init__(self, img_dir, ann_csv, max_samples=0):
        self.img_dir = Path(img_dir)
        self.records = []
        if not Path(ann_csv).is_file():
            print(f"  [Flickr30k] SKIP — {ann_csv} not found"); return
        try:
            import pandas as pd
            df = pd.read_csv(ann_csv, sep="|", on_bad_lines="skip")
            df.columns = [c.strip() for c in df.columns]
            grouped = df.groupby("image_name")["comment"].apply(list).to_dict()
            for fname, caps in grouped.items():
                caps = [str(c).strip() for c in caps if str(c).strip()]
                if caps:
                    self.records.append({"file_name": fname, "captions": caps})
        except Exception as e:
            print(f"  [Flickr30k] Error: {e}"); return
        if max_samples > 0 and len(self.records) > max_samples:
            random.shuffle(self.records)
            self.records = self.records[:max_samples]
        del df, grouped; gc.collect()
        print(f"  [Flickr30k] {len(self.records)} images")

    def __len__(self): return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        try:
            with Image.open(self.img_dir / r["file_name"]) as f:
                img = f.convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), (128, 128, 128))
        return {"image": img, "boxes": torch.zeros(0, 4, dtype=torch.float32),
                "classes": torch.full((0,), -1, dtype=torch.long),
                "caption": r["captions"][0], "all_captions": r["captions"],
                "source": "flickr"}



# ── Paper reference numbers (Florence-2-B zero-shot) ─────────────────────

PAPER_SCORES = {
    "COCO":     {"CIDEr": 133.0, "mAP": 34.7},
    "NoCaps":   {"CIDEr": 118.7},
    "TextCaps": {"CIDEr":  70.1},
    "Flickr30k":{"CIDEr":  None, "R@1": 83.6},  # R@1 requires retrieval eval
}





# ── HuggingFace Dataset Wrapper ───────────────────────────────────────────

def _import_hf_datasets():
    """Import HuggingFace datasets without being shadowed by local datasets.py."""
    import sys
    import importlib
    old_path = sys.path.copy()
    try:
        sys.path = [p for p in sys.path
                    if p not in ('', os.getcwd(),
                                 os.path.dirname(os.path.abspath(__file__)))]
        local_ds = sys.modules.pop('datasets', None)
        import datasets as hf_ds
        if local_ds is not None:
            sys.modules['datasets'] = local_ds
        return hf_ds
    finally:
        sys.path = old_path


hf_datasets = _import_hf_datasets()


class HFDatasetWrapper(torch.utils.data.Dataset):
    """Wrapper for HuggingFace captioning datasets (NoCaps, TextCaps)."""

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

        # Image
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
            except Exception:
                img = Image.new("RGB", (224, 224))
        else:
            img = img.convert("RGB")

        # Captions
        captions = []
        for key in ("annotations_captions", "reference_strs", "caption_str",
                    "caption", "text"):
            if key in item:
                captions = item[key]
                break
        if "annotations_dict" in item and "caption" in item["annotations_dict"]:
            captions = item["annotations_dict"]["caption"]
        elif "annotations" in item:
            ann = item["annotations"]
            if isinstance(ann, list):
                captions = ann
            elif isinstance(ann, dict) and "caption" in ann:
                captions = ann["caption"]

        if not isinstance(captions, list):
            captions = list(captions) if isinstance(captions, (tuple, np.ndarray)) \
                       else [captions]

        clean = []
        for c in captions:
            if isinstance(c, list):
                clean.extend([str(x) for x in c])
            else:
                clean.append(str(c))
        if not clean:
            clean = ["an image"]

        return {
            "image": img,
            "boxes": torch.zeros(0, 4, dtype=torch.float32),
            "classes": torch.full((0,), -1, dtype=torch.long),
            "caption": clean[0],
            "all_captions": clean,
            "source": self.dataset_path,
        }


# ── Collate for zero-shot (uses <CAPTION> task token always) ──────────────

def zs_collate_fn(batch, processor, task_token="<CAPTION>"):
    """Collate a batch; inject task_token into processor call."""
    images = [b["image"] for b in batch]
    bsz = len(batch)
    proc = processor(
        text=[task_token] * bsz,
        images=images,
        return_tensors="pt",
        padding=True,
    )
    all_captions = [b.get("all_captions", [b["caption"]]) for b in batch]
    gt_boxes = torch.zeros(bsz, 50, 4)
    gt_cls = torch.full((bsz, 50), -1, dtype=torch.long)
    for i, b in enumerate(batch):
        n = min(b["boxes"].shape[0], 50)
        if n > 0:
            gt_boxes[i, :n] = b["boxes"][:n]
            gt_cls[i, :n] = b["classes"][:n]
    return {**proc, "all_captions": all_captions,
            "gt_boxes": gt_boxes, "gt_cls": gt_cls,
            "images": images}


# ── Worker ────────────────────────────────────────────────────────────────

@torch.inference_mode()
def zeroshot_worker(rank, num_gpus, model_id, datasets_info, tmp_dir, args):
    """
    Worker process: evaluate base Florence-2 (zero-shot, no checkpoint).

    For each dataset:
      • Captioning  → generate with <CAPTION> token, compute CIDEr
      • Detection   → generate with <OD> token, parse boxes, compute mAP
        (COCO only; other datasets have no ground-truth boxes)
    """
    seed = args.seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device(f"cuda:{rank}")
    print(f"[ZS Worker {rank}] Starting on {device} (seed={seed})")

    # ── Load base model ──────────────────────────────────────────────────
    from transformers import AutoModelForCausalLM, AutoProcessor as _AP
    processor = _AP.from_pretrained(model_id, trust_remote_code=True)
    
    # 1. Direct float16 loading and SDPA (Flash Attention) for speed & memory
    dtype = torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        model_id, 
        trust_remote_code=True,
        torch_dtype=dtype,
        attn_implementation="sdpa"
    ).to(device)
    
    # 2. torch.compile for massive generation speedup
    if getattr(args, "compile", False):
        print(f"[ZS Worker {rank}] Compiling model via torch.compile()...")
        model = torch.compile(model)
        
    model.eval()
    torch.backends.cudnn.benchmark = True

    # ── Re-build datasets in worker ──────────────────────────────────────
    eval_datasets = {}
    ms = args.max_samples
    for ds_name, ds_type in datasets_info.items():
        if ds_type == "coco":
            eval_datasets[ds_name] = CocoGroundingDataset(
                args.coco_val_inst, args.coco_val_cap, args.coco_val_img,
                max_samples=ms, split="val")
        elif ds_type == "flickr":
            eval_datasets[ds_name] = Flickr30kDataset(
                args.flickr_img, args.flickr_ann, max_samples=ms)
        elif ds_type == "nocaps":
            eval_datasets[ds_name] = HFDatasetWrapper(
                "lmms-lab/nocaps", split="validation", max_samples=ms)
        elif ds_type == "textcaps":
            eval_datasets[ds_name] = HFDatasetWrapper(
                "lmms-lab/TextCaps", split="val", max_samples=ms)

    # ── Warm-up ──────────────────────────────────────────────────────────
    dtype = torch.float16
    dummy_ids = torch.zeros(1, 4, dtype=torch.long, device=device)
    dummy_pv = torch.randn(1, 3, 224, 224, device=device, dtype=dtype)
    for _ in range(2):
        with torch.amp.autocast("cuda", dtype=torch.float16):
            try:
                model.generate(input_ids=dummy_ids, pixel_values=dummy_pv,
                                max_new_tokens=5, num_beams=1)
            except Exception:
                pass
    del dummy_ids, dummy_pv
    torch.cuda.synchronize(device)

    worker_results = {}

    for ds_name, ds in eval_datasets.items():
        total_len = len(ds)
        if total_len == 0:
            continue

        shard_size = (total_len + num_gpus - 1) // num_gpus
        start_idx = rank * shard_size
        end_idx = min(total_len, start_idx + shard_size)
        if start_idx >= total_len:
            continue

        print(f"[ZS Worker {rank}] {ds_name}: samples {start_idx}–{end_idx-1}")

        subset = torch.utils.data.Subset(ds, list(range(start_idx, end_idx)))
        do_detection = (ds_name == "COCO")

        # ── Captioning pass ──────────────────────────────────────────────
        cap_loader = torch.utils.data.DataLoader(
            subset, batch_size=args.batch_size,
            shuffle=False, num_workers=args.num_workers, pin_memory=True,
            prefetch_factor=4 if args.num_workers > 0 else None,
            collate_fn=partial(zs_collate_fn, processor=processor,
                               task_token="<CAPTION>"),
        )

        all_cands, all_refs, cap_latencies = [], [], []
        sample_idx_offset = start_idx

        for batch in tqdm(cap_loader,
                          desc=f"ZS W{rank} {ds_name} [CAP]",
                          position=rank * 2, leave=False):
            pv = batch["pixel_values"].to(device, dtype=torch.float16)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch.get("attention_mask", None)
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            bsz = pv.size(0)
            batch_refs = batch["all_captions"]

            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.float16):
                gen_ids = model.generate(
                    input_ids=input_ids,
                    pixel_values=pv,
                    attention_mask=attention_mask,
                    max_new_tokens=args.max_new_tokens,
                    num_beams=args.num_beams,
                    do_sample=False,
                    early_stopping=True,
                )
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            cap_latencies.extend([dt / bsz] * bsz)

            texts = processor.batch_decode(gen_ids, skip_special_tokens=False)
            for i in range(bsz):
                parsed = processor.post_process_generation(
                    texts[i], task="<CAPTION>", image_size=(224, 224)
                )
                text = parsed.get("<CAPTION>", texts[i])
                if isinstance(text, str):
                    text = text.replace("<s>", "").replace("</s>", "").replace("<pad>", "").strip()
                all_cands.append(text)
                all_refs.append(batch_refs[i])
            sample_idx_offset += bsz
            torch.cuda.empty_cache()

        # ── Category-aware detection: fuzzy-match Florence-2 labels → COCO ids ─
        # Load the real COCO GT so we get the 80 category names and real image ids.
        # This matches the notebook approach (mAP≈31) vs class-agnostic (mAP≈22).
        import json as _json
        with open(args.coco_val_inst) as _f:
            _inst = _json.load(_f)
        _catname_to_id = {c["name"]: c["id"] for c in _inst["categories"]}
        _id2img = {im["id"]: im for im in _inst["images"]}
        # Map sequential dataset index → real COCO image id
        _seq_to_coco_id = {}  # filled as we iterate

        def match_category(label, cat_dict):
            """Fuzzy-match Florence-2 label → COCO category id (1-indexed).
            Returns None if no match found (box is dropped)."""
            label = label.lower().strip()
            if label in cat_dict:
                return cat_dict[label]
            for name, cid in cat_dict.items():
                if name in label or label in name:
                    return cid
            return None

        # ── Detection pass (COCO only) ───────────────────────────────────
        # For category-aware eval we use the REAL COCO instances JSON as GT
        # (loaded above). Predictions are matched by real COCO image_id.
        od_pred_list = []
        od_latencies = []
        _processed_real_ids = []   # real COCO image ids we've seen

        if do_detection:
            od_loader = torch.utils.data.DataLoader(
                subset, batch_size=args.batch_size,
                shuffle=False, num_workers=args.num_workers, pin_memory=True,
                prefetch_factor=4 if args.num_workers > 0 else None,
                collate_fn=partial(zs_collate_fn, processor=processor,
                                   task_token="<OD>"),
            )
            sample_idx_offset_od = start_idx

            for batch in tqdm(od_loader,
                              desc=f"ZS W{rank} {ds_name} [OD]",
                              position=rank * 2 + 1, leave=False):
                pv = batch["pixel_values"].to(device, dtype=torch.float16)
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch.get("attention_mask", None)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(device)
                bsz = pv.size(0)
                images = batch["images"]

                t0 = time.perf_counter()
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    gen_ids = model.generate(
                        input_ids=input_ids,
                        pixel_values=pv,
                        attention_mask=attention_mask,
                        max_new_tokens=args.max_new_tokens_od,
                        num_beams=args.num_beams,
                        do_sample=False,
                        early_stopping=True,
                    )
                torch.cuda.synchronize(device)
                dt = time.perf_counter() - t0
                od_latencies.extend([dt / bsz] * bsz)

                texts = processor.batch_decode(gen_ids, skip_special_tokens=False)

                for i in range(bsz):
                    seq_idx = sample_idx_offset_od + i
                    # Map dataset sequential index → real COCO image id.
                    # ds.records[seq_idx]["file_name"] gives the filename;
                    # look it up in _id2img by file_name.
                    try:
                        rec = ds.dataset.records[seq_idx] if hasattr(ds, 'dataset') \
                              else ds.records[seq_idx]
                        fname = rec["file_name"]
                        real_img_id = next(
                            im["id"] for im in _inst["images"]
                            if im["file_name"] == fname
                        )
                    except Exception:
                        real_img_id = seq_idx  # fallback

                    _processed_real_ids.append(real_img_id)

                    # Predictions: parse <OD> output in original image coords
                    orig_w, orig_h = images[i].size
                    od_text = texts[i]
                    parsed = processor.post_process_generation(
                        od_text, task="<OD>", image_size=(orig_w, orig_h)
                    )

                    od_data = parsed.get("<OD>", {})
                    bboxes = od_data.get("bboxes", [])
                    labels = od_data.get("labels", [])

                    for box_idx, (bbox, label) in enumerate(zip(bboxes, labels)):
                        if getattr(args, "class_agnostic", False):
                            cat_id = 0
                        else:
                            cat_id = match_category(label, _catname_to_id)
                            if cat_id is None:
                                continue   # drop unmatched labels
                        x1, y1, x2, y2 = bbox
                        w = x2 - x1
                        h = y2 - y1
                        if w > 0 and h > 0:
                            # Rank-based score: first box = highest confidence
                            score = max(0.01, 1.0 - box_idx / max(len(bboxes), 1))
                            od_pred_list.append({
                                "image_id": real_img_id,
                                "category_id": cat_id,
                                "bbox": [float(x1), float(y1), float(w), float(h)],
                                "score": round(float(score), 4),
                            })

                sample_idx_offset_od += bsz
                torch.cuda.empty_cache()

        # Build od_images / od_gt_list from REAL COCO data for the images we processed
        od_images = []
        od_gt_list = []
        aid_counter = start_idx * 1000
        seen = set()
        for real_id in _processed_real_ids:
            if real_id in seen:
                continue
            seen.add(real_id)
            im_info = _id2img.get(real_id, {})
            od_images.append({
                "id": real_id,
                "width": im_info.get("width", 640),
                "height": im_info.get("height", 480),
            })
        # GT annotations come straight from the COCO JSON for the processed images
        for ann in _inst["annotations"]:
            if ann["image_id"] in seen and not ann.get("iscrowd", 0):
                od_gt_list.append({
                    "id": aid_counter,
                    "image_id": ann["image_id"],
                    "category_id": 0 if getattr(args, "class_agnostic", False) else ann["category_id"],
                    "bbox": ann["bbox"],
                    "area": ann["area"],
                    "iscrowd": 0,
                })
                aid_counter += 1
        del _inst, _id2img, _catname_to_id  # free memory

        # Build categories list from GT annotations (deduped by id)
        if getattr(args, "class_agnostic", False):
            od_categories = [{"id": 0, "name": "object"}]
        else:
            _cat_ids_seen = sorted(set(a["category_id"] for a in od_gt_list))
            # Try to get names from the COCO JSON (already deleted, use placeholders)
            od_categories = [{"id": cid, "name": str(cid)} for cid in _cat_ids_seen]
            if not od_categories:
                od_categories = [{"id": 1, "name": "object"}]

        worker_results[ds_name] = {
            # Captioning
            "all_cands": all_cands,
            "all_refs": all_refs,
            "cap_latencies": cap_latencies,
            # Detection (COCO only)
            "od_images": od_images,
            "od_gt_list": od_gt_list,
            "od_pred_list": od_pred_list,
            "od_latencies": od_latencies,
            "od_categories": od_categories,
        }

    out_file = os.path.join(tmp_dir, f"zs_worker_{rank}_results.pt")
    torch.save(worker_results, out_file)
    print(f"[ZS Worker {rank}] Done → {out_file}")


# ── Metric helpers ────────────────────────────────────────────────────────

def compute_cider(all_cands, all_refs):
    """Return CIDEr score × 100. Returns 0.0 if unavailable."""
    if not all_cands:
        return 0.0
    try:
        from pycocoevalcap.cider.cider import Cider
        from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
        
        gts = {i: [{"caption": c} for c in refs] for i, refs in enumerate(all_refs)}
        res = {i: [{"caption": c}] for i, c in enumerate(all_cands)}
        
        tokenizer = PTBTokenizer()
        gts_tok = tokenizer.tokenize(gts)
        res_tok = tokenizer.tokenize(res)
        
        score, _ = Cider().compute_score(gts_tok, res_tok)
        return float(score) * 100
    except ImportError:
        print("[WARN] pycocoevalcap not installed — CIDEr = 0.0")
        return 0.0
    except Exception as e:
        print(f"[WARN] CIDEr computation failed: {e}")
        return 0.0


def compute_coco_map(od_images, od_gt_list, od_pred_list, categories):
    """
    Run COCOeval and return (mAP, AP50, AR100). Returns (0,0,0) on failure.
    """
    if not od_pred_list:
        return 0.0, 0.0, 0.0
    try:
        import tempfile
        import json
        import os
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        gt_dict = {
            "images": od_images,
            "annotations": od_gt_list,
            "categories": categories,
        }

        # Write both GT and DT to temp files so pycocotools can load them.
        gt_tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
        json.dump(gt_dict, gt_tmp)
        gt_tmp.close()

        dt_tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
        json.dump(od_pred_list, dt_tmp)
        dt_tmp.close()

        coco_gt = COCO(gt_tmp.name)
        coco_dt = coco_gt.loadRes(dt_tmp.name)
        ev = COCOeval(coco_gt, coco_dt, "bbox")

        # Use all images (including those with no predictions) for a correct
        # COCO-standard evaluation; restricting to pred images inflates mAP.
        img_ids = sorted(set(im["id"] for im in od_images))
        ev.params.imgIds = img_ids
        # Evaluate over all categories present in GT
        ev.params.catIds = sorted(set(c["id"] for c in categories))

        ev.evaluate()
        ev.accumulate()
        ev.summarize()

        os.unlink(gt_tmp.name)
        os.unlink(dt_tmp.name)

        return float(ev.stats[0]) * 100, float(ev.stats[1]) * 100, float(ev.stats[8]) * 100
    except Exception as e:
        print(f"[ERR] COCOeval failed: {e}")
        return 0.0, 0.0, 0.0


def latency_stats(latencies_sec):
    """Return dict with avg/median/min/max in ms."""
    if not latencies_sec:
        return {}
    arr = np.array(latencies_sec) * 1000
    return {
        "avg_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "median_ms": float(np.median(arr)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "n": len(latencies_sec),
    }


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Zero-shot evaluation of base Florence-2 (all paper tasks)"
    )
    
    # Dataset path defaults (fallback)
    DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
    
    parser.add_argument("--model_id", type=str,
                        default="microsoft/Florence-2-base",
                        help="HuggingFace model ID (default: microsoft/Florence-2-base)")
    parser.add_argument("--coco_val_img", type=str, default=f"{DATA_ROOT}/coco2017/val2017")
    parser.add_argument("--coco_val_inst", type=str, default=f"{DATA_ROOT}/coco2017/annotations/instances_val2017.json")
    parser.add_argument("--coco_val_cap", type=str, default=f"{DATA_ROOT}/coco2017/annotations/captions_val2017.json")
    parser.add_argument("--coco_val_json", type=str, default=f"{DATA_ROOT}/coco2017/annotations/instances_val2017.json",
                        help="COCO instances JSON for OD evaluation (default: same as --coco_val_inst)")
    parser.add_argument("--flickr_img", type=str, default=f"{DATA_ROOT}/flickr/flickr30k_images/flickr30k_images")
    parser.add_argument("--flickr_ann", type=str, default=f"{DATA_ROOT}/flickr/flickr30k_images/results.csv")
    
    parser.add_argument("--max_samples", type=int, default=0,
                        help="Max samples per dataset (0 = full dataset)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size per GPU (64 works well for 24GB VRAM)")
    parser.add_argument("--num_workers", type=int, default=8,
                        help="DataLoader workers per GPU")
    parser.add_argument("--compile", action="store_true",
                        help="Enable torch.compile for generation (significant speedup)")
    parser.add_argument("--max_new_tokens", type=int, default=80,
                        help="Max new tokens for captioning generation")
    parser.add_argument("--max_new_tokens_od", type=int, default=1024,
                        help="Max new tokens for OD generation (needs more for many objects)")
    parser.add_argument("--num_beams", type=int, default=3,
                        help="Beam search width for captioning (3 = fast, 5 = paper quality)")
    parser.add_argument("--tmp_dir", type=str, default="./zs_eval_tmp",
                        help="Temp directory for worker output files")
    parser.add_argument("--out_json", type=str, default="./zero_shot_results.json",
                        help="Path to save final results JSON")
    parser.add_argument("--skip_coco_cap", action="store_true")
    parser.add_argument("--skip_coco_od", action="store_true",
                        help="Skip COCO OD evaluation (saves time if only captioning needed)")
    parser.add_argument("--skip_nocaps", action="store_true")
    parser.add_argument("--skip_textcaps", action="store_true")
    parser.add_argument("--skip_flickr", action="store_true")
    parser.add_argument("--class_agnostic", action="store_true",
                        help="Evaluate COCO OD in class-agnostic mode (all boxes -> category_id=0)")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        print("ERROR: No GPUs found!")
        return

    print("=" * 70)
    print("  ZERO-SHOT EVALUATION — Florence-2 base (no fine-tuning)")
    print("=" * 70)
    print(f"  Model   : {args.model_id}")
    print(f"  GPUs    : {num_gpus}")
    print(f"  Samples : {args.max_samples if args.max_samples > 0 else 'full'}")
    print(f"  Seed    : {args.seed}")
    print(f"  Beams   : {args.num_beams}")
    print("=" * 70)

    # ── Dataset registry ─────────────────────────────────────────────────
    datasets_info = {}
    if not args.skip_coco_cap or not args.skip_coco_od:
        datasets_info["COCO"] = "coco"
    if not args.skip_flickr:
        datasets_info["Flickr30k"] = "flickr"
    if not args.skip_nocaps:
        datasets_info["NoCaps"] = "nocaps"
    if not args.skip_textcaps:
        datasets_info["TextCaps"] = "textcaps"

    if not datasets_info:
        print("ERROR: All datasets skipped! Remove some --skip_* flags.")
        return

    os.makedirs(args.tmp_dir, exist_ok=True)

    # ── Spawn multi-GPU workers ──────────────────────────────────────────
    print(f"\nSpawning {num_gpus} GPU workers…")
    mp.spawn(
        zeroshot_worker,
        args=(num_gpus, args.model_id, datasets_info, args.tmp_dir, args),
        nprocs=num_gpus,
        join=True,
    )

    # ── Gather results from all workers ──────────────────────────────────
    print("\nGathering results…")
    merged = {ds: {
        "all_cands": [], "all_refs": [], "cap_latencies": [],
        "od_images": [], "od_gt_list": [], "od_pred_list": [],
        "od_latencies": [], "od_categories": {},  # dict keyed by cat_id
    } for ds in datasets_info}

    for rank in range(num_gpus):
        res_file = os.path.join(args.tmp_dir, f"zs_worker_{rank}_results.pt")
        if not os.path.exists(res_file):
            print(f"  WARNING: No result file from worker {rank}")
            continue
        wr = torch.load(res_file, map_location="cpu", weights_only=False)
        for ds_name, data in wr.items():
            if ds_name not in merged:
                continue
            merged[ds_name]["all_cands"].extend(data["all_cands"])
            merged[ds_name]["all_refs"].extend(data["all_refs"])
            merged[ds_name]["cap_latencies"].extend(data["cap_latencies"])
            merged[ds_name]["od_images"].extend(data["od_images"])
            merged[ds_name]["od_gt_list"].extend(data["od_gt_list"])
            merged[ds_name]["od_pred_list"].extend(data["od_pred_list"])
            merged[ds_name]["od_latencies"].extend(data["od_latencies"])
            # Merge categories (dedup by id)
            for cat in data.get("od_categories", []):
                merged[ds_name]["od_categories"][cat["id"]] = cat

    # Convert od_categories from dict → list
    for ds in merged:
        merged[ds]["od_categories"] = sorted(
            merged[ds]["od_categories"].values(), key=lambda c: c["id"]
        ) or [{"id": 1, "name": "object"}]

    # ── Compute metrics ───────────────────────────────────────────────────
    final_metrics = {}

    print("\n" + "=" * 70)
    print("  COMPUTING METRICS")
    print("=" * 70)

    for ds_name in datasets_info:
        data = merged[ds_name]
        n_cap = len(data["all_cands"])
        n_od = len(data["od_images"])
        if n_cap == 0 and n_od == 0:
            print(f"  [{ds_name}] No results — skipping")
            continue

        print(f"\n  [{ds_name}]")
        ds_m = {}

        # Captioning metrics
        if n_cap > 0:
            print(f"    Captioning samples : {n_cap}")
            cider = compute_cider(data["all_cands"], data["all_refs"])
            ds_m["CIDEr"] = cider
            lat = latency_stats(data["cap_latencies"])
            ds_m["cap_latency"] = lat
            print(f"    CIDEr  : {cider:.2f}")
            if lat:
                print(f"    Latency: avg={lat['avg_ms']:.1f}ms  "
                      f"median={lat['median_ms']:.1f}ms  "
                      f"std={lat['std_ms']:.1f}ms")

            # Show a few examples
            print(f"    Examples:")
            for i in range(min(3, n_cap)):
                ref0 = data["all_refs"][i][0] if data["all_refs"][i] else "N/A"
                print(f"      [{i}] Ref : {ref0[:90]}")
                print(f"           Pred: {data['all_cands'][i][:90]}")

        # Detection metrics (COCO only)
        if n_od > 0 and not args.skip_coco_od:
            print(f"\n    Detection samples  : {n_od}")
            print(f"    OD GT annotations  : {len(data['od_gt_list'])}")
            print(f"    OD predictions     : {len(data['od_pred_list'])}")
            mAP, AP50, AR100 = compute_coco_map(
                data["od_images"], data["od_gt_list"], data["od_pred_list"],
                data.get("od_categories", [{"id": 1, "name": "object"}]))
            ds_m["mAP"] = mAP
            ds_m["AP50"] = AP50
            ds_m["AR100"] = AR100
            lat_od = latency_stats(data["od_latencies"])
            ds_m["od_latency"] = lat_od
            print(f"    mAP    : {mAP:.2f}")
            print(f"    AP50   : {AP50:.2f}")
            print(f"    AR100  : {AR100:.2f}")
            if lat_od:
                print(f"    OD Latency: avg={lat_od['avg_ms']:.1f}ms")

        final_metrics[ds_name] = ds_m

    # ── Summary table (matches Florence paper Table 3) ────────────────────
    print("\n" + "=" * 70)
    print("  SUMMARY — Zero-Shot (Florence-2-base, no fine-tuning)")
    print("  Comparison to Florence-2-B paper results (Table 3)")
    print("=" * 70)

    print(f"\n{'Dataset':<16} {'Task':<12} {'Metric':<8} "
          f"{'Ours':>10} {'Paper (B)':>10} {'Delta':>8}")
    print("-" * 68)

    rows = [
        ("COCO val2017",  "Captioning", "CIDEr",  "COCO",      "CIDEr"),
        ("COCO val2017",  "Detection",  "mAP",    "COCO",      "mAP"),
        ("COCO val2017",  "Detection",  "AP50",   "COCO",      "AP50"),
        ("NoCaps val",    "Captioning", "CIDEr",  "NoCaps",    "CIDEr"),
        ("TextCaps val",  "Captioning", "CIDEr",  "TextCaps",  "CIDEr"),
        ("Flickr30k",     "Captioning", "CIDEr",  "Flickr30k", "CIDEr"),
    ]

    for display, task, metric, ds_key, metric_key in rows:
        if ds_key not in final_metrics:
            continue
        our_val = final_metrics[ds_key].get(metric_key, None)
        paper_val = PAPER_SCORES.get(ds_key, {}).get(metric_key, None)
        
        ours_str = f"{our_val:.1f}" if our_val is not None else "   —"
        paper_str = f"{paper_val:.1f}" if paper_val is not None else "   —"
        
        if our_val is not None and paper_val is not None:
            delta = our_val - paper_val
            sign = "+" if delta >= 0 else ""
            delta_str = f"{sign}{delta:.1f}"
        else:
            delta_str = "      —"
        print(f"{display:<16} {task:<12} {metric:<8} "
              f"{ours_str:>10} {paper_str:>10} {delta_str:>8}")

    print("-" * 68)
    print("  Paper: Florence-2-B zero-shot (0.23B params, pre-trained on FLD-5B)")
    od_mode_note = (
        "class-agnostic evaluation (all objects -> category_id=0)"
        if args.class_agnostic
        else "80-class category-aware evaluation (fuzzy-matched to COCO categories)"
    )
    print(f"  Note : COCO Detection mAP uses {od_mode_note}")
    print("         Flickr30k R@1=83.6 (paper) requires retrieval eval, not shown here")
    print("=" * 70)

    # ── Full results table ────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  FULL METRIC TABLE")
    print("=" * 70)
    print(f"{'Dataset':<16} {'CIDEr':>8} "
          f"{'mAP':>8} {'AP50':>8} {'AR100':>8} {'Lat(ms)':>9}")
    print("-" * 70)
    for ds_name, m in final_metrics.items():
        cider  = f"{m.get('CIDEr', 0):.1f}"  if "CIDEr"  in m else "—"
        mAP    = f"{m.get('mAP', 0):.1f}"    if "mAP"    in m else "—"
        ap50   = f"{m.get('AP50', 0):.1f}"   if "AP50"   in m else "—"
        ar100  = f"{m.get('AR100', 0):.1f}"  if "AR100"  in m else "—"
        lat = m.get("cap_latency", m.get("od_latency", {}))
        lat_s  = f"{lat.get('avg_ms', 0):.1f}" if lat else "—"
        print(f"{ds_name:<16} {cider:>8} "
              f"{mAP:>8} {ap50:>8} {ar100:>8} {lat_s:>9}")
    print("=" * 70)

    # ── Save JSON ─────────────────────────────────────────────────────────
    out = {
        "model_id": args.model_id,
        "max_samples": args.max_samples,
        "seed": args.seed,
        "num_beams": args.num_beams,
        "class_agnostic": args.class_agnostic,
        "metrics": final_metrics,
        "paper_reference": PAPER_SCORES,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Results saved → {args.out_json}")
    print("=" * 70)

    return final_metrics


# ── Entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    main()
