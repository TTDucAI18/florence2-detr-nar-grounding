"""
Florence-2 DETR NAR — Linear Projection Only — Dataset Loading
================================================================
Multi-source datasets: COCO 2017, Flickr30k, Visual Genome.
Collate function adapted for detection-only pipeline (no caption labels).
"""
import gc
import json as _json
import random
from pathlib import Path
from typing import List

import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset


# ── COCO 2017 ──────────────────────────────────────────────────────────────

class CocoGroundingDataset(Dataset):
    """COCO 2017 -- instances (object detection) + captions. Groups by image."""

    def __init__(self, inst_json, cap_json, img_dir, max_samples=0, split="train"):
        with open(inst_json) as f:
            inst = _json.load(f)
        with open(cap_json) as f:
            caps = _json.load(f)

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
            bbox = ann["bbox"]  # COCO xywh
            if bbox[2] < 1 or bbox[3] < 1:
                continue
            iw, ih = im["width"], im["height"]
            box_norm = (
                bbox[0] / iw,
                bbox[1] / ih,
                min((bbox[0] + bbox[2]) / iw, 1.0),
                min((bbox[1] + bbox[3]) / ih, 1.0),
            )
            if ann["image_id"] not in img2anns:
                img2anns[ann["image_id"]] = {
                    "file_name": im["file_name"],
                    "boxes": [],
                    "categories": [],
                    "all_captions": img2caps.get(ann["image_id"], ["an image"]),
                }
            img2anns[ann["image_id"]]["boxes"].append(box_norm)
            img2anns[ann["image_id"]]["categories"].append(
                id2cat.get(ann["category_id"], "object")
            )

        self.records = list(img2anns.values())
        if max_samples > 0 and len(self.records) > max_samples:
            random.shuffle(self.records)
            self.records = self.records[:max_samples]
        self.img_dir = Path(img_dir)

        del inst, caps, img2anns, id2img, id2cat, img2caps
        gc.collect()

        total_boxes = sum(len(r["boxes"]) for r in self.records)
        print(f"  [COCO {split}] {len(self.records)} images, {total_boxes} boxes")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        try:
            with Image.open(self.img_dir / r["file_name"]) as _f:
                img = _f.convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), (128, 128, 128))

        boxes = torch.tensor(r["boxes"], dtype=torch.float32)
        classes = torch.zeros(len(r["boxes"]), dtype=torch.long)  # all fg=0
        caption = ", ".join(list(set(r["categories"]))[:5])
        return {
            "image": img,
            "boxes": boxes,
            "classes": classes,
            "caption": caption,
            "all_captions": r["all_captions"],
        }


# ── Flickr30k ──────────────────────────────────────────────────────────────

class Flickr30kDataset(Dataset):
    """Flickr30k -- image + caption pairs (captioning only, no bbox)."""

    def __init__(self, img_dir, ann_csv, max_samples=0):
        self.img_dir = Path(img_dir)
        self.records = []
        if not Path(ann_csv).is_file():
            print(f"  [Flickr30k] SKIP -- {ann_csv} not found")
            return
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
            print(f"  [Flickr30k] Error parsing CSV: {e}")
            return
        if max_samples > 0 and len(self.records) > max_samples:
            random.shuffle(self.records)
            self.records = self.records[:max_samples]
        del df, grouped
        gc.collect()
        print(f"  [Flickr30k] {len(self.records)} images")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        try:
            with Image.open(self.img_dir / r["file_name"]) as _f:
                img = _f.convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), (128, 128, 128))
        cap = r["captions"][0]
        return {
            "image": img,
            "boxes": torch.zeros(0, 4, dtype=torch.float32),
            "classes": torch.full((0,), -1, dtype=torch.long),
            "caption": cap,
            "all_captions": r["captions"],
        }


# ── Visual Genome ──────────────────────────────────────────────────────────

class VisualGenomeDataset(Dataset):
    """Visual Genome v1.4 - objects grouped by image."""

    def __init__(self, objects_json, coco_img_dirs, max_samples=0):
        self.img_dirs = [Path(d) for d in coco_img_dirs if Path(d).is_dir()]
        self.records = []
        if not Path(objects_json).is_file():
            print(f"  [VG] SKIP - {objects_json} not found")
            return
        try:
            print(f"  [VG] Loading {objects_json} ...", flush=True)
            with open(objects_json) as f:
                data = _json.load(f)
            for item in data:
                img_id = item.get("image_id", item.get("id"))
                boxes, names = [], []
                for obj in item.get("objects", [])[:20]:
                    x = obj.get("x", 0)
                    y = obj.get("y", 0)
                    w = obj.get("w", obj.get("width", 0))
                    h = obj.get("h", obj.get("height", 0))
                    obj_names = obj.get("names", [])
                    name = obj_names[0] if obj_names else "object"
                    if w < 5 or h < 5 or not name:
                        continue
                    boxes.append((x, y, w, h))
                    names.append(name)
                if boxes:
                    self.records.append({
                        "image_id": img_id,
                        "boxes_xywh": boxes,
                        "names": names,
                    })
        except Exception as e:
            print(f"  [VG] Error: {e}")
            return

        if max_samples > 0 and len(self.records) > max_samples:
            random.shuffle(self.records)
            self.records = self.records[:max_samples]
        del data
        gc.collect()

        if self.records and self.img_dirs:
            found = sum(1 for r in self.records[:100] if self._find_img(r["image_id"]))
            total_boxes = sum(len(r["boxes_xywh"]) for r in self.records)
            print(f"  [VG] {len(self.records)} images, {total_boxes} boxes, img hit: {found}/100")
            if found == 0:
                print("  [VG] WARNING: no images found, skipping VG")
                self.records = []
        self._precompute_paths()

    def _find_img(self, image_id):
        coco_name = f"{int(image_id):012d}.jpg"
        for d in self.img_dirs:
            p = d / coco_name
            if p.is_file():
                return p
        for d in self.img_dirs:
            p = d / f"{image_id}.jpg"
            if p.is_file():
                return p
        return None

    def _precompute_paths(self):
        self._img_paths = [self._find_img(r["image_id"]) for r in self.records]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        img_path = self._img_paths[idx]
        if img_path:
            try:
                with Image.open(img_path) as _f:
                    img = _f.convert("RGB")
                iw, ih = img.size
            except Exception:
                img = Image.new("RGB", (224, 224), (128, 128, 128))
                iw, ih = 224, 224
        else:
            img = Image.new("RGB", (224, 224), (128, 128, 128))
            iw, ih = 224, 224

        boxes = [
            (x / max(iw, 1), y / max(ih, 1),
             min((x + w) / max(iw, 1), 1.0), min((y + h) / max(ih, 1), 1.0))
            for (x, y, w, h) in r["boxes_xywh"]
        ]
        caption = ", ".join(list(set(r["names"]))[:5])
        return {
            "image": img,
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "classes": torch.zeros(len(boxes), dtype=torch.long),
            "caption": caption,
            "all_captions": [caption],
        }


# ── Collate function (detection-only) ─────────────────────────────────────

def collate_fn(batch, processor, max_gt=50):
    """Collate function for DataLoader — detection only (no caption labels).

    Returns:
        dict with keys: pixel_values, gt_boxes, gt_cls, all_captions
    """
    images = [b["image"] for b in batch]
    all_captions = [b.get("all_captions", [b["caption"]]) for b in batch]
    bsz = len(batch)

    # Use a dummy prompt just for the image processor
    prompt = "<CAPTION>"
    texts = [prompt] * bsz
    proc = processor(text=texts, images=images, return_tensors="pt", padding=True)

    gt_boxes = torch.zeros(bsz, max_gt, 4)
    gt_cls = torch.full((bsz, max_gt), -1, dtype=torch.long)
    for i, b in enumerate(batch):
        n_boxes = min(b["boxes"].shape[0], max_gt)
        if n_boxes > 0:
            gt_boxes[i, :n_boxes] = b["boxes"][:n_boxes]
            gt_cls[i, :n_boxes] = b["classes"][:n_boxes]

    return {
        "pixel_values": proc["pixel_values"],
        "gt_boxes": gt_boxes,
        "gt_cls": gt_cls,
        "all_captions": all_captions,
    }


# ── Dataset builders ───────────────────────────────────────────────────────

def build_datasets_for_phase(cfg, phase="train"):
    """Build ConcatDataset for training from all available sources."""
    all_ds = []
    ms = cfg.get("MAX_TRAIN_SAMPLES", 0)

    # 1. COCO 2017
    inst = cfg["COCO_TRAIN_INST"] if phase == "train" else cfg["COCO_VAL_INST"]
    cap = cfg["COCO_TRAIN_CAP"] if phase == "train" else cfg["COCO_VAL_CAP"]
    idir = cfg["COCO_TRAIN_IMG"] if phase == "train" else cfg["COCO_VAL_IMG"]
    if Path(inst).is_file():
        all_ds.append(CocoGroundingDataset(inst, cap, idir, max_samples=ms, split=phase))

    # 2. Flickr30k
    skip_flickr = cfg.get("SKIP_FLICKR_PHASE1", False)
    if phase == "train" and not skip_flickr and Path(cfg.get("FLICKR_ANN", "")).is_file():
        ds = Flickr30kDataset(cfg["FLICKR_IMG"], cfg["FLICKR_ANN"], max_samples=ms)
        if len(ds) > 0:
            all_ds.append(ds)
    elif skip_flickr:
        print("  [Flickr30k] SKIPPED (Phase 1: no boxes, florence frozen)")

    # 3. Visual Genome
    vg_obj = cfg.get("VG_OBJECTS", "")
    if phase == "train" and Path(vg_obj).is_file():
        vg_img_dirs = cfg.get("VG_IMG_DIRS", [])
        ds = VisualGenomeDataset(vg_obj, vg_img_dirs, max_samples=ms)
        if len(ds) > 0:
            all_ds.append(ds)

    gc.collect()
    if not all_ds:
        raise RuntimeError(f"No datasets found for phase={phase}!")
    combined = ConcatDataset(all_ds) if len(all_ds) > 1 else all_ds[0]
    print(f"[{phase}] Total: {len(combined)} samples from {len(all_ds)} source(s)")
    return combined


def build_eval_datasets(cfg):
    """Build eval dataset dict (COCO val only)."""
    result = {}
    ms = cfg.get("MAX_EVAL_SAMPLES", 5000)
    inst = cfg["COCO_VAL_INST"]
    cap = cfg["COCO_VAL_CAP"]
    idir = cfg["COCO_VAL_IMG"]
    if Path(inst).is_file():
        result["coco2017/val"] = CocoGroundingDataset(inst, cap, idir, max_samples=ms, split="val")
    return result


def check_all_datasets(cfg):
    """Validate dataset paths before training."""
    print("=" * 60)
    print("  DATASET FORMAT CHECK")
    print("=" * 60)
    ok = True
    for label, p in [
        ("COCO train inst", cfg["COCO_TRAIN_INST"]),
        ("COCO val inst",   cfg["COCO_VAL_INST"]),
        ("COCO train cap",  cfg["COCO_TRAIN_CAP"]),
        ("COCO val cap",    cfg["COCO_VAL_CAP"]),
    ]:
        s = "OK" if Path(p).is_file() else "MISSING"
        print(f"  [{s}] {label}: {p}")
        if s == "MISSING":
            ok = False
    for label, p in [
        ("COCO train img", cfg["COCO_TRAIN_IMG"]),
        ("COCO val img",   cfg["COCO_VAL_IMG"]),
    ]:
        s = "OK" if Path(p).is_dir() else "MISSING"
        print(f"  [{s}] {label}: {p}")
        if s == "MISSING":
            ok = False
    fp = cfg.get("FLICKR_ANN", "")
    print(f"  [{'OK' if Path(fp).is_file() else 'SKIP'}] Flickr30k: {fp}")
    vp = cfg.get("VG_OBJECTS", "")
    print(f"  [{'OK' if Path(vp).is_file() else 'SKIP'}] Visual Genome: {vp}")
    if not ok:
        print("\n  Format check: FAILED - fix paths above!")
    else:
        print(f"\n  Format check: PASSED")
    return ok
