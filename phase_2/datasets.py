"""
Florence-2 DETR NAR — Phase 2 Datasets (Standalone)
=====================================================
COCO 2017, Flickr30k (captioning), Visual Genome (grouped by image),
Additional JSONL datasets (grounding, with epoch-based sharding),
HuggingFace captioning datasets (NoCaps, TextCaps) loaded via pre-cached pickle.
"""
import gc
import json as _json
import os
import pickle
import random
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset


# ── Rank-aware print (suppress rank-1 duplicates in DDP) ─────────────────
def _rank0_print(*args, **kwargs):
    """Print only on rank 0 to avoid duplicate logs in DDP."""
    if int(os.environ.get("RANK", "0")) == 0:
        print(*args, **kwargs)


class CocoGroundingDataset(Dataset):
    """COCO 2017 — instances + captions, grouped by image."""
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
        _rank0_print(f"  [COCO {split}] {len(self.records)} images, {total_boxes} boxes")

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


class Flickr30kDataset(Dataset):
    """Flickr30k — captioning only (no bounding boxes)."""
    def __init__(self, img_dir, ann_csv, max_samples=0):
        self.img_dir = Path(img_dir)
        self.records = []
        if not Path(ann_csv).is_file():
            _rank0_print(f"  [Flickr30k] SKIP — {ann_csv} not found"); return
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
            _rank0_print(f"  [Flickr30k] Error: {e}"); return
        if max_samples > 0 and len(self.records) > max_samples:
            random.shuffle(self.records)
            self.records = self.records[:max_samples]
        del df, grouped; gc.collect()
        _rank0_print(f"  [Flickr30k] {len(self.records)} images")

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


class VisualGenomeDataset(Dataset):
    """Visual Genome v1.4 — objects grouped by image."""
    def __init__(self, objects_json, img_dirs, max_samples=0):
        self.img_dirs = [Path(d) for d in img_dirs if Path(d).is_dir()]
        self.records = []
        if not Path(objects_json).is_file():
            _rank0_print(f"  [VG] SKIP — not found"); return
        _rank0_print(f"  [VG] Loading {objects_json} ...", flush=True)
        with open(objects_json) as f:
            data = _json.load(f)
        for item in data:
            img_id = item.get("image_id", item.get("id"))
            boxes, names = [], []
            for obj in item.get("objects", [])[:20]:
                x, y = obj.get("x", 0), obj.get("y", 0)
                w = obj.get("w", obj.get("width", 0))
                h = obj.get("h", obj.get("height", 0))
                name = (obj.get("names", []) or ["object"])[0]
                if w < 5 or h < 5: continue
                boxes.append((x, y, w, h)); names.append(name)
            if boxes:
                self.records.append({"image_id": img_id, "boxes_xywh": boxes, "names": names})
        if max_samples > 0 and len(self.records) > max_samples:
            random.shuffle(self.records)
            self.records = self.records[:max_samples]
        del data; gc.collect()
        if self.records and self.img_dirs:
            found = sum(1 for r in self.records[:100] if self._find_img(r["image_id"]))
            total_boxes = sum(len(r["boxes_xywh"]) for r in self.records)
            _rank0_print(f"  [VG] {len(self.records)} images, {total_boxes} boxes, hit: {found}/100")
            if found == 0:
                _rank0_print("  [VG] WARNING: no images found"); self.records = []
        self._paths = [self._find_img(r["image_id"]) for r in self.records]

    def _find_img(self, image_id):
        for d in self.img_dirs:
            for name in [f"{int(image_id):012d}.jpg", f"{image_id}.jpg"]:
                p = d / name
                if p.is_file(): return p
        return None

    def __len__(self): return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        p = self._paths[idx]
        if p:
            try:
                with Image.open(p) as f: img = f.convert("RGB")
                iw, ih = img.size
            except Exception:
                img = Image.new("RGB", (224, 224), (128, 128, 128)); iw = ih = 224
        else:
            img = Image.new("RGB", (224, 224), (128, 128, 128)); iw = ih = 224
        boxes = [(x/max(iw,1), y/max(ih,1), min((x+w)/max(iw,1),1.0), min((y+h)/max(ih,1),1.0))
                 for x, y, w, h in r["boxes_xywh"]]
        caption = ", ".join(list(set(r["names"]))[:5])
        return {"image": img, "boxes": torch.tensor(boxes, dtype=torch.float32),
                "classes": torch.zeros(len(boxes), dtype=torch.long),
                "caption": caption, "all_captions": [caption],
                "source": "vg"}

# ── HuggingFace Captioning Dataset (NoCaps, TextCaps) ────────────────────
# DDP-SAFE DESIGN:
#   In DDP (torchrun spawn mode), calling hf.load_dataset() inside a spawned
#   worker process fails with 'RLock objects should only be shared through
#   inheritance'.  The solution is a two-step approach:
#     1. Before DDP init (rank 0 only): call build_hf_dataset_cache() in
#        train.py to download and pickle each HF dataset as plain Python
#        records {img_bytes, captions}.
#     2. In each DDP worker: HFCaptioningDataset loads from the pickle cache
#        (fast, no HF locks, no network).

def _extract_hf_captions(item: dict) -> list:
    """Extract captions from a HuggingFace dataset item as a list of strings."""
    captions = []
    for key in ("annotations_captions", "reference_strs",
                "caption_str", "caption", "text"):
        if key in item and item[key]:
            captions = item[key]
            break
    if "annotations_dict" in item:
        d = item["annotations_dict"]
        if isinstance(d, dict) and "caption" in d:
            captions = d["caption"]
    if not captions and "annotations" in item:
        ann = item["annotations"]
        if isinstance(ann, list):
            captions = ann
        elif isinstance(ann, dict) and "caption" in ann:
            captions = ann["caption"]

    if not isinstance(captions, list):
        captions = list(captions) if isinstance(captions, (tuple, np.ndarray)) else [captions]

    clean = []
    for c in captions:
        if isinstance(c, list):
            clean.extend(str(x) for x in c)
        else:
            clean.append(str(c))
    return clean if clean else ["an image"]


def _import_hf_datasets():
    """Import HuggingFace `datasets` without being shadowed by local datasets.py."""
    import sys
    old_path = sys.path.copy()
    try:
        this_dir = str(Path(__file__).parent.resolve())
        sys.path = [p for p in sys.path if p not in ('', '.', this_dir)]
        local_mod = sys.modules.pop('datasets', None)
        import datasets as _hf
        if local_mod is not None:
            sys.modules['datasets'] = local_mod
        return _hf
    finally:
        sys.path = old_path


def build_hf_dataset_cache(hf_cfg_item: dict, cache_file: Path) -> bool:
    """
    Download a HuggingFace captioning dataset and cache it as a pickle of
    plain Python dicts {img_bytes: bytes|None, captions: List[str]}.

    Call this on rank 0 BEFORE dist.init_process_group(), then all DDP
    workers can load from cache without touching HF locks.

    Returns True on success, False on failure.
    """
    import gc
    path       = hf_cfg_item["path"]
    split      = hf_cfg_item["split"]
    name       = hf_cfg_item.get("name", path.split("/")[-1].lower())
    max_samples = hf_cfg_item.get("max_samples", 0)
    seed       = hf_cfg_item.get("seed", 42)

    print(f"  [HF cache] Downloading {path} [{split}] ...")
    try:
        hf = _import_hf_datasets()
        raw = hf.load_dataset(path, split=split)  # no trust_remote_code
    except Exception as e:
        print(f"  [HF cache] FAIL — {name}: {e}")
        return False

    if max_samples > 0 and len(raw) > max_samples:
        rng = random.Random(seed)
        indices = rng.sample(range(len(raw)), max_samples)
        raw = raw.select(indices)

    records = []
    for item in raw:
        # Extract image as JPEG bytes (compact, PIL-free after cache)
        img_bytes = None
        for k in ("image", "jpg", "img"):
            if k in item:
                img_obj = item[k]
                if isinstance(img_obj, Image.Image):
                    buf = BytesIO()
                    img_obj.convert("RGB").save(buf, format="JPEG", quality=85)
                    img_bytes = buf.getvalue()
                elif isinstance(img_obj, bytes):
                    img_bytes = img_obj
                break
        records.append({"img_bytes": img_bytes,
                        "captions": _extract_hf_captions(item)})

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "wb") as f:
        pickle.dump(records, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"  [HF cache] {name}: {len(records)} records → {cache_file} "
          f"({cache_file.stat().st_size / 1e6:.0f} MB)")
    del raw, records; gc.collect()
    return True


class HFCaptioningDataset(Dataset):
    """
    Wrapper for pre-cached HuggingFace captioning datasets (NoCaps, TextCaps).

    MUST be loaded from a cache file created by build_hf_dataset_cache().
    This design is DDP-safe: each worker reads from a plain pickle file with
    no multiprocessing locks, avoiding the RLock spawn error.

    Args:
        cache_file: Path to the .pkl file created by build_hf_dataset_cache().
        name: Short source name (used in collate_fn caption mask logic).
    """

    def __init__(self, cache_file, name="hf_captioning"):
        self.name = name
        self.records = []

        cache_path = Path(cache_file)
        if not cache_path.exists():
            _rank0_print(f"  [{name}] SKIP — cache file not found: {cache_file}")
            _rank0_print(f"           Run build_hf_dataset_cache() before DDP init.")
            return

        with open(cache_path, "rb") as f:
            self.records = pickle.load(f)

        _rank0_print(f"  [{name}] Loaded {len(self.records)} records from cache ({cache_path.name})")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]

        # Decode JPEG bytes → PIL Image
        img_bytes = r.get("img_bytes")
        if img_bytes:
            try:
                img = Image.open(BytesIO(img_bytes)).convert("RGB")
            except Exception:
                img = Image.new("RGB", (224, 224))
        else:
            img = Image.new("RGB", (224, 224))

        captions = r.get("captions") or ["an image"]

        return {
            "image": img,
            "boxes": torch.zeros(0, 4, dtype=torch.float32),
            "classes": torch.full((0,), -1, dtype=torch.long),
            "caption": captions[0],
            "all_captions": captions,
            "source": self.name,
        }


# ── Additional JSONL Dataset (grounding, epoch-sharded) ──────────────────

import re as _re

_LOC_PATTERN = _re.compile(r"(<loc_\d+>)")

def _parse_florence_suffix(suffix: str):
    """
    Parse Florence-2 OD suffix format:
        "Category<loc_x1><loc_y1><loc_x2><loc_y2>Category2<loc_...>..."
    Returns list of (category_name, (x1, y1, x2, y2)) with coords in [0,1].
    The <loc_XXX> values are quantized 0-999.
    """
    tokens = _LOC_PATTERN.split(suffix)
    results = []
    current_name = ""
    loc_buf = []
    
    for token in tokens:
        token = token.strip()
        if not token:
            continue
        if token.startswith("<loc_") and token.endswith(">"):
            try:
                val = int(token[5:-1])
                loc_buf.append(val)
                if len(loc_buf) == 4:
                    x1, y1, x2, y2 = [v / 1000.0 for v in loc_buf]
                    name = current_name if current_name else "object"
                    results.append((name, (x1, y1, x2, y2)))
                    loc_buf = []
            except ValueError:
                pass
        else:
            current_name = token
            loc_buf = []
            
    return results


class AdditionalJsonlDataset(Dataset):
    """
    Additional grounding dataset from local JSONL + image folder.

    JSONL format (one JSON per line):
        {"image": "filename.jpg", "prefix": "<OD>",
         "suffix": "Category<loc_x1><loc_y1><loc_x2><loc_y2>..."}

    Supports epoch-based sharding: the full dataset is split into
    `shard_count` non-overlapping shards.  Call `set_epoch(epoch)` to
    activate shard `epoch % shard_count`, so every epoch sees a different
    slice and all data is covered over `shard_count` epochs.
    """

    def __init__(self, root_dir, name="additional", shard_count=4, seed=42):
        self.root = Path(root_dir)
        self.img_dir = self.root / "train"
        self.ann_file = self.root / "annotations.jsonl"
        self.name = name
        self.shard_count = max(1, shard_count)
        self.seed = seed

        # Load and parse all annotations once
        self._all_records = []
        if not self.ann_file.is_file():
            _rank0_print(f"  [{name}] SKIP — {self.ann_file} not found")
            self.records = []
            return
        if not self.img_dir.is_dir():
            _rank0_print(f"  [{name}] SKIP — {self.img_dir} not found")
            self.records = []
            return

        with open(self.ann_file, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = _json.loads(line)
                except Exception:
                    continue
                fname = entry.get("image", "")
                suffix = entry.get("suffix", "")
                if not fname or not suffix:
                    continue
                parsed = _parse_florence_suffix(suffix)
                if not parsed:
                    continue
                boxes = []
                categories = []
                for cat_name, (x1, y1, x2, y2) in parsed:
                    # Validate box
                    if x2 <= x1 or y2 <= y1:
                        continue
                    boxes.append((
                        max(0.0, min(1.0, x1)),
                        max(0.0, min(1.0, y1)),
                        max(0.0, min(1.0, x2)),
                        max(0.0, min(1.0, y2)),
                    ))
                    categories.append(cat_name)
                if boxes:
                    self._all_records.append({
                        "file_name": fname,
                        "boxes": boxes,
                        "categories": categories,
                    })

        # Deterministic shuffle for consistent sharding across runs
        rng = random.Random(seed)
        rng.shuffle(self._all_records)

        total_boxes = sum(len(r["boxes"]) for r in self._all_records)
        _rank0_print(f"  [{name}] Total: {len(self._all_records)} images, {total_boxes} boxes "
                     f"(sharding into {self.shard_count} shards of "
                     f"~{len(self._all_records) // self.shard_count} each)")

        # Default to shard 0
        self._current_shard = 0
        self._apply_shard()

    def _apply_shard(self):
        """Activate the current shard slice."""
        n = len(self._all_records)
        if n == 0:
            self.records = []
            return
        shard_size = n // self.shard_count
        remainder = n % self.shard_count
        start = self._current_shard * shard_size + min(self._current_shard, remainder)
        end = start + shard_size + (1 if self._current_shard < remainder else 0)
        self.records = self._all_records[start:end]
        _rank0_print(f"  [{self.name}] Shard {self._current_shard}/{self.shard_count}: "
                     f"{len(self.records)} images (indices {start}-{end-1})")

    def set_epoch(self, epoch):
        """Switch to the shard for the given epoch."""
        new_shard = epoch % self.shard_count
        if new_shard != self._current_shard:
            self._current_shard = new_shard
            self._apply_shard()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        # Load image
        img_path = self.img_dir / r["file_name"]
        try:
            with Image.open(img_path) as f:
                img = f.convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), (128, 128, 128))

        boxes = torch.tensor(r["boxes"], dtype=torch.float32)
        classes = torch.zeros(len(r["boxes"]), dtype=torch.long)
        caption = ", ".join(list(set(r["categories"]))[:5])
        return {
            "image": img,
            "boxes": boxes,
            "classes": classes,
            "caption": caption,
            "all_captions": [caption],
            "source": self.name,
        }


# ── Collate ───────────────────────────────────────────────────────────────

# Default caption sources whose loss is NOT masked (high-quality captions).
# VG and additional JSONL remain masked (noisy class-name pseudo-captions).
_DEFAULT_CAPTION_LOSS_SOURCES = {"coco", "flickr", "nocaps", "textcaps"}


def collate_fn(batch, processor, max_gt=50,
               caption_loss_sources=None):
    """
    Collate a list of dataset items into a model-ready batch.

    caption_loss_sources: set of source names whose caption targets are kept
        (i.e. NOT masked to -100).  All other sources are masked so noisy
        pseudo-captions (VG / additional JSONL) do not corrupt BART.
        Defaults to {"coco", "flickr", "nocaps", "textcaps"}.
    """
    if caption_loss_sources is None:
        caption_loss_sources = _DEFAULT_CAPTION_LOSS_SOURCES

    images = [b["image"] for b in batch]
    captions = [b.get("all_captions", ["an image"])[0] for b in batch]
    all_captions = [b.get("all_captions", [b["caption"]]) for b in batch]
    sources = [b.get("source", "unknown") for b in batch]
    bsz = len(batch)

    # ── Processor: task token + image → input_ids & pixel_values ──
    proc = processor(text=["<CAPTION>"] * bsz, images=images, return_tensors="pt", padding=True)

    # ── Labels: tokenize captions as decoder targets ──────────────────────
    # Florence-2 (BART-based seq2seq): labels must be tokenized with the
    # processor's tokenizer using the same vocab.  Padding positions are
    # masked to -100 so they are ignored by cross-entropy.
    # We use the processor tokenizer directly (NOT processor()) to get
    # plain token ids without the task-prefix injection.
    cap_tok = processor.tokenizer(
        captions,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128,
    )
    labels = cap_tok["input_ids"].clone()
    # Mask padding tokens
    labels[cap_tok["attention_mask"] == 0] = -100
    # Also mask explicit pad_token_id occurrences (safety)
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is not None:
        labels[labels == pad_id] = -100

    # GT boxes / classes
    gt_boxes = torch.zeros(bsz, max_gt, 4)
    gt_cls = torch.full((bsz, max_gt), -1, dtype=torch.long)
    for i, b in enumerate(batch):
        n = min(b["boxes"].shape[0], max_gt)
        if n > 0:
            gt_boxes[i, :n] = b["boxes"][:n]
            gt_cls[i, :n] = b["classes"][:n]

    # Mask caption loss for non-quality sources (VG / additional JSONL).
    # NoCaps and TextCaps → NOT masked (high-quality human captions).
    for i, src in enumerate(sources):
        if src not in caption_loss_sources:
            labels[i, :] = -100

    return {**proc, "labels": labels, "gt_boxes": gt_boxes, "gt_cls": gt_cls,
            "all_captions": all_captions, "sources": sources}


# ── Builders ──────────────────────────────────────────────────────────────

def build_train_dataset(cfg):
    """Build combined training dataset.

    Sources (each optional, skipped gracefully if paths not found):
      - COCO 2017 train (grounding + captioning)
      - Flickr30k (captioning only)
      - Visual Genome (grounding)
      - Additional JSONL datasets (epoch-sharded grounding)
      - NoCaps + TextCaps via HuggingFace (captioning only)
    """
    all_ds = []
    ms = cfg.get("MAX_TRAIN_SAMPLES", 0)
    shard_count = cfg.get("ADDITIONAL_SHARD_COUNT", 4)
    seed = cfg.get("SEED", 42)

    # COCO 2017
    inst = cfg["COCO_TRAIN_INST"]; cap = cfg["COCO_TRAIN_CAP"]; idir = cfg["COCO_TRAIN_IMG"]
    if Path(inst).is_file():
        all_ds.append(CocoGroundingDataset(inst, cap, idir, max_samples=ms, split="train"))

    # Flickr30k
    if not cfg.get("SKIP_FLICKR_PHASE1", False) and Path(cfg.get("FLICKR_ANN", "")).is_file():
        ds = Flickr30kDataset(cfg["FLICKR_IMG"], cfg["FLICKR_ANN"], max_samples=ms)
        if len(ds) > 0:
            all_ds.append(ds)

    # Visual Genome
    vg = cfg.get("VG_OBJECTS", "")
    if Path(vg).is_file():
        ds = VisualGenomeDataset(vg, cfg.get("VG_IMG_DIRS", []), max_samples=ms)
        if len(ds) > 0:
            all_ds.append(ds)

    # Additional JSONL datasets (epoch-sharded grounding)
    additional_ds_list = []
    for ad_cfg in cfg.get("ADDITIONAL_DATASETS", []):
        root = ad_cfg.get("root", "")
        name = ad_cfg.get("name", "additional")
        if not Path(root).is_dir():
            _rank0_print(f"  [{name}] SKIP — root dir not found: {root}")
            continue
        ds = AdditionalJsonlDataset(
            root_dir=root,
            name=name,
            shard_count=shard_count,
            seed=seed,
        )
        if len(ds) > 0:
            all_ds.append(ds)
            additional_ds_list.append(ds)

    # HuggingFace captioning datasets (NoCaps, TextCaps)
    # Loaded from pre-cached pickle files (DDP-safe).
    # Caches must be created by calling build_hf_dataset_cache() BEFORE DDP init.
    hf_cache_dir = Path(cfg.get("HF_CACHE_DIR", ""))
    for hf_cfg_item in cfg.get("HF_CAPTIONING_DATASETS", []):
        hf_name     = hf_cfg_item.get("name", "hf_dataset")
        cache_file  = hf_cache_dir / f"{hf_name}.pkl" if hf_cache_dir.name else None
        if cache_file is None or not cache_file.exists():
            _rank0_print(f"  [{hf_name}] SKIP — cache not found at {cache_file}. "
                         f"Call build_hf_dataset_cache() before DDP init.")
            continue
        try:
            ds = HFCaptioningDataset(cache_file=cache_file, name=hf_name)
            if len(ds) > 0:
                all_ds.append(ds)
        except Exception as e:
            _rank0_print(f"  [{hf_name}] SKIP — {e}")

    gc.collect()
    if not all_ds:
        raise RuntimeError("No datasets found! Check DATA_ROOT and HF_CAPTIONING_DATASETS config.")

    combined = ConcatDataset(all_ds) if len(all_ds) > 1 else all_ds[0]
    source_info = ", ".join(f"{type(d).__name__}({len(d)})" for d in all_ds)
    print(f"[train] Total: {len(combined)} samples from {len(all_ds)} source(s): {source_info}")
    return combined, additional_ds_list  # return additional list for per-epoch shard rotation


def build_eval_dataset(cfg):
    result = {}
    ms = cfg.get("MAX_EVAL_SAMPLES", 5000)
    if Path(cfg["COCO_VAL_INST"]).is_file():
        result["coco2017/val"] = CocoGroundingDataset(
            cfg["COCO_VAL_INST"], cfg["COCO_VAL_CAP"], cfg["COCO_VAL_IMG"],
            max_samples=ms, split="val")
    return result
