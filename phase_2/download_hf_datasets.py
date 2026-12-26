"""
Florence-2 Phase 2 — HuggingFace Dataset Pre-Downloader
========================================================
Run this script ONCE before starting DDP training to download and
cache NoCaps / TextCaps as plain pickle files (DDP-safe).

Usage:
    python download_hf_datasets.py
    python download_hf_datasets.py --output_dir /path/to/checkpoints/phase2
    python download_hf_datasets.py --force   # re-download even if cache exists
    python download_hf_datasets.py --proxy http://user:pass@host:port

After this script finishes, start training normally:
    torchrun --nproc_per_node=2 train.py
"""
import argparse
import gc
import os
import pickle
import random
import sys
import time
from io import BytesIO
from pathlib import Path

# ── Optional: suppress HF progress bars if they clutter output ───────────
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_DATASETS_VERBOSITY", "warning")


def _import_hf():
    """Import HuggingFace datasets without being shadowed by local datasets.py."""
    this_dir = str(Path(__file__).parent.resolve())
    old_path = sys.path.copy()
    try:
        sys.path = [p for p in sys.path if p not in ("", ".", this_dir)]
        local = sys.modules.pop("datasets", None)
        import datasets as _hf
        if local is not None:
            sys.modules["datasets"] = local
        return _hf
    finally:
        sys.path = old_path


def _extract_captions(item: dict) -> list:
    """Extract captions from a HuggingFace dataset row into a list of strings."""
    captions = []
    for key in ("annotations_captions", "reference_strs", "caption_str", "caption", "text"):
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
        captions = list(captions) if isinstance(captions, (tuple,)) else [captions]

    clean = []
    for c in captions:
        if isinstance(c, list):
            clean.extend(str(x) for x in c)
        else:
            clean.append(str(c))
    return clean if clean else ["an image"]


def download_and_cache(
    hf_path: str,
    split: str,
    name: str,
    cache_file: Path,
    max_samples: int = 0,
    seed: int = 42,
    retry: int = 3,
):
    """
    Download dataset from HuggingFace and save as a pickle of plain dicts:
        [{"img_bytes": bytes | None, "captions": [str, ...]}, ...]

    Returns True on success, False on failure.
    """
    from PIL import Image

    print(f"\n{'─'*60}")
    print(f"  Dataset : {hf_path} [{split}]")
    print(f"  Name    : {name}")
    print(f"  Samples : {'all' if max_samples == 0 else max_samples}")
    print(f"  Cache   : {cache_file}")
    print(f"{'─'*60}")

    hf = _import_hf()

    raw = None
    for attempt in range(1, retry + 1):
        try:
            print(f"  Downloading (attempt {attempt}/{retry}) ...")
            t0 = time.time()
            raw = hf.load_dataset(hf_path, split=split)
            print(f"  Download OK — {len(raw)} rows ({time.time()-t0:.1f}s)")
            break
        except Exception as e:
            print(f"  Attempt {attempt} failed: {e}")
            if attempt < retry:
                wait = 5 * attempt
                print(f"  Retrying in {wait}s ...")
                time.sleep(wait)
            else:
                print(f"  All {retry} attempts failed. Skipping {name}.")
                return False

    if max_samples > 0 and len(raw) > max_samples:
        rng = random.Random(seed)
        indices = rng.sample(range(len(raw)), max_samples)
        raw = raw.select(indices)
        print(f"  Subsampled to {len(raw)} rows (seed={seed})")

    print(f"  Converting {len(raw)} rows to pickle ...")
    records = []
    n = len(raw)
    log_every = max(1, n // 20)  # log progress every 5%

    for i, item in enumerate(raw):
        if i % log_every == 0:
            pct = 100 * i / n
            print(f"    {i:>6}/{n}  ({pct:.0f}%)", end="\r", flush=True)

        # ── Image → JPEG bytes ──────────────────────────────────────────
        img_bytes = None
        for k in ("image", "jpg", "img"):
            if k in item:
                obj = item[k]
                if hasattr(obj, "save"):          # PIL Image
                    try:
                        buf = BytesIO()
                        obj.convert("RGB").save(buf, format="JPEG", quality=85)
                        img_bytes = buf.getvalue()
                    except Exception:
                        pass
                elif isinstance(obj, bytes):
                    img_bytes = obj
                break

        records.append({
            "img_bytes": img_bytes,
            "captions":  _extract_captions(item),
        })

    print(f"    {n}/{n}  (100%)")
    del raw; gc.collect()

    # ── Save pickle ─────────────────────────────────────────────────────
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_suffix(".pkl.tmp")
    print(f"  Saving to {cache_file} ...")
    with open(tmp, "wb") as f:
        pickle.dump(records, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.rename(cache_file)   # atomic rename
    size_mb = cache_file.stat().st_size / 1e6
    print(f"  ✅ Saved {len(records)} records → {cache_file} ({size_mb:.0f} MB)")
    del records; gc.collect()
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Pre-download NoCaps/TextCaps HF datasets for Phase 2 training."
    )
    parser.add_argument(
        "--output_dir", "-o",
        default="./checkpoints/phase2",
        help="OUTPUT_DIR used in config.py (default: ./checkpoints/phase2)",
    )
    parser.add_argument(
        "--cache_subdir",
        default="hf_dataset_cache",
        help="Sub-directory under output_dir for cache files (default: hf_dataset_cache)",
    )
    parser.add_argument(
        "--force", "-f",
        action="store_true",
        help="Re-download even if cache file already exists",
    )
    parser.add_argument(
        "--proxy",
        default=None,
        help="HTTP/HTTPS proxy (e.g. http://user:pass@host:port)",
    )
    parser.add_argument(
        "--retry",
        type=int, default=3,
        help="Number of download retries per dataset (default: 3)",
    )
    parser.add_argument(
        "--hf_endpoint",
        default=None,
        help="Alternative HuggingFace endpoint (e.g. https://hf-mirror.com for China)",
    )
    args = parser.parse_args()

    # ── Proxy / Mirror setup ─────────────────────────────────────────────
    if args.proxy:
        os.environ["HTTP_PROXY"]  = args.proxy
        os.environ["HTTPS_PROXY"] = args.proxy
        print(f"  Using proxy: {args.proxy}")

    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint
        print(f"  HF endpoint: {args.hf_endpoint}")

    # ── Dataset list (must match config.py HF_CAPTIONING_DATASETS) ───────
    DATASETS = [
        {
            "path":        "lmms-lab/nocaps",
            "split":       "validation",
            "name":        "nocaps",
            "max_samples": 5000,
        },
        {
            "path":        "lmms-lab/TextCaps",
            "split":       "train",
            "name":        "textcaps",
            "max_samples": 10000,
        },
    ]

    cache_dir = Path(args.output_dir) / args.cache_subdir
    print(f"\n{'='*60}")
    print(f"  HF Dataset Cache Builder")
    print(f"  Cache dir: {cache_dir.resolve()}")
    print(f"{'='*60}")

    results = {}
    for ds in DATASETS:
        name       = ds["name"]
        cache_file = cache_dir / f"{name}.pkl"

        if cache_file.exists() and not args.force:
            size_mb = cache_file.stat().st_size / 1e6
            print(f"\n  [{name}] Already cached ({size_mb:.0f} MB) → {cache_file}")
            print(f"           Use --force to re-download.")
            results[name] = True
            continue

        ok = download_and_cache(
            hf_path     = ds["path"],
            split       = ds["split"],
            name        = name,
            cache_file  = cache_file,
            max_samples = ds["max_samples"],
            retry       = args.retry,
        )
        results[name] = ok

    # ── Summary ──────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  Summary")
    print(f"{'='*60}")
    all_ok = True
    for name, ok in results.items():
        status = "✅ OK" if ok else "❌ FAILED"
        print(f"  {status}  {name}")
        if not ok:
            all_ok = False

    if all_ok:
        print(f"\n  All datasets cached to: {cache_dir.resolve()}")
        print(f"\n  You can now start training:")
        print(f"    torchrun --nproc_per_node=2 train.py")
    else:
        print(f"\n  ⚠️  Some datasets failed. Check errors above.")
        print(f"  Tips:")
        print(f"    - Try --retry 5 for flaky connections")
        print(f"    - Use --proxy http://user:pass@host:port if behind firewall")
        print(f"    - Use --hf_endpoint https://hf-mirror.com for China mirror")
        sys.exit(1)


if __name__ == "__main__":
    main()
