"""
Florence-2 DETR NAR — Phase 2 Environment Check
=================================================
Validates: Python, GPU, VRAM, libraries, dataset paths.
Run this BEFORE training:  python test_env.py
"""
import os
import sys
from pathlib import Path


def check_python():
    v = sys.version_info
    ok = v.major == 3 and v.minor >= 9
    print(f"  Python:     {sys.version.split()[0]}  {'OK' if ok else 'WARN (need 3.9+)'}")
    return ok


def check_torch():
    try:
        import torch
        print(f"  PyTorch:    {torch.__version__}")
        cuda = torch.cuda.is_available()
        print(f"  CUDA:       {'Available' if cuda else 'NOT AVAILABLE'}")
        if cuda:
            n = torch.cuda.device_count()
            for i in range(n):
                name = torch.cuda.get_device_name(i)
                vram = torch.cuda.get_device_properties(i).total_memory / 1024**3
                print(f"  GPU {i}:      {name} ({vram:.1f} GB)")
                # Check for BF16 support
                cap = torch.cuda.get_device_capability(i)
                bf16 = cap[0] >= 8  # Ampere+
                print(f"    Compute:  {cap[0]}.{cap[1]}  BF16={'Yes' if bf16 else 'No (FP16 only)'}")
        return cuda
    except ImportError:
        print("  PyTorch:    NOT INSTALLED"); return False


def check_libraries():
    libs = {
        "transformers": "transformers",
        "torchvision": "torchvision",
        "scipy": "scipy",
        "Pillow": "PIL",
        "tqdm": "tqdm",
        "psutil": "psutil",
        "pycocotools": "pycocotools",
        "pandas": "pandas",
        "numpy": "numpy",
    }
    all_ok = True
    for name, mod in libs.items():
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "?")
            print(f"  {name:16s} {ver}")
        except ImportError:
            print(f"  {name:16s} MISSING!")
            all_ok = False
    # Optional
    try:
        from pycocoevalcap.cider.cider import Cider
        print(f"  {'pycocoevalcap':16s} OK (CIDEr)")
    except ImportError:
        print(f"  {'pycocoevalcap':16s} MISSING (CIDEr eval will be skipped)")
    return all_ok


def check_datasets():
    from config import CFG
    checks = [
        ("COCO train inst",  CFG["COCO_TRAIN_INST"], "file"),
        ("COCO val inst",    CFG["COCO_VAL_INST"],   "file"),
        ("COCO train cap",   CFG["COCO_TRAIN_CAP"],  "file"),
        ("COCO val cap",     CFG["COCO_VAL_CAP"],    "file"),
        ("COCO train img",   CFG["COCO_TRAIN_IMG"],  "dir"),
        ("COCO val img",     CFG["COCO_VAL_IMG"],    "dir"),
    ]
    all_ok = True
    for label, path, kind in checks:
        exists = Path(path).is_file() if kind == "file" else Path(path).is_dir()
        status = "OK" if exists else "MISSING"
        if not exists: all_ok = False
        print(f"  [{status:7s}] {label:20s} {path}")

    # Optional datasets
    optional_checks = [
        ("Flickr30k ann", CFG.get("FLICKR_ANN", "")),
        ("VG objects",    CFG.get("VG_OBJECTS", "")),
    ]
    for ad in CFG.get("ADDITIONAL_DATASETS", []):
        optional_checks.append((f"Addl {ad['name']} dir", ad.get("root", "")))
        
    for label, path in optional_checks:
        exists = Path(path).exists() if path else False
        print(f"  [{'OK' if exists else 'SKIP':7s}] {label:20s} {path}")

    # Phase 1 checkpoint
    p1 = CFG.get("PHASE1_CKPT", "")
    p1_ok = Path(p1).is_file() if p1 else False
    print(f"  [{'OK' if p1_ok else 'MISSING':7s}] {'Phase 1 checkpoint':20s} {p1}")
    if not p1_ok:
        print(f"    *** Phase 1 checkpoint is REQUIRED for Phase 2! ***")
        all_ok = False

    return all_ok


def check_vram_estimate():
    """Estimate VRAM usage for Phase 2."""
    try:
        import torch
        if not torch.cuda.is_available():
            return
        from config import CFG
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        
        print(f"\n  VRAM estimates per stage (available: {vram:.1f} GB):")
        bs_map = CFG.get("BATCH_SIZE_PER_GPU", {1: 8})
        for stg, bs in sorted(bs_map.items()):
            # Phase 2 with DDP & gradient checkpointing:
            # Stage 1: ~3.0 GB base + ~0.1 GB per sample
            # Stage 2+: ~5.0 GB base + ~0.8 GB per sample
            est = (3.0 + bs * 0.1) if stg == 1 else (5.0 + bs * 0.8)
            status = "WARNING: May OOM!" if est > vram * 0.9 else f"OK"
            print(f"    Stage {stg} (bs={bs}/gpu): ~{est:.1f} GB -> {status}")
    except Exception as e:
        print(f"    VRAM check error: {e}")


def main():
    print("=" * 60)
    print("  PHASE 2 ENVIRONMENT CHECK")
    print("=" * 60)

    print("\n--- Python ---")
    py_ok = check_python()

    print("\n--- GPU / CUDA ---")
    gpu_ok = check_torch()

    print("\n--- Libraries ---")
    lib_ok = check_libraries()

    print("\n--- Datasets ---")
    ds_ok = check_datasets()

    check_vram_estimate()

    print("\n" + "=" * 60)
    all_ok = py_ok and gpu_ok and lib_ok and ds_ok
    if all_ok:
        print("  RESULT: ALL CHECKS PASSED - Ready to train!")
    else:
        print("  RESULT: SOME CHECKS FAILED - Fix issues above!")
    print("=" * 60)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
