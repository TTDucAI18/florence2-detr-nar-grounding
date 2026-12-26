"""
Florence-2 DETR NAR — Linear Projection Only — Configuration
==============================================================
Centralised config for Linux + 2 × NVIDIA A5000 (24 GB VRAM).
Supports multi-GPU DataParallel when ≥ 2 GPUs are detected.

Architecture:  Florence DaViT (frozen) → Linear Projection → DETR NAR
               NO extra DaViT layer is added.

Usage:
    from config import CFG
"""
import os
import torch

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# --------------------------------------------------------------------------
# Auto-detect hardware
# --------------------------------------------------------------------------
NUM_GPUS = torch.cuda.device_count()
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

_GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
_VRAM_GB = (
    torch.cuda.get_device_properties(0).total_memory // (1024**3)
    if torch.cuda.is_available()
    else 0
)

# --------------------------------------------------------------------------
# Dataset roots — ADJUST THESE for your Linux environment
# --------------------------------------------------------------------------
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
COCO_ROOT = os.path.join(DATA_ROOT, "coco2017")
FLICKR_ROOT = os.path.join(DATA_ROOT, "flickr/flickr30k_images")
VG_ROOT = os.path.join(DATA_ROOT, "visualgnome")

# --------------------------------------------------------------------------
# Main config dict
# --------------------------------------------------------------------------
CFG = {
    "MODEL_ID": "microsoft/Florence-2-base",

    # ── Device / Hardware ─────────────────────────────────────────────────
    "DEVICE": DEVICE,
    "NUM_GPUS": NUM_GPUS,

    # ── Dataset paths ─────────────────────────────────────────────────────
    "COCO_TRAIN_IMG":  os.path.join(COCO_ROOT, "train2017"),
    "COCO_VAL_IMG":    os.path.join(COCO_ROOT, "val2017"),
    "COCO_TRAIN_INST": os.path.join(COCO_ROOT, "annotations", "instances_train2017.json"),
    "COCO_VAL_INST":   os.path.join(COCO_ROOT, "annotations", "instances_val2017.json"),
    "COCO_TRAIN_CAP":  os.path.join(COCO_ROOT, "annotations", "captions_train2017.json"),
    "COCO_VAL_CAP":    os.path.join(COCO_ROOT, "annotations", "captions_val2017.json"),

    "FLICKR_IMG": os.path.join(FLICKR_ROOT, "flickr30k_images"),
    "FLICKR_ANN": os.path.join(FLICKR_ROOT, "results.csv"),

    "VG_OBJECTS":  os.path.join(VG_ROOT, "objects_v1_2.json", "objects.json"),
    "VG_IMG_DIRS": [
        os.path.join(VG_ROOT, "images", "VG_100K"),
        os.path.join(VG_ROOT, "images"),
        os.path.join(VG_ROOT, "images2", "VG_100K_2"),
    ],

    # ── Data sampling ─────────────────────────────────────────────────────
    "MAX_TRAIN_SAMPLES": 12000,   # 12 K per source → ~36 K total / epoch
    "MAX_EVAL_SAMPLES":  5000,

    # ── Training ──────────────────────────────────────────────────────────
    "OUTPUT_DIR":       "./checkpoints/linearproj_phase1",
    "CHECKPOINT_NAME":  "linearproj_florence_detr",
    "RESUME_FROM":      None,     # path to .pt or None
    "RESUME_EPOCH":     None,
    "SEED":             42,
    "NUM_EPOCHS":       50,
    "EARLY_STOP_PATIENCE": 10,

    # ── Batch / accumulation ──────────────────────────────────────────────
    # Single A5000:  BS=16, accum=2 → eff=32
    # Dual A5000:    BS=32, accum=1 → eff=32
    "BATCH_SIZE":       16 if NUM_GPUS <= 1 else 32,
    "GRAD_ACCUM":       2  if NUM_GPUS <= 1 else 1,

    # ── Learning rates ────────────────────────────────────────────────────
    "LR_LINEAR":        5e-4,     # linear projection (newly initialised)
    "LR_DETR":          1e-4,     # DETR decoder (newly initialised)
    "WEIGHT_DECAY":     0.01,
    "WARMUP_STEPS":     300,
    "MAX_GRAD_NORM":    1.0,
    "MAX_GRAD_NORM_DETR": 1.0,

    # ── Loss weights ──────────────────────────────────────────────────────
    "LAMBDA_CAPTION":   1.0,
    "LAMBDA_GROUND":    1.0,
    "LAMBDA_DN":        1.0,

    # ── Architecture ──────────────────────────────────────────────────────
    "DETR_DIM":         256,
    "NUM_QUERIES":      100,
    "NUM_DETR_LAYERS":  4,
    "DETR_DROPOUT":     0.1,
    "NUM_CLASSES":      2,        # fg / bg (class-agnostic)
    "LABEL_SMOOTHING":  0.1,

    # ── DN-DETR denoising ─────────────────────────────────────────────────
    "DN_NUMBER":        5,
    "DN_NOISE_SCALE":   0.4,
    "DN_LABEL_NOISE":   0.2,

    # ── Mixed precision ───────────────────────────────────────────────────
    "BF16": True,                 # A5000 (Ampere) supports BF16 natively
    "USE_GRAD_CHECKPOINTING": True,

    # ── Multi-GPU ─────────────────────────────────────────────────────────
    "USE_MULTI_GPU": True,

    # ── Eval / Logging ────────────────────────────────────────────────────
    "EVAL_BATCH_SIZE":  24,
    "NUM_VIS_SAMPLES":  6,
    "LOG_EVERY":        50,       # print every N training steps
    "SAVE_EVERY_EPOCH": True,
    "KEEP_TOP_K":       3,        # keep 3 most-recent checkpoints
    "EVAL_EVERY_EPOCH": 1,        # run mAP eval every N epochs
    "EVAL_MAX_SAMPLES": 500,      # samples used for mAP during training

    # ── Logging files ─────────────────────────────────────────────────────
    "LOG_DIR":          "./logs/linearproj_phase1",
    "TRAINING_LOG_CSV": "training_log.csv",       # per-step log
    "EPOCH_LOG_CSV":    "epoch_log.csv",           # per-epoch summary
    "TRAINING_LOG_JSON":"training_log.jsonl",      # machine-readable

    # ── DataLoader ────────────────────────────────────────────────────────
    "NUM_WORKERS": 4,

    # ── Task tokens (Florence-2) ──────────────────────────────────────────
    "TASK_GROUNDING":   "<CAPTION_TO_PHRASE_GROUNDING>",
    "TASK_CAPTIONING":  "<CAPTION>",
    "SKIP_FLICKR_PHASE1": True,
}


def print_config():
    """Pretty-print configuration for logging."""
    print("=" * 60)
    print("  CONFIGURATION — Linear Projection Only")
    print("=" * 60)
    print(f"  GPU:           {_GPU_NAME}")
    print(f"  VRAM:          {_VRAM_GB} GB")
    print(f"  Num GPUs:      {NUM_GPUS}")
    print(f"  Device:        {DEVICE}")
    print(f"  Batch size:    {CFG['BATCH_SIZE']} (grad_accum={CFG['GRAD_ACCUM']})")
    print(f"  Eff. batch:    {CFG['BATCH_SIZE'] * CFG['GRAD_ACCUM']}")
    print(f"  LR Linear:    {CFG['LR_LINEAR']}")
    print(f"  LR DETR:       {CFG['LR_DETR']}")
    print(f"  Epochs:        {CFG['NUM_EPOCHS']}")
    print(f"  Workers:       {CFG['NUM_WORKERS']}")
    print(f"  BF16:          {CFG['BF16']}")
    print(f"  Output:        {CFG['OUTPUT_DIR']}")
    print(f"  Log dir:       {CFG['LOG_DIR']}")
    print("=" * 60)


if __name__ == "__main__":
    print_config()
