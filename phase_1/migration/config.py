"""
Florence-2 DETR NAR Grounding Head - Phase 1 Configuration
============================================================
Centralized config for Linux + NVIDIA A5000 (24GB VRAM) environment.
Supports multi-GPU DataParallel when 2+ GPUs are detected.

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

# Detect GPU type for VRAM-aware tuning
_GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
_VRAM_GB = (
    torch.cuda.get_device_properties(0).total_memory // (1024**3)
    if torch.cuda.is_available()
    else 0
)

# --------------------------------------------------------------------------
# Dataset roots -- ADJUST THESE for your Linux environment
# --------------------------------------------------------------------------
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
COCO_ROOT = os.path.join(DATA_ROOT, "coco2017")
FLICKR_ROOT = os.path.join(DATA_ROOT, "flickr")
VG_ROOT = os.path.join(DATA_ROOT, "visualgnome")

# --------------------------------------------------------------------------
# Main config dict
# --------------------------------------------------------------------------
CFG = {
    "MODEL_ID": "microsoft/Florence-2-base",

    # ---- Device / Hardware ----
    "DEVICE": DEVICE,
    "NUM_GPUS": NUM_GPUS,

    # ---- Dataset paths ----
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
        os.path.join(VG_ROOT, "images"),  # Thêm fallback phòng khi ảnh nằm trực tiếp trong folder images
        os.path.join(VG_ROOT, "images2", "VG_100K_2"),
    ],

    # ---- Data sampling ----
    "MAX_TRAIN_SAMPLES": 12000,   # 12K per source -> ~36K total/epoch
    "MAX_EVAL_SAMPLES":  5000,

    # ---- Training ----
    "OUTPUT_DIR":       "./checkpoints/phase1",
    "CHECKPOINT_NAME":  "phase1_florence_detr",
    "RESUME_FROM":      None,     # path to .pt checkpoint or None
    "RESUME_EPOCH":     None,
    "SEED":             42,
    "NUM_EPOCHS":       50,       # extended from 25 (resume from epoch 25)
    "EARLY_STOP_PATIENCE": 10,     # more patience for fixed model to recover

    # -- Batch / accumulation --
    # A5000 24GB: larger batch than T4 14GB
    # Single A5000: BS=16  (vs T4: BS=8)
    # Dual A5000:   BS=32 total (16 per GPU via DataParallel)
    "BATCH_SIZE":       16 if NUM_GPUS <= 1 else 32,
    "GRAD_ACCUM":       2  if NUM_GPUS <= 1 else 1,
    # Effective batch = BATCH_SIZE * GRAD_ACCUM = 32 always

    # -- Learning rates --
    # Reduced from original (5e-4/2e-4) since model already trained 25 epochs
    # and we're resuming with --skip_optim for fresh LR
    "LR_LINEAR":        5e-5,
    "LR_DETR":          1e-4,     # reduced from 5e-4
    "LR_BART_ADAPTER":  2e-4,
    "WEIGHT_DECAY":     0.01,
    "WARMUP_STEPS":     100,      # small warmup only (was 300)
    "MAX_GRAD_NORM":    1.0,
    "MAX_GRAD_NORM_DETR": 1.0,

    # -- Loss weights --
    "LAMBDA_CAPTION":   1.0,
    "LAMBDA_GROUND":    1.0,
    "LAMBDA_DN":        1.0,      # denoising loss weight

    # ---- Architecture ----
    "DETR_DIM":         256,
    "NUM_QUERIES":      100,
    "NUM_DETR_LAYERS":  4,
    "DETR_DROPOUT":     0.1,
    "NUM_CLASSES":      2,        # fg/bg class-agnostic
    "LABEL_SMOOTHING":  0.1,

    # ---- DN-DETR denoising ----
    "DN_NUMBER":        5,        # denoising groups per image
    "DN_NOISE_SCALE":   0.4,      # box coordinate noise
    "DN_LABEL_NOISE":   0.2,      # probability of flipping class label

    # ---- Mixed precision ----
    # A5000 supports BF16 natively (Ampere arch)
    "BF16": True,
    "USE_GRAD_CHECKPOINTING": True,

    # ---- Multi-GPU ----
    "USE_MULTI_GPU": True,        # auto DataParallel if NUM_GPUS > 1

    # ---- Eval / Logging ----
    "EVAL_BATCH_SIZE":  24,       # A5000 can handle larger eval batches
    "NUM_VIS_SAMPLES":  6,
    "LOG_EVERY":        50,
    "LOG_CSV":          True,       # enable per-step CSV logging (training_log.csv)
    "LOG_GRAD_EVERY":   100,        # compute gradient norms every N steps
    "LOG_VRAM_EVERY":   200,        # log per-GPU VRAM every N steps
    "SAVE_EVERY_EPOCH": True,
    "KEEP_TOP_K":       3,

    # ---- DataLoader ----
    # A5000 + Linux: can safely use num_workers > 0
    # (unlike Kaggle T4 which had RAM issues with forking)
    "NUM_WORKERS": 4,

    # ---- Task tokens (Florence-2) ----
    "TASK_GROUNDING":   "<CAPTION_TO_PHRASE_GROUNDING>",
    "TASK_CAPTIONING":  "<CAPTION>",
    "SKIP_FLICKR_PHASE1": True,   # Flickr30k has 0 boxes -> skip Phase 1
}


def print_config():
    """Pretty-print configuration for logging."""
    print("=" * 60)
    print("  CONFIGURATION")
    print("=" * 60)
    print(f"  GPU:         {_GPU_NAME}")
    print(f"  VRAM:        {_VRAM_GB} GB")
    print(f"  Num GPUs:    {NUM_GPUS}")
    print(f"  Device:      {DEVICE}")
    print(f"  Batch size:  {CFG['BATCH_SIZE']} (grad_accum={CFG['GRAD_ACCUM']})")
    print(f"  Eff. batch:  {CFG['BATCH_SIZE'] * CFG['GRAD_ACCUM']}")
    print(f"  LR DETR:     {CFG['LR_DETR']}")
    print(f"  Epochs:      {CFG['NUM_EPOCHS']}")
    print(f"  Workers:     {CFG['NUM_WORKERS']}")
    print(f"  BF16:        {CFG['BF16']}")
    print(f"  Output:      {CFG['OUTPUT_DIR']}")
    print("=" * 60)


if __name__ == "__main__":
    print_config()
