"""
Florence-2 DETR NAR — Phase 2 Configuration
=============================================
Joint grounding + captioning with partial backbone unfreezing.
Hardware target: 2x NVIDIA A5000 (24 GB VRAM each).
Datasets: COCO2017 + Flickr30k + Visual Genome + Additional JSONL
          + NoCaps (HuggingFace) + TextCaps (HuggingFace).

Training: DistributedDataParallel (DDP) with per-stage batch sizing.
Checkpointing: best_phase2.pth saved whenever mAP improves (never deleted).
"""
import os
import torch

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ── Hardware auto-detect ──────────────────────────────────────────────────
NUM_GPUS = torch.cuda.device_count()
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
_GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
_VRAM_GB = (
    torch.cuda.get_device_properties(0).total_memory // (1024**3)
    if torch.cuda.is_available()
    else 0
)

# ── Dataset roots ─────────────────────────────────────────────────────────
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
COCO_ROOT = os.path.join(DATA_ROOT, "coco2017")
FLICKR_ROOT = os.path.join(DATA_ROOT, "flickr/flickr30k_images")
VG_ROOT = os.path.join(DATA_ROOT, "visualgnome")

# ── Optional additional local datasets (JSONL + images) ──────────────────
# Each entry: {"root": path_to_folder, "name": display_name}
# Folder structure: annotations.jsonl + train/ (containing .jpg files)
_ADDITIONAL_ROOT = os.environ.get("ADDITIONAL_DATA_ROOT", "")
ADDITIONAL_DATASETS = []

# ── Main config ───────────────────────────────────────────────────────────
CFG = {
    "MODEL_ID": "microsoft/Florence-2-base",

    # ---- Device / Hardware ----
    "DEVICE": DEVICE,
    "NUM_GPUS": NUM_GPUS,

    # ---- Phase 1 checkpoint (REQUIRED) ----
    "PHASE1_CKPT": os.environ.get(
        "PHASE1_CKPT",
        "./checkpoints/phase1/phase1_best.pt",
    ),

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
        os.path.join(VG_ROOT, "images"),
        os.path.join(VG_ROOT, "images2", "VG_100K_2"),
    ],

    # ---- Additional JSONL datasets (grounding) ----
    "ADDITIONAL_DATASETS": ADDITIONAL_DATASETS,
    # Shard optional additional datasets across epochs to keep VRAM bounded.
    # Total per epoch ≈ COCO(12K) + Flickr(12K) + VG(12K) + optional custom JSONL shards.
    "ADDITIONAL_SHARD_COUNT": 4,  # how many shards to split each additional dataset into

    # ---- Data sampling ----
    "MAX_TRAIN_SAMPLES": 12000,   # per source (COCO/Flickr/VG)
    "MAX_EVAL_SAMPLES":  5000,

    # ---- Training ----
    "OUTPUT_DIR":       "./checkpoints/phase2",
    "CHECKPOINT_NAME":  "phase2_florence_detr",
    "RESUME_FROM":      None,
    "RESUME_EPOCH":     None,
    "SEED":             42,
    "NUM_EPOCHS":       50,      # Must match cosine schedule length; do NOT extend
    "EARLY_STOP_PATIENCE": 100,

    # ---- Best checkpoint (saved separately, never deleted by keep_top_k) ----
    # Always written to OUTPUT_DIR/best_phase2.pth when mAP improves.
    "BEST_CKPT_NAME":   "best_phase2.pth",

    # ══════════════════════════════════════════════════════════════════════
    # ── PER-STAGE BATCH SIZE (per GPU) ──
    # DDP: each GPU processes BATCH_SIZE_PER_GPU[stage] samples.
    # Effective batch = bs_per_gpu * NUM_GPUS * GRAD_ACCUM
    #
    # Stage 1 (frozen backbone): low VRAM → large batch
    # Stage 2 (DaViT unfrozen): activations stored → reduce batch
    # Stage 3-4 (BART added):   more activations  → reduce further
    # ══════════════════════════════════════════════════════════════════════
    "BATCH_SIZE_PER_GPU": {
        1: 20,   # ~5 GB VRAM (backbone frozen, no activation storage)
        2: 10,   # ~14 GB VRAM (DaViT last stage grad + checkpointing)
        3: 6,    # ~18 GB VRAM (+ BART top-2 layers + captioning ON)
        4: 4,    # ~20 GB VRAM (+ BART top-4 + lm_head + caption)
    },
    "GRAD_ACCUM": {
        1: 2,    # eff_bs = 20*2*2 = 80
        2: 4,    # eff_bs = 10*2*4 = 80
        3: 7,    # eff_bs = 6*2*7  = 84 (~80)
        4: 10,   # eff_bs = 4*2*10 = 80
    },

    # ── Differential learning rates (per-stage, see UNFREEZE_SCHEDULE) ──
    "LR_DAVIT":          1e-6,    # DaViT backbone: very conservative
    "LR_BART_DEC":       5e-6,    # BART decoder layers: small
    "LR_BART_ADAPTER":   5e-5,    # BART adapter: needs to learn from scratch
    "LR_LINEAR":         5e-5,    # Linear projection: Phase 1 used 5e-4, use 10x lower
    "LR_DETR":           5e-5,    # DETR head: Phase 1 used 1e-4, use 2x lower

    "WEIGHT_DECAY":     0.01,
    "WARMUP_STEPS":     1000,     # Longer warmup for stability
    "MAX_GRAD_NORM":    0.5,

    # ── Loss weights ──
    # LAMBDA_CAPTION = 1.0: equal weight with grounding.
    # Previous value 0.6 suppressed BART learning and contributed to NaN cap loss.
    "LAMBDA_CAPTION":   1.0,
    "LAMBDA_GROUND":    1.0,
    "LAMBDA_DN":        1.0,

    # ══════════════════════════════════════════════════════════════════════
    # ── STAGED UNFREEZING SCHEDULE ──
    # Gradually unfreeze components to prevent BART/DaViT collapse.
    # Each stage defines what is trainable ON TOP of previous stages.
    #
    #   Stage 1 (ep 0-4):  DETR head + linear_proj + bart_adapter ONLY
    #   Stage 2 (ep 5-9):  + last DaViT stage (vision features adapt)
    #   Stage 3 (ep 10-14): + top 2 BART decoder layers (language starts)
    #   Stage 4 (ep 15+):  + top 4 BART layers + lm_head + captioning ON
    # ══════════════════════════════════════════════════════════════════════
    "UNFREEZE_SCHEDULE": {
        0:  {"stage": 1, "desc": "DETR + proj only",
             "davit_stages": 0, "bart_layers": 0, "lm_head": False, "caption": False},
        5:  {"stage": 2, "desc": "+ DaViT last stage",
             "davit_stages": 1, "bart_layers": 0, "lm_head": False, "caption": False},
        10: {"stage": 3, "desc": "+ BART top-2 layers",
             "davit_stages": 1, "bart_layers": 2, "lm_head": False, "caption": True},
        15: {"stage": 4, "desc": "+ BART top-4 + lm_head + full caption",
             "davit_stages": 1, "bart_layers": 4, "lm_head": True, "caption": True},
    },

    # ---- Architecture (must match Phase 1) ----
    "DETR_DIM":         256,
    "NUM_QUERIES":      100,
    "NUM_DETR_LAYERS":  4,
    "DETR_DROPOUT":     0.1,
    "NUM_CLASSES":      2,
    "LABEL_SMOOTHING":  0.1,

    # ---- DN-DETR ----
    "DN_NUMBER":        5,
    "DN_NOISE_SCALE":   0.4,
    "DN_LABEL_NOISE":   0.2,

    # ---- Mixed precision ----
    "BF16": True,
    # Gradient checkpointing trades compute for VRAM.
    # Critical for Stage 2+ to fit DaViT activations in 24GB.
    "USE_GRAD_CHECKPOINTING": True,

    # ── Eval / Logging ──
    "EVAL_BATCH_SIZE":  32,
    "NUM_VIS_SAMPLES":  6,
    "LOG_EVERY":        50,
    "LOG_GRAD_EVERY":   100,     # gradient norm logging interval
    "LOG_VRAM_EVERY":   200,     # VRAM usage logging interval
    "LOG_CSV":          True,    # write per-step CSV log
    "SAVE_EVERY_EPOCH": True,
    "KEEP_TOP_K":       3,

    # ---- DataLoader ----
    "NUM_WORKERS": 4,   # per GPU (DDP spawns separate workers per process)

    # ---- Task tokens ----
    "TASK_GROUNDING":   "<CAPTION_TO_PHRASE_GROUNDING>",
    "TASK_CAPTIONING":  "<CAPTION>",
    "SKIP_FLICKR_PHASE1": False,   # Phase 2: Flickr30k IS included
    # When True, Flickr is excluded from training when captioning is OFF
    # (Flickr has no boxes, so it provides zero grounding gradient)
    "SKIP_FLICKR_NO_CAPTION": True,

    # ── HuggingFace captioning datasets (NoCaps, TextCaps) ───────────────
    # These mirror the datasets used in final_evaluation.py so the model
    # is trained on the same distribution it will be evaluated on.
    # Set max_samples=0 to use the full split.
    # Caption loss is NOT masked for these (high-quality captions).
    "HF_CAPTIONING_DATASETS": [
        {
            "path": "lmms-lab/nocaps",
            "split": "validation",
            "name": "nocaps",
            "max_samples": 5000,
        },
        {
            "path": "lmms-lab/TextCaps",
            "split": "train",
            "name": "textcaps",
            "max_samples": 10000,
        },
    ],
    # Sources whose caption loss should NOT be masked (quality captions)
    # VG and additional JSONL remain masked (noisy pseudo-captions).
    "CAPTION_LOSS_SOURCES": {"coco", "flickr", "nocaps", "textcaps"},
}


def get_unfreeze_stage(epoch):
    """Return the unfreezing config for the given epoch."""
    schedule = CFG["UNFREEZE_SCHEDULE"]
    current = None
    for ep_threshold in sorted(schedule.keys()):
        if epoch >= ep_threshold:
            current = schedule[ep_threshold]
    return current or schedule[0]


def get_batch_size_for_stage(stage):
    """Return (batch_size_per_gpu, grad_accum) for the given stage."""
    bs_map = CFG["BATCH_SIZE_PER_GPU"]
    ga_map = CFG["GRAD_ACCUM"]
    bs = bs_map.get(stage, bs_map[max(bs_map.keys())])
    ga = ga_map.get(stage, ga_map[max(ga_map.keys())])
    return bs, ga


def print_config():
    """Pretty-print Phase 2 configuration."""
    print("=" * 60)
    print("  PHASE 2 CONFIGURATION (DDP)")
    print("=" * 60)
    print(f"  GPU:           {_GPU_NAME}")
    print(f"  VRAM:          {_VRAM_GB} GB")
    print(f"  Num GPUs:      {NUM_GPUS}")
    print(f"  Device:        {DEVICE}")
    print(f"  Per-stage batch sizes (per GPU):")
    for stg, bs in sorted(CFG["BATCH_SIZE_PER_GPU"].items()):
        ga = CFG["GRAD_ACCUM"].get(stg, 1)
        eff = bs * max(NUM_GPUS, 1) * ga
        print(f"    Stage {stg}: bs={bs}/gpu, accum={ga}, eff_bs={eff}")
    print(f"  LR DaViT:      {CFG['LR_DAVIT']}")
    print(f"  LR BART Dec:   {CFG['LR_BART_DEC']}")
    print(f"  LR DETR:       {CFG['LR_DETR']}")
    print(f"  Lambda cap:    {CFG['LAMBDA_CAPTION']}")
    print(f"  Lambda ground: {CFG['LAMBDA_GROUND']}")
    print(f"  Grad ckpt:     {CFG['USE_GRAD_CHECKPOINTING']}")
    print(f"  Phase1 ckpt:   {CFG['PHASE1_CKPT']}")
    print(f"  Epochs:        {CFG['NUM_EPOCHS']}")
    print(f"  Output:        {CFG['OUTPUT_DIR']}")
    print(f"  Best ckpt:     {CFG['OUTPUT_DIR']}/{CFG['BEST_CKPT_NAME']}")
    print(f"  Shard count:   {CFG['ADDITIONAL_SHARD_COUNT']}")
    print(f"  Caption loss sources: {sorted(CFG.get('CAPTION_LOSS_SOURCES', {}))}")
    print(f"  Additional datasets:")
    for ad in CFG.get("ADDITIONAL_DATASETS", []):
        print(f"    - {ad['name']}: {ad['root']}")
    print(f"  HF captioning datasets:")
    for hf in CFG.get("HF_CAPTIONING_DATASETS", []):
        ms = hf.get("max_samples", 0)
        ms_str = f"max={ms}" if ms > 0 else "full"
        print(f"    - {hf['name']}: {hf['path']} [{hf['split']}, {ms_str}]")
    print("  Unfreeze schedule:")
    for ep, s in sorted(CFG["UNFREEZE_SCHEDULE"].items()):
        print(f"    ep {ep:>2d}+: Stage {s['stage']} — {s['desc']}")
    print("=" * 60)


if __name__ == "__main__":
    print_config()
