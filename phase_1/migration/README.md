# Florence-2 DETR NAR Grounding Head - Phase 1

## Overview
Non-Autoregressive (NAR) grounding head for Florence-2 using DN-DETR architecture.
Migrated from Kaggle notebook to modular Python scripts for Linux + A5000 (24GB).

## Project Structure
```
migration/
├── config.py        # Centralized configuration (paths, hyperparams, hardware)
├── model.py         # DetrNarHead, FlorencePhase1Model, freeze/unfreeze
├── datasets.py      # COCO, Flickr30k, Visual Genome datasets + collate
├── evaluate.py      # COCO mAP evaluation + optional CIDEr
├── checkpoint.py    # CheckpointManager + zip utility
├── train.py         # Main training script (CLI entry point)
├── requirements.txt # Python dependencies
└── README.md        # This file
```

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt_tab', quiet=True)"
```

### 2. Prepare data
Set `DATA_ROOT` environment variable pointing to your data directory:
```
DATA_ROOT/
├── coco2017/
│   ├── train2017/
│   ├── val2017/
│   └── annotations/
│       ├── instances_train2017.json
│       ├── instances_val2017.json
│       ├── captions_train2017.json
│       └── captions_val2017.json
├── flickr30k/               (optional, skipped in Phase 1)
│   ├── flickr30k-images/
│   └── results.csv
└── visual_genome/            (optional)
    ├── objects.json
    └── images/
        ├── VG_100K/
        └── VG_100K_2/
```

### 3. Train
```bash
# Fresh start
DATA_ROOT=/data python train.py

# Resume from checkpoint
DATA_ROOT=/data python train.py --resume ./checkpoints/phase1/phase1_florence_detr_ep009_step3000.pt

# Resume with fresh optimizer (new LR)
DATA_ROOT=/data python train.py --resume ./checkpoints/phase1/phase1_florence_detr_ep009_step3000.pt --skip_optim
```

## Key Config Differences (A5000 vs Kaggle T4)

| Parameter        | Kaggle T4 (14GB)  | A5000 (24GB)       |
|------------------|--------------------|--------------------|
| BATCH_SIZE       | 8 (per GPU)        | 16 (single) / 32 (dual) |
| GRAD_ACCUM       | 4                  | 2 (single) / 1 (dual)   |
| Effective batch  | 32                 | 32                 |
| NUM_WORKERS      | 0 (RAM issues)     | 4 (Linux OK)       |
| EVAL_BATCH_SIZE  | 16                 | 24                 |
| BF16             | Yes (limited)      | Yes (native Ampere)|

## Architecture
- **Backbone**: Florence-2 (DaViT + BART) — frozen in Phase 1
- **Head**: DN-DETR decoder (4 layers, 256 dim, 100 queries)
- **Loss**: Hungarian matching + DN-DETR denoising (Focal + L1 + GIoU)
- **Trainable params**: ~6.8M / 238M (2.9%)
