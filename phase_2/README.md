# Florence-2 DETR NAR — Phase 2 (Joint Multi-Modal Fine-Tuning)

DistributedDataParallel (DDP) training, evaluation, and latency benchmarking for joint Non-Autoregressive (NAR) object grounding and autoregressive captioning.

## Files

| File | Purpose |
|------|---------|
| `config.py` | Hyperparameters, dataset paths, staged unfreezing schedule, differential LRs |
| `model.py` | `FlorenceModel`, `DetrNarHead` (DN-DETR), `PositionEmbeddingSine2D`, staged unfreeze helpers |
| `datasets.py` | COCO 2017, Flickr30k, Visual Genome, optional JSONL shards, cached HF NoCaps/TextCaps |
| `checkpoint.py` | Checkpoint save/load and top-$k$ rotation |
| `evaluate.py` | COCO mAP / AP50 / AR100 and CIDEr validation |
| `visualize.py` | Bounding box (GT vs Pred) and caption visualization grids |
| `train.py` | DDP training entry point with staged unfreezing and dynamic batch sizing |
| `benchmark.py` | Full validation benchmark for grounding mAP, captioning CIDEr, and per-image latency |
| `final_evaluation.py` | Multi-GPU evaluation across COCO 2017, Flickr30k, NoCaps, and TextCaps |
| `zero_shot_eval.py` | Reproducible local evaluation baseline for unmodified `microsoft/Florence-2-base` |
| `inference_example.py` | Single-image Phase 2 CLI inference helper |
| `test_env.py` | Pre-flight environment, GPU, and dataset path verification |

## Quick Start

```bash
# 1. Check environment and dataset paths
DATA_ROOT=./data python test_env.py

# 2. Train with 2 GPUs (DDP) from a Phase 1 checkpoint
DATA_ROOT=./data torchrun --nproc_per_node=2 train.py --phase1_ckpt ./checkpoints/phase1/phase1_best.pt

# 3. Resume from a Phase 2 checkpoint
DATA_ROOT=./data torchrun --nproc_per_node=2 train.py --resume ./checkpoints/phase2/phase2_florence_detr_ep015_step10000.pt --resume_epoch 15

# 4. Run latency + accuracy benchmark on COCO val2017
DATA_ROOT=./data python benchmark.py --ckpt ./checkpoints/phase2/best_phase2.pth --max_samples 0

# 5. Run multi-GPU standardized evaluation (COCO, Flickr30k, NoCaps, TextCaps)
DATA_ROOT=./data python final_evaluation.py --ckpt ./checkpoints/phase2/best_phase2.pth
```

## Phase 2 Training Curriculum (`config.py`)

To avoid catastrophic forgetting while jointly optimizing continuous bounding box regression and discrete token generation, Phase 2 applies a 4-stage progressive unfreezing schedule with constant effective batch size ($\approx 80$ across 2 GPUs via inverse gradient accumulation scaling):

| Stage | Epochs | Trainable Backbone Additions | Caption Loss | Per-GPU Batch × Grad Accum (2 GPUs) |
|-------|--------|------------------------------|--------------|-------------------------------------|
| Stage 1 | 0–4 | Frozen backbone (DETR + linear proj + BART adapter only) | Off | `20 × 2` (`eff = 80`) |
| Stage 2 | 5–9 | + Last DaViT vision stage (`lr = 1e-6`) | Off | `10 × 4` (`eff = 80`) |
| Stage 3 | 10–14 | + Top 2 BART decoder layers (`lr = 5e-6`) | On | `6 × 7` (`eff = 84`) |
| Stage 4 | 15–49 | + Top 4 BART decoder layers + `lm_head` | On | `4 × 10` (`eff = 80`) |

- **Loss weights**: `LAMBDA_CAPTION = 1.0`, `LAMBDA_GROUND = 1.0`, `LAMBDA_DN = 1.0`
- **Differential LRs**: `LR_DETR = 5e-5`, `LR_LINEAR = 5e-5`, `LR_BART_ADAPTER = 5e-5`, `LR_BART_DEC = 5e-6`, `LR_DAVIT = 1e-6`
- **Memory optimization**: BF16 mixed precision + gradient checkpointing on DaViT and unfrozen BART decoder layers (`USE_GRAD_CHECKPOINTING = True`).
