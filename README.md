# Florence-2 + Non-Autoregressive DN-DETR Grounding

[![CI](https://github.com/TTDucAI18/florence2-detr-nar-grounding/actions/workflows/ci.yml/badge.svg)](https://github.com/TTDucAI18/florence2-detr-nar-grounding/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-4.35--4.49-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/microsoft/Florence-2-base)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Accelerating Vision-Language Grounding by replacing autoregressive coordinate token decoding with a parallel Non-Autoregressive (NAR) Denoising DETR head (`DetrNarHead`) on top of `microsoft/Florence-2-base`.**

[Technical Report](docs/TECHNICAL_REPORT.md) · [Model Card](MODEL_CARD.md) · [Inference CLI](predict.py) · [Gradio Demo](app.py)

---

## Highlights & Key Results

- **+4.2 COCO mAP over zero-shot Florence-2-base** on standardized local evaluation (`33.9` vs `29.7` mAP; peak validation **`35.17 mAP` / `56.35 AP50`** at Epoch 38).
- **~26.2 ms single-pass grounding latency (~38.2 FPS)** on an NVIDIA RTX A5000 across all 4,952 COCO `val2017` images — **~4× faster** than autoregressive beam-search captioning (`104.45 ms`) on the same backbone.
- **Parameter-efficient Phase 1 warm-up:** trains only **`~6.8M / 238M` parameters (`2.9%`)** with DaViT and BART completely frozen to initialize 2D spatial priors before joint fine-tuning.
- **Stabilized DETR convergence:** solves *All-Background Collapse* via **Sigmoid Focal Loss** ($\alpha=0.25, \gamma=2.0$) and **DN-DETR denoising queries** (`dn_number=5`) with strict leakage-blocking attention masks.
- **Hardware-aware 4-stage DDP curriculum:** progressively unfreezes DaViT & BART across 50 epochs while inversely scaling micro-batch size (`20 → 10 → 6 → 4`) and gradient accumulation (`2 → 4 → 7 → 10`) to keep effective batch size constant (`~80`) inside 24 GB VRAM.

---

## Architecture Overview

Generative VLMs like Florence-2 emit spatial locations sequentially (`<loc_x1><loc_y1><loc_x2><loc_y2>`), creating a linear latency bottleneck in dense scenes and weakening absolute 2D spatial priors. We keep Florence-2's **DaViT** visual representations and **BART** captioning head, while routing unpooled DaViT feature maps into a parallel 4-layer **DN-DETR** decoder augmented with `PositionEmbeddingSine2D`:

<p align="center">
  <img src="assets/figures/pipeline_grounding.png" alt="Non-Autoregressive DN-DETR Grounding Pipeline" width="88%" />
</p>

<p align="center">
  <img src="assets/figures/phase1_architecture.png" alt="Florence-2 + DETR NAR Architecture" width="88%" />
</p>

---

## Quantitative Benchmarks

### 1. Standardized Multi-Benchmark Evaluation

Evaluated with identical local evaluation pipelines (`phase_2/final_evaluation.py` and `phase_2/zero_shot_eval.py`) comparing our final Phase 2 model (`best_phase2.pth`) against the unmodified `microsoft/Florence-2-base` zero-shot baseline:

| Dataset | Task | Metric | Florence-2-base (Zero-Shot) | Phase 2 DETR NAR (Ours) | Delta |
|---|---|---|---|---|---|
| **COCO 2017 val** | Grounding / Detection | mAP | `29.7` | **`33.9`** | **`+4.2`** |
| **COCO 2017 val** | Captioning | CIDEr | **`134.3`** | `104.4` | `-29.9` |
| **Flickr30k val** | Captioning | CIDEr | `78.5` | **`79.3`** | **`+0.8`** |
| **TextCaps val** | OCR Captioning | CIDEr | `70.1` | **`75.0`** | **`+4.9`** |
| **NoCaps val** | Novel-Object Captioning | CIDEr | **`118.7`** | `100.6` | `-18.1` |

### 2. Per-Image Inference Latency (`COCO val2017`, `4,952` images, NVIDIA RTX A5000)

Measured with `phase_2/benchmark.py` (BF16 autocast, `torch.cuda.synchronize()` around each forward pass):

| Path | Avg Latency | Median | Fastest | Throughput |
|---|---|---|---|---|
| **Grounding (`DetrNarHead`, single-pass NAR)** | **`26.17 ± 6.09 ms`** | `26.04 ms` | `24.74 ms` | **~38.2 FPS** |
| **Captioning (`BART`, AR `num_beams=5`)** | `104.45 ± 10.45 ms` | `102.83 ms` | `80.66 ms` | ~9.6 FPS |

---

## Training Dynamics & Qualitative Results

| Validation mAP Across Configurations | Multi-Phase Loss Convergence |
|---|---|
| ![Validation mAP Progression](assets/figures/cur_map.png) | ![Loss Convergence](assets/figures/loss_total.png) |

- **Phase 1 (Frozen Backbone, 50 ep):** Reaches `26.83` mAP (`47.37` peak AP50). A **Linear-Projection-Only ablation** (`27.08` mAP, `47.81` AP50) confirms that a lightweight linear bottleneck cleanly maps frozen DaViT features into the DETR spatial space.
- **Phase 2 (4-Stage Progressive Unfreezing, 50 ep):** Builds from Phase 1 priors and peaks at **`35.17` mAP / `56.35` AP50 / `53.86` AR100** (Epoch 38) while preserving CIDEr (`98.6–110.3`).

### Qualitative Example (COCO 2017 Val `000000177015`)

<p align="center">
  <img src="assets/figures/example_177015_pred.png" alt="COCO 177015 Prediction" width="65%" />
</p>

> **Predicted Caption:** *"A man sitting on a couch with a cat on his lap using a laptop."*  
> **Ground-Truth Box Alignment:** Person `0.987` IoU (`0.98` conf) · Cat `0.991` IoU (`0.96` conf) · Laptop `0.987` IoU (`0.94` conf) · Couch `0.990` IoU (`0.91` conf) · Refrigerator `0.983` IoU (`0.85` conf)

---

## Engineering Highlights & Alignment Tax Analysis

1. **Fixing Vanilla DETR Collapse:** Standard cross-entropy collapses 100 queries to all-background under sparse GT boxes. Combining `sigmoid_focal_loss` (`alpha=0.25, gamma=2.0`) with DN-DETR denoising queries (`5` groups, coordinate & label noise) and explicit `attn_mask` isolation drives rapid convergence from Epoch 1.
2. **Caption-Only Sample Safety:** In `_hungarian_loss`, samples without bounding boxes (e.g., Flickr30k) are skipped from grounding gradients rather than acting as all-negative targets, while non-human pseudo-captions are masked (`-100`) via `CAPTION_LOSS_SOURCES`.
3. **VRAM-Constant DDP Unfreezing:** `FlorenceModel.forward` detaches `pixel_values` before captioning so DaViT activation graphs are not duplicated, and `train.py` pairs gradient checkpointing with inverse batch/accumulation scaling across stages.
4. **Honest Alignment Tax Diagnosis:** Unfreezing DaViT improves dense localization (`+4.2` COCO mAP) and OCR-focused TextCaps (`+4.9` CIDEr), while shifting shared visual features away from open-domain captioning (COCO CIDEr `-29.9`, NoCaps `-18.1`). See [Section 7 of the Technical Report](docs/TECHNICAL_REPORT.md#7-discussion-the-alignment-tax--future-work) for proposed remedies (task-specific LoRA branches, GradNorm, and KL teacher distillation).

---

## Repository Structure

```text
florence2-detr-nar-grounding/
├── predict.py                  # Unified CLI for single-image grounding + captioning
├── app.py                      # Interactive Gradio demo UI
├── requirements.txt            # Core Python dependencies
├── MODEL_CARD.md               # Hugging Face Hub compatible model card
├── docs/
│   └── TECHNICAL_REPORT.md     # Full public technical report & derivations
├── assets/figures/             # Architecture diagrams, training curves, qualitative outputs
├── phase_1/
│   ├── migration/              # Modular Phase 1 training (frozen backbone + DN-DETR)
│   ├── linearProj_only/        # Linear-projection ablation + epoch/step logs
│   └── phase1_log.csv          # Phase 1 epoch metrics log
├── phase_2/
│   ├── config.py               # 4-stage unfreezing schedule & dynamic batch configs
│   ├── model.py                # FlorenceModel, DetrNarHead, PositionEmbeddingSine2D
│   ├── datasets.py             # COCO, Flickr30k, Visual Genome, NoCaps/TextCaps loaders
│   ├── train.py                # Multi-GPU DDP training pipeline
│   ├── benchmark.py            # Grounding mAP, CIDEr & ms/image latency profiler
│   ├── final_evaluation.py     # Multi-GPU standardized evaluation across 4 benchmarks
│   ├── zero_shot_eval.py       # Reproducible Florence-2-base zero-shot baseline evaluator
│   └── phase2_log.csv          # Phase 2 epoch metrics log
├── tests/
│   └── test_detr_nar_head.py   # CPU unit tests for DETR head, DN mask, loss & schedule
└── .github/workflows/ci.yml    # GitHub Actions CI (ruff + pytest)
```

---

## Quickstart

### 1. Installation

```bash
git clone https://github.com/TTDucAI18/florence2-detr-nar-grounding.git
cd florence2-detr-nar-grounding
pip install -r requirements.txt
```

### 2. Model Weights

Checkpoints (~1.9 GB) are excluded from Git history. Place your trained Phase 2 checkpoint (or download from Hugging Face Hub once published) at:

```text
./checkpoints/phase2/best_phase2.pth
```

### 3. CLI Inference & Interactive Demo

```bash
# Single-image CLI inference (grounding + captioning + latency)
python predict.py \
  --image path/to/image.jpg \
  --ckpt ./checkpoints/phase2/best_phase2.pth \
  --threshold 0.35 \
  --output prediction_vis.jpg \
  --json-out prediction.json

# Launch interactive Gradio web demo (requires: pip install gradio>=4.0)
python app.py --ckpt ./checkpoints/phase2/best_phase2.pth
```

### 4. Training & Benchmarking

```bash
# Phase 1: Frozen-backbone DETR NAR warm-up
cd phase_1/migration
DATA_ROOT=../../data python train.py

# Phase 2: 2-GPU DDP progressive unfreezing
cd ../../phase_2
DATA_ROOT=../data torchrun --nproc_per_node=2 train.py \
  --phase1_ckpt ../checkpoints/phase1/phase1_best.pt

# Latency & accuracy benchmark on COCO val2017
DATA_ROOT=../data python benchmark.py --ckpt ../checkpoints/phase2/best_phase2.pth --max_samples 0
```

### 5. Running Unit Tests (CPU, No Weights or Datasets Required)

```bash
pytest -v tests/
```

---

## Citation

If you find this architecture or training recipe helpful, please cite:

```bibtex
@misc{truong2026florencedetrnar,
  author       = {Truong, Trong Duc},
  title        = {Accelerating Vision-Language Grounding: Integrating a Non-Autoregressive DETR Head into Florence-2},
  year         = {2026},
  howpublished = {\url{https://github.com/TTDucAI18/florence2-detr-nar-grounding}}
}
```

## License

Released under the [MIT License](LICENSE).
