# Florence-2 + Non-Autoregressive DN-DETR Localization

[![CI](https://github.com/TTDucAI18/florence2-detr-nar-grounding/actions/workflows/ci.yml/badge.svg)](https://github.com/TTDucAI18/florence2-detr-nar-grounding/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-4.35--4.49-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/microsoft/Florence-2-base)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Class-Agnostic Non-Autoregressive (NAR) Object Localization via Dual-Head Multi-Task Adaptation on `microsoft/Florence-2-base`.** Replaces sequential `<loc_*>` token decoding with a parallel visual-only **Denoising DETR head (`DetrNarHead`, `NUM_CLASSES=2`)** while retaining the autoregressive BART decoder for image captioning.

[IEEE Manuscript (`paper_ieee/`)](paper_ieee/main.pdf) · [CFP & Submission Checklist](paper_ieee/SUBMISSION_CHECKLIST.md) · [Technical Report](docs/TECHNICAL_REPORT.md) · [Model Card](MODEL_CARD.md) · [Inference CLI](predict.py) · [Gradio Demo](app.py)

---

## Highlights & Key Results

- **$\mathcal{O}(1)$ Constant Latency vs. $\mathcal{O}(K)$ Autoregressive Scaling:** Under identical single-GPU (`Tesla T4`, `FP16`, `sdpa`, `bs=1`) evaluation across all `4,952` COCO `val2017` images, NAR DETR executes in **`57.54 ms` (`17.38 FPS`, slope `0.004 ms/obj`)** across low (`1–5`), medium (`6–15`), and high (`>15` objects) scenes, vs. `400.91 ms` greedy (`beam=1`) and `680.79 ms` (`beam=3` stratified) for Florence-2 `<OD>` — achieving **`6.97×` overall** and **`13.67×` (`16.27×` vs. `beam=3`) speedup** in dense scenes (`>15` objects). *(On RTX A5000 BF16, NAR grounding runs in `26.17 ms` / `~38.2 FPS`.)*
- **`+11.61` Unified Class-Agnostic COCO mAP:** Evaluated in native COCO pixel coordinates under identical 1-class scoring (`id=0`, zero box filtering), Phase 2 NAR (`best_phase2.pth`) scores **`33.55` mAP (`54.12` AP50)** vs. **`21.95` mAP (`32.74` AP50)** for greedy AR Florence-2 `<OD>` (peak Phase 2 validation: **`35.17` mAP / `56.35` AP50** at Epoch 38).
- **Controlled Ablations Closing All-Background Collapse:** Verified on COCO `val2017` (`4,952` images): Vanilla CE (`3.39` mAP) $\rightarrow$ +Sigmoid Focal Loss (`18.14` mAP) $\rightarrow$ +DN-DETR (`20.23` mAP); `PositionEmbeddingSine2D` (`6.98 → 20.23` mAP, `+13.26`); and 4-stage progressive unfreezing vs. Epoch-0 unfreezing (`0` vs. `2` FP16 overflows, `+1.40` CIDEr, lower peak DaViT grad norm).
- **Parameter-Efficient Phase 1 + Progressive Phase 2:** Phase 1 trains only **`~6.8M / 238M` parameters (`2.9%`)** with `focal_alpha=0.75`; Phase 2 progressively unfreezes DaViT & BART across 50 DDP epochs (`focal_alpha=0.25`) while keeping effective batch size near `80`.

---

## Architecture Overview

Generative VLMs like Florence-2 emit spatial locations sequentially (`<loc_x1><loc_y1><loc_x2><loc_y2>`), creating an $\mathcal{O}(K)$ latency bottleneck in dense scenes and weakening 2D spatial priors. Our dual-head adaptation preserves Florence-2's **DaViT** visual features and **BART** captioning head while routing unpooled DaViT tokens (`forward_features_unpool`) into a visual-only 4-layer **DN-DETR** decoder (`NUM_CLASSES=2`) augmented with `PositionEmbeddingSine2D`:

<p align="center">
  <img src="assets/figures/pipeline_grounding.png" alt="Non-Autoregressive DN-DETR Localization Pipeline" width="88%" />
</p>

<p align="center">
  <img src="assets/figures/phase1_architecture.png" alt="Florence-2 + DETR NAR Dual-Head Architecture" width="88%" />
</p>

---

## Quantitative Benchmarks

### 1. Object-Density-Stratified Latency (`Tesla T4`, `FP16`, `sdpa`, `bs=1`, `COCO val2017`)

Measured with `phase_2/benchmark_density.py` (`docs/results/density_benchmark_results.json`):

| Density Stratum ($n$) | AR `<OD>` (`beam=3`)$^\dagger$ | AR `<OD>` (`beam=1`) | **NAR DETR (Ours)** | Speedup (`vs b=1` / `vs b=3`) |
|---|---|---|---|---|
| **1–5 objects** (`2,769`) | `299.27 ms` (`3.34 FPS`) | `254.52 ms` (`3.93 FPS`) | **`57.53 ms` (`17.38 FPS`)** | **`4.42×` / `5.21×`** |
| **6–15 objects** (`1,541`) | `592.14 ms` (`1.69 FPS`) | `502.92 ms` (`1.99 FPS`) | **`57.53 ms` (`17.38 FPS`)** | **`8.74×` / `10.28×`** |
| **>15 objects** (`642`) | `937.11 ms` (`1.07 FPS`) | `787.42 ms` (`1.27 FPS`) | **`57.60 ms` (`17.36 FPS`)** | **`13.67×` / `16.27×`** |
| **Overall** (`4,952`) | `680.79 ms` (`1.47 FPS`) | `400.91 ms` (`2.49 FPS`) | **`57.54 ms` (`17.38 FPS`)** | **`6.97×` / `11.82×`** |

*$^\dagger$ `beam=3` evaluated on `1,342` stratified images (`350` low, `350` medium, all `642` high).*

| Density Latency Breakdown | $\mathcal{O}(1)$ vs. $\mathcal{O}(K)$ Scaling |
|---|---|
| ![Latency vs Density Strata](assets/figures/latency_vs_density_strata.png) | ![Latency Scaling Scatter](assets/figures/latency_scaling_scatter.png) |

### 2. Unified Localization & Multi-Benchmark Captioning Evaluation

| Dataset / Protocol | Metric | Florence-2-base (ZS) | Phase 2 DETR NAR (Ours) | Delta |
|---|---|---|---|---|
| **COCO `val2017` (Unified 1-cls, native px)** | mAP / AP50 / AR100 | `21.95 / 32.74 / 49.20` (`b=1`) | **`33.55 / 54.12 / 52.22`** | **`+11.61 / +21.38 / +3.02`** |
| **COCO `val2017` (80-cls AR ref)** | mAP / AP50 | `30.76 / 42.11` *(drops `40.0%` unmatched boxes)* | — | — |
| **COCO `val2017` Captioning** | CIDEr | **`134.3`** | `104.4` | `-29.9` |
| **Flickr30k Captioning** | CIDEr | `78.5` | **`79.3`** | **`+0.8`** |
| **TextCaps Captioning** | CIDEr | `70.1` | **`75.0`** | **`+4.9`** |
| **NoCaps Captioning** | CIDEr | **`118.7`** | `100.6` | `-18.1` |

### 3. Controlled Ablation Summary (`COCO val2017`, `4,952` images)

| Suite | Configuration | mAP | AP50 | AR100 | Key Observation |
|---|---|---|---|---|---|
| **1: Loss/DN** (`2× T4`, 24 ep, $\alpha=0.75$) | `vanilla_ce` (no DN) | `3.39` | `9.05` | `35.87` | All-Background Collapse (`fg_max=0.334`) |
| **1: Loss/DN** (`2× T4`, 24 ep, $\alpha=0.75$) | `focal_no_dn` | `18.14` | `35.60` | `35.38` | `+14.75` mAP collapse recovery (`fg_max=0.731`) |
| **1: Loss/DN** (`2× T4`, 24 ep, $\alpha=0.75$) | **`focal_dn` (+ DN-DETR)** | **`20.23`** | **`39.28`** | **`36.96`** | **`+2.09` mAP** over Focal-only (`fg_max=0.754`) |
| **2: PosEmb** (`2× T4`, 24 ep, $\alpha=0.75$) | `no_pos_embed` | `6.98` | `15.78` | `24.03` | Weak spatial regression |
| **2: PosEmb** (`2× T4`, 24 ep, $\alpha=0.75$) | **`with_pos_embed` (`Sine2D`)** | **`20.23`** | **`39.28`** | **`36.96`** | **`+13.26` mAP (`2.9×`)** |
| **3: Unfreeze** (`T4`, 12 ep, $\alpha=0.25$) | `epoch0_unfreeze` | **`23.49`** | **`42.27`** | **`43.99`** | `102.62` CIDEr; `2` Ep-0 overflows; Ep-5 DaViT grad spike `49.44` |
| **3: Unfreeze** (`T4`, 12 ep, $\alpha=0.25$) | **`progressive_unfreeze`** | `23.29` | `42.07` | `42.42` | **`104.02` CIDEr**; `0` overflows; lower peak DaViT grad (`40.61`) |

<p align="center">
  <img src="assets/figures/ablation_dynamics.png" alt="Ablation Validation Curves" width="92%" />
</p>

---

## Training Dynamics & Qualitative Results

| Validation mAP Across Configurations | Multi-Phase Loss Convergence |
|---|---|
| ![Validation mAP Progression](assets/figures/cur_map.png) | ![Loss Convergence](assets/figures/loss_total.png) |

<p align="center">
  <img src="assets/figures/example_177015_pred.png" alt="COCO 177015 Prediction" width="62%" />
</p>

> **Predicted Caption:** *"A man sitting on a couch with a cat on his lap using a laptop."*  
> **Ground-Truth Box Alignment:** Person `0.987` IoU (`0.98` conf) · Cat `0.991` IoU (`0.96` conf) · Laptop `0.987` IoU (`0.94` conf) · Couch `0.990` IoU (`0.91` conf) · Refrigerator `0.983` IoU (`0.85` conf)

---

## Repository Structure

```text
florence2-detr-nar-grounding/
├── predict.py                  # Unified CLI for single-image localization + captioning
├── app.py                      # Interactive Gradio demo UI
├── requirements.txt            # Core Python dependencies
├── MODEL_CARD.md               # Hugging Face Hub compatible model card
├── paper_ieee/                 # 2-column IEEEtran manuscript bundle (ICIP/ICME/IJCNN)
│   ├── main.tex / main.pdf     # Double-blind 6-page IEEEtran conference paper
│   ├── references.bib          # Verified BibTeX citations
│   ├── figures/                # Vector PDF and PNG paper figures
│   ├── build_check.sh          # LaTeX build + page count / ref check script
│   └── SUBMISSION_CHECKLIST.md # Verified IEEE CFP table & manual portal checklist
├── docs/
│   ├── TECHNICAL_REPORT.md     # Full technical report & protocol reconciliations
│   └── results/                # Benchmark & ablation JSON/CSV/log artifacts
├── scripts/
│   ├── plot_paper_figures.py   # Reproducible Matplotlib/vector PDF plot generator
│   └── check_secrets.py        # Pre-commit secret & large-artifact scanner
├── assets/figures/             # Architecture diagrams, training curves, qualitative & paper plots
├── phase_1/
│   ├── migration/              # Modular Phase 1 training (frozen backbone + DN-DETR, alpha=0.75)
│   ├── linearProj_only/        # Linear-projection ablation + epoch/step logs
│   └── phase1_log.csv          # Phase 1 epoch metrics log
├── phase_2/
│   ├── config.py               # 4-stage unfreezing schedule & dynamic batch configs
│   ├── model.py                # FlorenceModel, DetrNarHead, PositionEmbeddingSine2D
│   ├── datasets.py             # COCO, Flickr30k, Visual Genome, NoCaps/TextCaps loaders
│   ├── train.py                # Multi-GPU DDP training pipeline
│   ├── benchmark.py            # Localization mAP, CIDEr & ms/image latency profiler
│   ├── benchmark_density.py    # Same-GPU density-stratified AR vs NAR & unified mAP evaluator
│   ├── ablate.py               # Reproducible 3-suite Gap #5 ablation runner
│   ├── final_evaluation.py     # Multi-GPU standardized evaluation across 4 benchmarks
│   ├── zero_shot_eval.py       # Reproducible Florence-2-base zero-shot baseline evaluator
│   └── phase2_log.csv          # Phase 2 epoch metrics log
├── tests/
│   └── test_detr_nar_head.py   # CPU unit tests for DETR head, toggles, DN mask & schedule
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

Checkpoints (~1.9 GB) are excluded from Git history. Place your trained Phase 2 checkpoint at `./checkpoints/phase2/best_phase2.pth`.

### 3. CLI Inference & Interactive Demo

```bash
python predict.py \
  --image path/to/image.jpg \
  --ckpt ./checkpoints/phase2/best_phase2.pth \
  --threshold 0.35 \
  --output prediction_vis.jpg \
  --json-out prediction.json

python app.py --ckpt ./checkpoints/phase2/best_phase2.pth
```

### 4. Reproducing Benchmarks, Ablations & Tests

```bash
# Same-GPU density-stratified latency & unified class-agnostic mAP
DATA_ROOT=./data python phase_2/benchmark_density.py --ckpt ./checkpoints/phase2/best_phase2.pth

# Controlled Gap #5 ablation suites
DATA_ROOT=./data python phase_2/ablate.py --suite all --epochs_s12 24 --train_samples 12000

# CPU unit tests & secret check
pytest -v tests/
python scripts/check_secrets.py
```

---

## Citation

```bibtex
@misc{truong2026florencedetrnar,
  author       = {Truong, Trong Duc},
  title        = {Class-Agnostic Non-Autoregressive Object Localization via Dual-Head Adaptation on Florence-2},
  year         = {2026},
  howpublished = {\url{https://github.com/TTDucAI18/florence2-detr-nar-grounding}}
}
```

## License

Released under the [MIT License](LICENSE).
