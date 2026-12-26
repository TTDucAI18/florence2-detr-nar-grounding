# Accelerating Vision-Language Grounding: Integrating a Non-Autoregressive DETR Head into Florence-2

**Author:** Truong Trong Duc ([GitHub](https://github.com/TTDucAI18))  
**Date:** 2026  
**Codebase:** `TTDucAI18/florence2-detr-nar-grounding`  

---

## Abstract

Unified generative Vision-Language Models (VLMs) such as **Florence-2** achieve strong zero-shot generalization across captioning, detection, and grounding by casting spatial coordinates into discrete location tokens (e.g., `<loc_x1><loc_y1><loc_x2><loc_y2>`). However, autoregressive token-by-token coordinate generation introduces severe sequential latency in multi-object scenes and weakens 2D geometric priors when visual tokens are flattened for causal decoding.

This technical report documents the design, stabilization, and multi-stage training of a **Non-Autoregressive (NAR) Denoising DETR (`DetrNarHead`)** integrated directly onto the DaViT vision tower of `microsoft/Florence-2-base`. Across a two-phase curriculum on dual NVIDIA RTX A5000 (24 GB) GPUs:
- **Phase 1 (Frozen Backbone, ~2.9% trainable parameters)** establishes strong spatial localization priors via 2D sinusoidal positional embeddings, Sigmoid Focal Loss, and DN-DETR denoising queries, reaching **26.83 mAP** (`47.37` peak AP50) on COCO 2017 validation.
- **Phase 2 (4-Stage Progressive Multi-Modal Unfreezing under DDP)** jointly optimizes parallel bounding box regression and autoregressive BART captioning using differential learning rates and constant-effective-batch gradient scaling (`eff_bs ≈ 80`), peaking at **35.17 validation mAP** (`56.35` AP50, `53.86` AR100) while preserving captioning fluency.
- On a standardized multi-benchmark evaluation against our locally reproduced `Florence-2-base` zero-shot baseline, the final Phase 2 model improves **COCO Detection mAP by +4.2 points (`29.7 → 33.9`)**, **TextCaps CIDEr by +4.9 (`70.1 → 75.0`)**, and **Flickr30k CIDEr by +0.8 (`78.5 → 79.3`)**, while executing single-pass NAR grounding in **26.17 ms/image** (~38.2 FPS) versus **104.45 ms/image** for autoregressive beam-search captioning on an RTX A5000. We also analyze the observed **"Alignment Tax"** on open-domain captioning benchmarks (COCO CIDEr `134.3 → 104.4`, NoCaps `118.7 → 100.6`) and propose concrete mitigation strategies.

---

## 1. Motivation & Problem Formulation

### 1.1 The Autoregressive Bottleneck in Generative VLMs
In Florence-2, an input image $I \in \mathbb{R}^{H \times W \times 3}$ and task prompt $T$ are processed by a DaViT vision tower and a BART-style encoder-decoder that emits text and quantized spatial coordinates (`1,000` location bins) sequentially:

$$\mathcal{L}_{\text{AR}} = -\sum_{i=1}^{|y|} \log P_{\theta}(y_i \mid y_{<i}, V', T_{\text{prompt}})$$

When an image contains $K$ objects, sequential decoding requires generating at least $4K$ location tokens plus labels and delimiters. Latency scales linearly with object density, and flattening spatial features into 1D token sequences degrades exact 2D spatial geometry.

### 1.2 Parallel Set-Prediction Formulation
To decouple spatial localization from sequential decoding, we formulate grounding as parallel set prediction over $N = 100$ learnable object queries $Q \in \mathbb{R}^{N \times d}$ ($d = 256$):
1. **Semantic Spatial Memory:** DaViT extracts unpooled visual features $V = \text{DaViT}_{\text{unpool}}(I) \in \mathbb{R}^{B \times N_v \times D_v}$, projected to $d=256$ and augmented with absolute 2D sinusoidal positional embeddings $P \in \mathbb{R}^{1 \times N_v \times d}$.
2. **Parallel Decoding:** A 4-layer Transformer decoder maps $Q$ and memory $M$ in a single forward pass to $N$ predictions $\{(\hat{p}_k, \hat{b}_k)\}_{k=1}^{N}$, where $\hat{p}_k \in \mathbb{R}^{2}$ denotes foreground/background classification logits and $\hat{b}_k = (c_x, c_y, w, h) \in [0, 1]^4$ denotes sigmoid-normalized box coordinates.
3. **Bipartite Supervision:** The Hungarian algorithm finds the minimum-cost permutation $\hat{\sigma} \in \mathfrak{S}_N$:

$$\hat{\sigma} = \arg\min_{\sigma \in \mathfrak{S}_N} \sum_{i=1}^{M} \mathcal{L}_{\text{match}}\!\left(y_i, \hat{y}_{\sigma(i)}\right)$$

eliminating anchors and Non-Maximum Suppression (NMS) heuristics.

---

## 2. System Architecture

![Florence-2 Base Architecture](../assets/figures/florence_architecture.png)  
*Figure 1: Baseline `microsoft/Florence-2-base` unified seq2seq architecture combining DaViT visual embeddings with a BART multi-modality encoder-decoder.*

![Grounding Pipeline with DETR NAR Head](../assets/figures/pipeline_grounding.png)  
*Figure 2: Parallel Non-Autoregressive (NAR) Grounding pipeline featuring 2D sinusoidal positional embeddings, 4-layer DETR decoder, Hungarian matching, and isolated DN-DETR denoising queries.*

![Phase 1 Architecture Overview](../assets/figures/phase1_architecture.png)  
*Figure 3: Integration of the Linear Projection + `DetrNarHead` onto the DaViT vision tower alongside the autoregressive language branch.*

![Captioning Pipeline in Phase 2](../assets/figures/pipeline_captioning.png)  
*Figure 4: Joint Phase 2 captioning branch (`pixel_values.detach()`) decoupling BART decoder gradients from DaViT grounding activation graphs.*

### 2.1 Key Architectural Components (`phase_2/model.py`)

| Component | Module | Specification |
|---|---|---|
| Vision Backbone | `DaViT` (`forward_features_unpool`) | Multi-scale spatial-channel vision transformer from `microsoft/Florence-2-base` |
| Spatial Prior | `PositionEmbeddingSine2D` | 2D sinusoidal embeddings (`num_pos_feats = 128`, `temperature = 10000`), automatically handles square & non-square token grids |
| Visual Bottleneck | `linear_proj` | `Linear(dv, 256) + LayerNorm(256)` with Xavier uniform initialization |
| NAR Detection Head | `DetrNarHead` | 4-layer `TransformerDecoder` (`d_model = 256`, `nhead = 8`, `ffn = 1024`, `GELU`, `dropout = 0.1`), `100` learnable queries |
| Denoising Branch | `DN-DETR` (`_prepare_dn`, `_dn_loss`) | `dn_number = 5` denoising groups per image, `dn_noise_scale = 0.4`, `dn_label_noise = 0.2`, bidirectional attention mask blocking leakage between matching and DN queries |
| Caption Bridge | `bart_adapter` | `Linear(256, d_text) + LayerNorm(d_text)` over pooled visual tokens |

### 2.2 Resolving All-Background Collapse and Slow Convergence
Early DETR prototypes suffer from **All-Background Collapse** (with 100 queries and only a handful of ground-truth boxes per image, standard cross-entropy quickly pushes all queries to predict background) and unstable Hungarian assignments across early epochs. We resolve both issues through:
1. **Sigmoid Focal Loss (`alpha = 0.25`, `gamma = 2.0`):** Down-weights easy negative background queries and aligns the classification cost matrix in Hungarian matching with the focal gradient objective (`2.0 * L_cls + 5.0 * L_L1 + 2.0 * L_GIoU`).
2. **Denoising Queries (DN-DETR):** Perturbed ground-truth boxes and labels are projected via `dn_query_proj + label_enc` and decoded in parallel under a strict boolean `attn_mask` preventing information leakage into matching queries. Direct reconstruction gradients stabilize localization from Epoch 0.
3. **Caption-Only Batch Guard:** In `_hungarian_loss`, images with `0` valid bounding boxes (e.g., caption-only Flickr30k samples) are explicitly skipped from detection loss so they never suppress foreground confidence on the DETR queries.

---

## 3. Two-Phase Curriculum & Optimization Engineering

### 3.1 Phase 1: Frozen-Backbone Spatial Alignment
- **Trainable Scope:** Only `linear_proj`, `bart_adapter`, and `DetrNarHead` (~6.8M / 238M parameters, **2.9%**); DaViT and BART remain completely frozen (`requires_grad=False`).
- **Training Setup:** 50 epochs (`phase_1/migration/`), mixed precision BF16, AdamW with cosine LR schedule and warmup (`LR_DETR = 1e-4`, `LR_LINEAR = 5e-5`), effective batch size `32`.
- **Linear-Projection-Only Ablation (`phase_1/linearProj_only/`):** Trains only the linear bottleneck + DETR head without an extra visual adapter (`LR_LINEAR = 5e-4`, `LR_DETR = 1e-4`) to validate whether a minimal linear projection suffices to expose DaViT spatial features.

### 3.2 Phase 2: 4-Stage Progressive Multi-Modal Unfreezing
Unfreezing DaViT and BART simultaneously with randomly initialized or newly adapted heads risks representation collapse. Phase 2 (`phase_2/config.py`, `phase_2/train.py`) implements a 50-epoch DistributedDataParallel (DDP) curriculum across 2× NVIDIA RTX A5000 (24 GB VRAM each):

| Stage | Epochs | Unfrozen Components | Caption Loss | Batch/GPU × Grad Accum (2 GPUs) | Effective Batch |
|---|---|---|---|---|---|
| **Stage 1** | 0–4 | `DetrNarHead` + `linear_proj` + `bart_adapter` | Disabled | `20 × 2` | `80` |
| **Stage 2** | 5–9 | + Last stage of DaViT vision tower (`lr = 1e-6`) | Disabled | `10 × 4` | `80` |
| **Stage 3** | 10–14 | + Top 2 BART decoder layers (`lr = 5e-6`) | **Enabled** | `6 × 7` | `84` |
| **Stage 4** | 15–49 | + Top 4 BART decoder layers + `lm_head` | **Enabled** | `4 × 10` | `80` |

### 3.3 Engineering Safeguards Under 24 GB VRAM Constraints
- **Gradient Variance Conservation:** As deeper backbone layers are unfrozen, per-GPU micro-batch size steps down (`20 → 10 → 6 → 4`) while gradient accumulation scales inversely (`2 → 4 → 7 → 10`), maintaining a near-constant effective batch size (`~80`) across all stages.
- **Activation Graph Isolation:** In `FlorenceModel.forward`, `forward_caption` receives `pixel_values.detach()` so DaViT activations are never stored twice during joint training; gradient checkpointing (`use_reentrant=False`) is enabled on DaViT and unfrozen BART decoder layers.
- **Schedule-Aware & Quality-Masked Data Mixture:** Caption loss (`labels`) is automatically masked to `-100` for grounding-focused datasets with noisy pseudo-captions (Visual Genome and optional custom JSONL shards), ensuring BART only learns text generation from high-quality human captions (`CAPTION_LOSS_SOURCES = {"coco", "flickr", "nocaps", "textcaps"}`). Datasets lacking bounding boxes (Flickr30k) are skipped in grounding-only stages (`SKIP_FLICKR_NO_CAPTION = True`) and reintroduced once captioning activates at Stage 3.
- **Best-Checkpoint Selection:** Early stopping and best checkpoint saving (`best_phase2.pth`) monitor validation mAP directly to prevent captioning gradients from eroding localization precision.

---

## 4. Datasets & Experimental Setup

| Dataset | Role | Scale / Sampling Strategy |
|---|---|---|
| **COCO 2017** | Grounding + Captioning | Train: `118,287` images (`591,753` captions), sampled up to `12,000`/epoch; Val: `5,000` images (`36,781` boxes across 80 categories) |
| **Visual Genome** | Dense Grounding | `108,077` images (`3,802,374` object instances), grouped by image ID to mirror COCO multi-object density (`12,000`/epoch) |
| **Flickr30k** | Captioning | `31,783` images (`158,915` captions), skipped in Phase 1 & Phase 2 Stages 1–2 (`12,000`/epoch from Stage 3) |
| **TextCaps** | OCR-Aware Captioning | `21,953` train samples via HuggingFace (`lmms-lab/TextCaps`, up to `10,000`/epoch in Phase 2) |
| **NoCaps** | Novel-Object Captioning | `4,500` validation images via HuggingFace (`lmms-lab/nocaps`, up to `5,000` in Phase 2 cache) |

*(The pipeline also supports epoch-sharded optional external JSONL grounding datasets via `ADDITIONAL_DATA_ROOT`.)*

---

## 5. Experimental Results

### 5.1 Training Dynamics & Ablation

![Loss Convergence Curves](../assets/figures/loss_total.png)  
*Figure 5: Total loss trajectories across standard Phase 1, Linear-Projection-Only ablation, and Phase 2 joint training (spike at Epoch 10 marks the activation of BART autoregressive captioning loss).*

![Validation mAP Progression](../assets/figures/cur_map.png)  
*Figure 6: COCO validation mAP progression across configurations. Phase 2 builds directly upon Phase 1 priors and reaches 35.17 mAP at Epoch 38.*

| Run | Epochs | Initial Avg Loss | Final Avg Loss | Peak Val mAP | AP50 (at peak / max) | AR100 | Peak / Final Val CIDEr |
|---|---|---|---|---|---|---|---|
| **Phase 1 (Standard)** (`phase_1/phase1_log.csv`) | 50 | `5.3129` | `3.1254` | `26.83` (Ep 43) | `46.89` (peak `47.37` Ep 45) | `44.75` (max `45.73` Ep 45) | — |
| **Phase 1 (Linear-Proj Only)** (`phase_1/linearProj_only/linear_epoch_log.csv`) | 50 | `5.5784` | `3.0846` | `27.08` (Ep 46) | `47.81` | — | — |
| **Phase 2 (Joint DDP)** (`phase_2/phase2_log.csv`) | 50 | `3.0662` (det) | `3.6177` (`1.3845` cap + `2.2332` det) | **`35.17`** (Ep 38) | **`56.35`** (Ep 38) | **`53.86`** (Ep 38) | `110.32` (Ep 7) / `106.96` (Ep 49) |

> **CSV Schema Note for Reproducibility:** In `phase_2/phase2_log.csv`, the header labels columns 2–4 as `stage,avg_det,avg_cap`, whereas `EpochCSVLogger` (`phase_2/train.py`) writes `avg_loss, avg_cap, avg_det` in those positions (e.g., Epoch 0: `3.0662, 0.0000, 3.0662`; Epoch 10: `5.1037, 2.5216, 2.5821`). The raw CSV is preserved verbatim for transparency.

### 5.2 Standardized Multi-Benchmark Evaluation

To ensure an apples-to-apples comparison, both our final Phase 2 model (`best_phase2.pth`) and the unmodified `microsoft/Florence-2-base` zero-shot baseline (`phase_2/zero_shot_eval.py`) were evaluated under identical local evaluation protocols (`phase_2/final_evaluation.py`):

| Dataset | Task | Metric | Florence-2-base (Local Zero-Shot) | Phase 2 DETR NAR (Ours) | Delta |
|---|---|---|---|---|---|
| **COCO 2017** | Grounding / Detection | mAP | `29.7` | **`33.9`** | **`+4.2`** |
| **COCO 2017** | Captioning | CIDEr | **`134.3`** | `104.4` | `-29.9` |
| **Flickr30k** | Captioning | CIDEr | `78.5` | **`79.3`** | **`+0.8`** |
| **TextCaps** | Captioning | CIDEr | `70.1` | **`75.0`** | **`+4.9`** |
| **NoCaps** | Captioning | CIDEr | **`118.7`** | `100.6` | `-18.1` |

*(During validation sweeps, Phase 2 reached a peak COCO validation mAP of **35.17** at Epoch 38, exceeding the `34.7` zero-shot detection score reported in the Florence-2 paper.)*

### 5.3 Inference Latency Benchmark (Single-Pass NAR vs. Autoregressive)

Evaluated on full **COCO 2017 val (`4,952` images)** using `phase_2/benchmark.py` on a single **NVIDIA RTX A5000 (23.7 GB VRAM, BF16 autocast, `num_beams=5` for captioning)** on the Phase 2 Epoch 24 checkpoint (`phase2_florence_detr_ep024_step37125.pt`):

| Mode | Avg Latency / Image | Median | Fastest | Throughput |
|---|---|---|---|---|
| **Grounding (NAR DETR Head)** | **`26.17 ± 6.09 ms`** | `26.04 ms` | `24.74 ms` | **~38.2 FPS** |
| **Captioning (AR BART Decoder)** | `104.45 ± 10.45 ms` | `102.83 ms` | `80.66 ms` | ~9.6 FPS |

*(A Phase 1 Epoch 49 checkpoint measured `26.06 ± 4.93 ms` average grounding latency on the same hardware, confirming deterministic, image-density-independent ~26 ms runtime from the fixed parallel decoder architecture.)*

---

## 6. Qualitative Analysis

![Qualitative Inference Example on COCO 177015](../assets/figures/example_177015_pred.png)  
*Figure 7: Single-pass inference on COCO 2017 validation image `000000177015` showing dense parallel bounding box predictions overlapping accurately across subjects.*

- **Generated Caption:** *"A man sitting on a couch with a cat on his lap using a laptop."*
- **Ground-Truth References (COCO):** *"A man using his laptop computer while a cat sits on his lap."* / *"A man sitting in a chair with a cat and a laptop."*

| Object Instance | IoU vs. Ground Truth | DETR Confidence |
|---|---|---|
| Person | `0.9870` | `0.98` |
| Cat | `0.9910` | `0.96` |
| Laptop | `0.9871` | `0.94` |
| Couch (Main) | `0.9898` | `0.91` |
| Refrigerator | `0.9827` | `0.85` |
| Couch (Edge) | `0.9720` | `0.72` |

---

## 7. Discussion: The "Alignment Tax" & Future Work

### 7.1 Multi-Modal Representation Trade-Off
While progressive unfreezing prevented catastrophic collapse and improved COCO detection (`+4.2 mAP`), TextCaps (`+4.9 CIDEr`), and Flickr30k (`+0.8 CIDEr`), we observed a measurable regression on broad open-domain captioning benchmarks (COCO CIDEr `-29.9`, NoCaps `-18.1`). Because bounding box regression produces dense, high-variance geometric gradients through the unfrozen DaViT stage and shared projection space, the visual representations shift toward spatial boundaries at the expense of fine-grained open-vocabulary captioning priors—an instance of the multi-task **alignment tax**.

### 7.2 Future Directions
1. **PEFT / Task-Specific LoRA Branches:** Isolate spatial adaptation gradients into low-rank adapters for grounding while keeping a frozen or separate LoRA pathway for language generation.
2. **Dynamic Loss Balancing (GradNorm / Uncertainty Weighting):** Automatically balance gradient norms between $L_{\text{det}}$ and $L_{\text{cap}}$ instead of static `1.0 : 1.0` weighting.
3. **Logit-Level KL Knowledge Distillation:** Regularize the fine-tuned BART decoder against a frozen `Florence-2-base` teacher during Stage 3–4 unfreezing to preserve zero-shot captioning vocabulary on NoCaps.
4. **Scaled Multi-Modal Data Mixtures:** Increase diverse image-text pretraining volume alongside detection shards to counteract vocabulary contraction.

---

## 8. References

1. Xiao et al., *Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks*, CVPR 2024.
2. Ding et al., *DaViT: Dual Attention Vision Transformers*, ECCV 2022.
3. Carion et al., *End-to-End Object Detection with Transformers (DETR)*, ECCV 2020.
4. Li et al., *DN-DETR: Accelerate DETR Training by Introduce Query DeNoising*, CVPR 2022.
5. Lin et al., *Focal Loss for Dense Object Detection*, ICCV 2017.
6. Rezatofighi et al., *Generalized Intersection over Union (GIoU)*, CVPR 2019.
7. Liu et al., *Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection*, ECCV 2024.
8. Lin et al., *Microsoft COCO: Common Objects in Context*, ECCV 2014.
9. Plummer et al., *Flickr30k Entities*, IJCV 2017; Krishna et al., *Visual Genome*, IJCV 2017; Sidorov et al., *TextCaps*, ECCV 2020; Agrawal et al., *NoCaps*, ICCV 2019.
