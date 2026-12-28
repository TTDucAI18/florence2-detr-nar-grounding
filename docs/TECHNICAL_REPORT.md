# Class-Agnostic Non-Autoregressive Object Localization via Dual-Head Adaptation on Florence-2

**Author:** Truong Trong Duc ([GitHub](https://github.com/TTDucAI18))  
**Date:** 2026  
**Codebase:** `TTDucAI18/florence2-detr-nar-grounding`  
**IEEE Manuscript Bundle:** [`paper_ieee/`](../paper_ieee/) (`main.tex`, `main.pdf`, `SUBMISSION_CHECKLIST.md`)

---

## Abstract

Unified generative Vision-Language Models (VLMs) such as **Florence-2** achieve strong zero-shot generalization across captioning, detection, and grounding by casting spatial coordinates into discrete location tokens (e.g., `<loc_x1><loc_y1><loc_x2><loc_y2>`). However, autoregressive (AR) token-by-token coordinate generation introduces $\mathcal{O}(K)$ linear latency scaling in multi-object scenes and weakens 2D geometric priors when visual tokens are flattened for causal decoding.

This technical report documents the design, stabilization, and empirical validation of **Class-Agnostic Non-Autoregressive (NAR) Object Localization** via a dual-head multi-task adaptation on `microsoft/Florence-2-base`. We attach a visual-only, 4-layer **Denoising DETR head (`DetrNarHead`, `NUM_CLASSES = 2`)** directly onto unpooled DaViT visual tokens (`forward_features_unpool`) while preserving the autoregressive BART decoder for scene captioning:
- **Phase 1 (Frozen Backbone, ~2.9% trainable parameters)** establishes 2D spatial priors via `PositionEmbeddingSine2D`, Sigmoid Focal Loss ($\alpha=0.75, \gamma=2.0$), and DN-DETR denoising queries, reaching **26.83 mAP** (`47.37` peak AP50) on COCO 2017 validation (`27.08` mAP in the Linear-Projection-Only variant).
- **Phase 2 (4-Stage Progressive Multi-Modal Unfreezing under DDP)** jointly optimizes parallel bounding-box regression ($\alpha=0.25$) and AR BART captioning on 2× NVIDIA RTX A5000 (24 GB) GPUs with differential learning rates and constant-effective-batch gradient scaling (`eff_bs ≈ 80`), peaking at **35.17 validation mAP** (`56.35` AP50, `53.86` AR100) while maintaining competitive captioning on **TextCaps (`70.1 → 75.0` CIDEr, `+4.9`)** and **Flickr30k (`78.5 → 79.3` CIDEr, `+0.8`)**.
- **Same-GPU Object-Density-Stratified Latency (Gap #1):** On a single NVIDIA Tesla T4 (`FP16`, `sdpa`, `batch_size=1`, all `4,952` COCO `val2017` images), NAR DETR runs in **57.54 ms/image (`17.38 FPS`, slope `0.004 ms/object`)** regardless of object count (`1–5`, `6–15`, `>15`), whereas AR Florence-2 `<OD>` scales linearly at `26.71–28.20 ms/object` (`400.91 ms` greedy `beam=1`, `680.79 ms` `beam=3` stratified), delivering **`6.97×` overall** and **`13.67×` (`16.27×` vs. `beam=3`) speedup** in dense scenes (`>15` objects).
- **Unified Native-Pixel Class-Agnostic Evaluation (Gap #2):** Evaluated under identical native COCO pixel coordinates (`id=0`, zero box filtering), Phase 2 NAR (`best_phase2.pth`) achieves **`33.55` mAP (`54.12` AP50)** vs. **`21.95` mAP (`32.74` AP50)** for greedy AR Florence-2 `<OD>` (`+11.61` mAP) and `17.64` mAP for 3-beam AR. We reconcile earlier 80-class reference numbers by showing that fuzzy category matching drops **`40.0%` (`20,606 / 51,476`)** of unmatched AR `<OD>` predictions.
- **Controlled Ablations (Gap #5):** Three controlled ablation suites verify (1) recovery from *All-Background Collapse* (`Vanilla CE 3.39 → +Focal 18.14 → +DN-DETR 20.23` mAP), (2) the necessity of `PositionEmbeddingSine2D` (`6.98 → 20.23` mAP, `+13.26`), and (3) improved FP16 gradient stability and early-epoch throughput under 4-stage progressive unfreezing vs. Epoch-0 full unfreezing.

---

## 1. Motivation & Problem Formulation

### 1.1 The Autoregressive Bottleneck in Generative VLMs
In Florence-2, an input image $I \in \mathbb{R}^{H \times W \times 3}$ and task prompt $T$ are processed by a DaViT vision tower and a BART-style encoder-decoder that emits text and quantized spatial coordinates (`1,000` location bins) sequentially:

$$\mathcal{L}_{\text{AR}} = -\sum_{i=1}^{|y|} \log P_{\theta}(y_i \mid y_{<i}, V', T_{\text{prompt}})$$

When an image contains $K$ objects, sequential decoding requires generating at least $4K$ location tokens plus labels and delimiters. Latency scales linearly with object density ($\mathcal{O}(K)$), and flattening spatial features into 1D token sequences weakens explicit 2D spatial geometry.

### 1.2 Class-Agnostic Parallel Set-Prediction Formulation (Gap #2 Framing)
Rather than replacing the VLM or building a text-conditioned open-vocabulary detector, we frame our adaptation as **Class-Agnostic Non-Autoregressive Object Localization** within a **Dual-Head Multi-Task VLM** (`NUM_CLASSES = 2`, foreground `0` vs. background `1`):
1. **Semantic Spatial Memory:** DaViT extracts unpooled visual features $V = \text{DaViT}_{\text{unpool}}(I) \in \mathbb{R}^{B \times N_v \times D_v}$, projected to $d=256$ and augmented with absolute 2D sinusoidal positional embeddings $P \in \mathbb{R}^{1 \times N_v \times d}$.
2. **Parallel Visual-Only Decoding:** A 4-layer Transformer decoder (`DetrNarHead`) maps $N = 100$ learnable object queries $Q \in \mathbb{R}^{N \times d}$ and memory $M$ in a single forward pass to $N$ predictions $\{(\hat{p}_k, \hat{b}_k)\}_{k=1}^{N}$, where $\hat{p}_k \in \mathbb{R}^{2}$ denotes foreground/background logits and $\hat{b}_k = (c_x, c_y, w, h) \in [0, 1]^4$ denotes sigmoid-normalized box coordinates.
3. **Bipartite Supervision:** The Hungarian algorithm finds the minimum-cost permutation $\hat{\sigma} \in \mathfrak{S}_N$:

$$\hat{\sigma} = \arg\min_{\sigma \in \mathfrak{S}_N} \sum_{i=1}^{M} \mathcal{L}_{\text{match}}\!\left(y_i, \hat{y}_{\sigma(i)}\right)$$

eliminating anchors and Non-Maximum Suppression (NMS), while the BART decoder remains dedicated to autoregressive image captioning.

---

## 2. System Architecture

![Florence-2 Base Architecture](../assets/figures/florence_architecture.png)  
*Figure 1: Baseline `microsoft/Florence-2-base` unified seq2seq architecture combining DaViT visual embeddings with a BART multi-modality encoder-decoder.*

![Grounding Pipeline with DETR NAR Head](../assets/figures/pipeline_grounding.png)  
*Figure 2: Parallel Non-Autoregressive (NAR) localization pipeline featuring 2D sinusoidal positional embeddings, 4-layer DETR decoder, Hungarian matching, and isolated DN-DETR denoising queries.*

![Phase 1 Architecture Overview](../assets/figures/phase1_architecture.png)  
*Figure 3: Dual-head integration of `linear_proj` + visual-only `DetrNarHead` onto the DaViT vision tower alongside the autoregressive BART language branch.*

![Captioning Pipeline in Phase 2](../assets/figures/pipeline_captioning.png)  
*Figure 4: Joint Phase 2 captioning branch (`pixel_values.detach()`) decoupling BART decoder gradients from DaViT localization activation graphs.*

### 2.1 Key Architectural Components (`phase_2/model.py`)

| Component | Module | Specification |
|---|---|---|
| Vision Backbone | `DaViT` (`forward_features_unpool`) | Multi-scale spatial-channel vision transformer from `microsoft/Florence-2-base` |
| Spatial Prior | `PositionEmbeddingSine2D` | 2D sinusoidal embeddings (`num_pos_feats = 128`, `temperature = 10000`), supports square & non-square grids |
| Visual Bottleneck | `linear_proj` | `Linear(dv, 256) + LayerNorm(256)` with Xavier uniform initialization |
| NAR Localization Head | `DetrNarHead` | 4-layer `TransformerDecoder` (`d_model = 256`, `nhead = 8`, `ffn = 1024`, `GELU`, `dropout = 0.1`), `100` queries, `NUM_CLASSES = 2` |
| Denoising Branch | `DN-DETR` (`_prepare_dn`, `_dn_loss`) | `dn_number = 5` denoising groups/image, `dn_noise_scale = 0.4`, `dn_label_noise = 0.2`, leakage-blocking boolean `attn_mask` |
| Caption Bridge | `bart_adapter` | `Linear(256, d_text) + LayerNorm(d_text)` over pooled visual tokens |

### 2.2 Resolving All-Background Collapse (`focal_alpha = 0.75` vs. `0.25`)
Early DETR prototypes suffer from **All-Background Collapse** (with 100 queries and only a handful of ground-truth boxes per image, standard cross-entropy pushes all queries to predict background) and unstable Hungarian assignments across early epochs. We resolve both issues through:
1. **Sigmoid Focal Loss & Aligned Matching Cost (`2.0 * L_cls + 5.0 * L_L1 + 2.0 * L_GIoU`):**
   - **Cold-start training (`phase_1/migration/model.py`, `phase_1/linearProj_only/model.py`, and Gap #5 Ablation Suites 1–2):** Uses **`focal_alpha = 0.75`**, `gamma = 2.0` (3:1 foreground-to-background weighting) to overcome severe foreground sparsity when initializing `DetrNarHead` from scratch.
   - **Warm-started Phase 2 & Ablation Suite 3 (`phase_2/model.py` default & `best_phase2.pth`):** Uses **`focal_alpha = 0.25`**, `gamma = 2.0` once spatial priors are already established.
2. **Denoising Queries (DN-DETR):** Perturbed GT boxes and labels are projected via `dn_query_proj + label_enc` and decoded under a strict boolean `attn_mask` preventing leakage into matching queries.
3. **Caption-Only Batch Guard:** In `_hungarian_loss`, images with `0` valid bounding boxes (e.g., Flickr30k) are skipped from detection loss so they never suppress foreground confidence.

---

## 3. Two-Phase Curriculum & Optimization Engineering

### 3.1 Phase 1: Frozen-Backbone Spatial Alignment
- **Trainable Scope:** Only `linear_proj`, `bart_adapter`, and `DetrNarHead` (~6.8M / 238M parameters, **2.9%**); DaViT and BART remain frozen (`requires_grad=False`).
- **Training Setup:** 50 epochs (`phase_1/migration/`), mixed precision BF16, AdamW with cosine LR schedule (`LR_DETR = 1e-4`, `LR_LINEAR = 5e-5`), effective batch size `32`.
- **Linear-Projection-Only Variant (`phase_1/linearProj_only/`):** Trains `linear_proj + DetrNarHead` (`LR_LINEAR = 5e-4`, `LR_DETR = 1e-4`) to verify that a single linear bottleneck suffices to expose DaViT spatial features.

### 3.2 Phase 2: 4-Stage Progressive Multi-Modal Unfreezing
Phase 2 (`phase_2/config.py`, `phase_2/train.py`) implements a 50-epoch DistributedDataParallel (DDP) curriculum across 2× NVIDIA RTX A5000 (24 GB VRAM each):

| Stage | Epochs | Unfrozen Components | Caption Loss | Batch/GPU × Grad Accum (2 GPUs) | Effective Batch |
|---|---|---|---|---|---|
| **Stage 1** | 0–4 | `DetrNarHead` + `linear_proj` + `bart_adapter` | Disabled | `20 × 2` | `80` |
| **Stage 2** | 5–9 | + Last stage of DaViT vision tower (`lr = 1e-6`) | Disabled | `10 × 4` | `80` |
| **Stage 3** | 10–14 | + Top 2 BART decoder layers (`lr = 5e-6`) | **Enabled** | `6 × 7` | `84` |
| **Stage 4** | 15–49 | + Top 4 BART decoder layers + `lm_head` | **Enabled** | `4 × 10` | `80` |

### 3.3 Engineering Safeguards Under 24 GB VRAM Constraints
- **Gradient Variance Conservation:** Micro-batch size steps down (`20 → 10 → 6 → 4`) as gradient accumulation scales up (`2 → 4 → 7 → 10`), keeping effective batch size near `80`.
- **Activation Graph Isolation:** `FlorenceModel.forward` passes `pixel_values.detach()` to `forward_caption`; gradient checkpointing (`use_reentrant=False`) is enabled on DaViT and unfrozen BART layers.
- **Schedule-Aware & Quality-Masked Mixture:** Caption loss is masked (`-100`) on noisy pseudo-captions (Visual Genome), leaving human captions active via `CAPTION_LOSS_SOURCES = {"coco", "flickr", "nocaps", "textcaps"}`.

---

## 4. Datasets & Experimental Setup

| Dataset | Role | Scale / Sampling Strategy |
|---|---|---|
| **COCO 2017** | Localization + Captioning | Train: `118,287` images (`591,753` captions), up to `12,000`/epoch; Val: `4,952` images with $\ge 1$ non-crowd box (`5,000` total val images) |
| **Visual Genome** | Dense Localization | `108,077` images (`3,802,374` instances), up to `12,000`/epoch |
| **Flickr30k** | Captioning | `31,783` images (`158,915` captions), active from Phase 2 Stage 3 (`12,000`/epoch) |
| **TextCaps** | OCR-Aware Captioning | `21,953` train samples (`lmms-lab/TextCaps`, up to `10,000`/epoch in Phase 2) |
| **NoCaps** | Novel-Object Captioning | `4,500` validation images (`lmms-lab/nocaps`, up to `5,000` in Phase 2 cache) |

---

## 5. Experimental Results

### 5.1 Two-Phase Training Dynamics

![Loss Convergence Curves](../assets/figures/loss_total.png)  
*Figure 5: Total loss trajectories across Phase 1, Linear-Projection-Only, and Phase 2 joint DDP (Epoch 10 jump marks BART captioning activation).*

![Validation mAP Progression](../assets/figures/cur_map.png)  
*Figure 6: COCO validation mAP progression across configurations. Phase 2 peaks at 35.17 mAP (Epoch 38).*

| Run | Epochs | Initial Avg Loss | Final Avg Loss | Peak Val mAP | AP50 | AR100 | Peak / Final Val CIDEr |
|---|---|---|---|---|---|---|---|
| **Phase 1 (Standard)** (`phase1_log.csv`) | 50 | `5.3129` | `3.1254` | `26.83` (Ep 43) | `46.89` (max `47.37` Ep 45) | `44.75` (max `45.73` Ep 45) | — |
| **Phase 1 (Linear-Proj Only)** (`linear_epoch_log.csv`) | 50 | `5.5784` | `3.0846` | `27.08` (Ep 46) | `47.81` | — | — |
| **Phase 2 (Joint DDP)** (`phase2_log.csv`) | 50 | `3.0662` (det) | `3.6177` (`1.3845` cap + `2.2332` det) | **`35.17`** (Ep 38) | **`56.35`** (Ep 38) | **`53.86`** (Ep 38) | `110.32` (Ep 7) / `106.96` (Ep 49) |

> **CSV Schema Note (`phase_2/phase2_log.csv`):** Header columns 2–4 read `stage,avg_det,avg_cap`, whereas `EpochCSVLogger` (`phase_2/train.py`) writes `avg_loss, avg_cap, avg_det` in those positions.

### 5.2 Object-Density-Stratified Inference Latency (Gap #1)

Measured sequentially on the **same single GPU (`NVIDIA Tesla T4`, `14.56 GB` VRAM, `PyTorch 2.14.1+cu130`, `CUDA 13.0`, `FP16`, `attn_implementation="sdpa"`, `batch_size=1`, `10` warmup images, `torch.cuda.synchronize()`)** across all `4,952` non-empty COCO `val2017` images (`docs/results/density_benchmark_results.json`):

![Latency Across Density Strata](../assets/figures/latency_vs_density_strata.png)  
*Figure 7: Single-image model latency across low (`1–5`), medium (`6–15`), and high (`>15`) object-density strata on Tesla T4.*

![Latency Scaling Scatter](../assets/figures/latency_scaling_scatter.png)  
*Figure 8: (a) Latency vs. ground-truth object count $K$ demonstrating $\mathcal{O}(1)$ NAR (`slope = 0.004 ms/obj`, $r=0.029$) vs. $\mathcal{O}(K)$ AR (`slope = 26.71–28.20 ms/obj`, $r \approx 0.60$). (b) AR generated token count grows at `4.09 tokens/obj` vs. fixed `Q = 100` NAR queries.*

| Density Stratum ($n$) | Model | Model Mean $\pm$ Std (ms) | Median / P95 (ms) | E2E Mean (ms) | Throughput (FPS) | NAR Speedup (Model / E2E) |
|---|---|---|---|---|---|---|
| **1–5 objs** (`2,769`) | AR `<OD>` (`beam=3`)$^\dagger$ | `299.27 ± 166.75` | `271.56 / 626.99` | `299.86` | `3.34` | `5.21×` / `5.19×` |
| **1–5 objs** (`2,769`) | AR `<OD>` (`beam=1`) | `254.52 ± 152.50` | `216.89 / 515.82` | `255.12` | `3.93` | `4.42×` / `4.41×` |
| **1–5 objs** (`2,769`) | **NAR DETR (Ours)** | **`57.53 ± 0.98`** | **`57.49 / 58.99`** | **`57.81`** | **`17.38`** | — |
| **6–15 objs** (`1,541`) | AR `<OD>` (`beam=3`)$^\dagger$ | `592.14 ± 317.96` | `519.63 / 1140.33` | `592.94` | `1.69` | `10.28×` / `10.24×` |
| **6–15 objs** (`1,541`) | AR `<OD>` (`beam=1`) | `502.92 ± 325.80` | `441.88 / 967.39` | `503.75` | `1.99` | `8.74×` / `8.71×` |
| **6–15 objs** (`1,541`) | **NAR DETR (Ours)** | **`57.53 ± 0.98`** | **`57.53 / 58.97`** | **`57.81`** | **`17.38`** | — |
| **>15 objs** (`642`) | AR `<OD>` (`beam=3`)$^\dagger$ | `937.11 ± 476.72` | `855.16 / 1834.68` | `938.04` | `1.07` | `16.27×` / `16.21×` |
| **>15 objs** (`642`) | AR `<OD>` (`beam=1`) | `787.42 ± 387.69` | `712.11 / 1517.48` | `788.40` | `1.27` | `13.67×` / `13.62×` |
| **>15 objs** (`642`) | **NAR DETR (Ours)** | **`57.60 ± 0.90`** | **`57.62 / 58.97`** | **`57.87`** | **`17.36`** | — |
| **Overall** (`4,952`) | AR `<OD>` (`beam=3`)$^\dagger$ | `680.79 ± 462.36` | `581.12 / 1544.14` | `681.60` | `1.47` | `11.82×` / `11.78×` |
| **Overall** (`4,952`) | AR `<OD>` (`beam=1`) | `400.91 ± 316.40` | `307.93 / 974.20` | `401.62` | `2.49` | `6.97×` / `6.95×` |
| **Overall** (`4,952`) | **NAR DETR (Ours)** | **`57.54 ± 0.97`** | **`57.52 / 58.99`** | **`57.82`** | **`17.38`** | — |

*$^\dagger$ `beam=3` evaluated on `1,342` stratified images (`350` low, `350` medium, all `642` high).*

*(On the original RTX A5000 training server using `phase_2/benchmark.py` in BF16 on the Ep 24 checkpoint, NAR grounding ran at `26.17 ± 6.09 ms` / ~38.2 FPS vs. `104.45 ± 10.45 ms` for `num_beams=5` BART captioning.)*

### 5.3 Unified Class-Agnostic Evaluation & Protocol Reconciliation (Gap #2)

Earlier scripts (`zero_shot_eval.py` vs. `final_evaluation.py`) were not directly comparable because `zero_shot_eval.py` mapped AR `<OD>` labels to 80 COCO categories via `match_category` (silently dropping unmatched predictions) while `final_evaluation.py` evaluated 1-class class-agnostic DETR predictions on `1000×1000`-rescaled boxes (`33.9` vs. `29.7`). Running both models under the **identical native-pixel (`orig_w, orig_h`) 1-class class-agnostic protocol** on all `4,952` COCO `val2017` images (`docs/results/density_benchmark_results.json`) resolves this discrepancy cleanly:

| Benchmark / Protocol | Metric | Florence-2-base (Zero-Shot) | Phase 2 DETR NAR (`best_phase2.pth`) | Delta |
|---|---|---|---|---|
| **COCO `val2017` (Unified 1-cls, native px)** | **mAP / AP50 / AP75** | `21.95 / 32.74 / 23.40` (`beam=1`) | **`33.55 / 54.12 / 34.73`** | **`+11.61 / +21.38 / +11.33`** |
| **COCO `val2017` (Unified 1-cls, native px)** | **AP$_S$ / AP$_M$ / AP$_L$ / AR100** | `9.03 / 24.71 / 43.64 / 49.20` | **`10.60 / 38.43 / 66.29 / 52.22`** | **`+1.57 / +13.72 / +22.65 / +3.02`** |
| **COCO `val2017` (`beam=3`, 1,342 stratified)** | 1-cls mAP / AP50 | `17.64 / 27.99` | — | — |
| **COCO `val2017` (80-cls AR ref, native px)** | mAP / AP50 / AR100 | `30.76 / 42.11 / 44.18` (`beam=1`) | — *(drops `20,606/51,476` = **`40.0%`** unmatched `<OD>` boxes)* | — |
| **COCO `val2017` (`1000×1000` NAR ref)** | mAP / AP$_S$ / AP$_M$ / AP$_L$ | — | `33.55 / 1.81 / 14.51 / 54.13` *(distorts area bins only)* | — |
| **COCO `val2017` Captioning** | CIDEr | **`134.3`** | `104.4` | `-29.9` |
| **Flickr30k Captioning** | CIDEr | `78.5` | **`79.3`** | **`+0.8`** |
| **TextCaps Captioning** | CIDEr | `70.1` | **`75.0`** | **`+4.9`** |
| **NoCaps Captioning** | CIDEr | **`118.7`** | `100.6` | `-18.1` |

**Key Reconciliation Findings:**
1. Under naive 80-class evaluation (`match_category`), Florence-2-base `<OD>` drops **`40.03%` (`20,606 / 51,476`)** of its parsed boxes (`beam=1`; `38.14%` or `8,458 / 22,178` for `beam=3`), filtering out noisy/unmapped open-vocabulary phrases and inflating precision (`30.76` vs. `21.95` class-agnostic mAP). When evaluated fairly on all parsed boxes under unified 1-class scoring, Phase 2 NAR outperforms Florence-2 `<OD>` by **`+11.61` mAP**.
2. Rescaling `[0,1]` boxes to `1000×1000` preserves global mAP (`33.55`) and AP50 (`54.12`), but shifts COCO pixel-area thresholds and under-reports `AP_S` (`10.60 → 1.81`).

### 5.4 Controlled Ablation Study (Gap #5)

All ablation results are logged in `docs/results/ablation_results.json` and `docs/results/ablation_*.csv`, with final evaluation on all `4,952` COCO `val2017` images:
- **Suites 1 & 2 (From-Scratch Training):** Executed concurrently on **Kaggle 2× NVIDIA Tesla T4 (`FP16 + GradScaler`)**, `12,000` `train2017` images/epoch $\times$ `24` epochs (`18,000` optimizer steps, `batch_size=16`, `LR_DETR=1e-4`, `LR_LINEAR=5e-4`, **`focal_alpha=0.75`**).
- **Suite 3 (Phase 2 Unfreezing Dynamics):** Initialized from `phase1_florence_detr_ep049_step33340.pt` on **Colab Tesla T4 (`FP16 + GradScaler`)**, `640` `train2017` images/epoch $\times$ `12` epochs (`eff_bs=32`, **`focal_alpha=0.25`**; progressive stages scaled to 3 epochs/stage).

![Ablation Dynamics](../assets/figures/ablation_dynamics.png)  
*Figure 9: Validation mAP and CIDEr trajectories across Suite 1 (All-Background Collapse recovery), Suite 2 (2D positional encoding), and Suite 3 (Epoch-0 vs. 4-stage progressive unfreezing).*

| Suite | Arm / Configuration | Val mAP | AP50 | AP75 | AR100 | FG Mean / Max | Queries $>0.5$ | CIDEr / Stability Notes |
|---|---|---|---|---|---|---|---|---|
| **1: Loss/DN** | `vanilla_ce` (CE, no DN) | `3.39` | `9.05` | `2.15` | `35.87` | `0.071 / 0.334` | `2.55` | Severe All-Background Collapse |
| **1: Loss/DN** | `focal_no_dn` (Focal $\alpha=0.75$) | `18.14` | `35.60` | `16.77` | `35.38` | `0.158 / 0.731` | `11.11` | **`+14.75` mAP** collapse recovery |
| **1: Loss/DN** | **`focal_dn` (+ DN-DETR)** | **`20.23`** | **`39.28`** | **`19.08`** | **`36.96`** | `0.156 / 0.754` | `11.03` | **`+2.09` mAP / `+3.68` AP50** over Focal |
| **2: PosEmb** | `no_pos_embed` (Focal+DN) | `6.98` | `15.78` | `5.58` | `24.03` | `0.169 / 0.636` | `10.01` | Weak spatial regression |
| **2: PosEmb** | **`with_pos_embed` (`Sine2D`)** | **`20.23`** | **`39.28`** | **`19.08`** | **`36.96`** | `0.156 / 0.754` | `11.03` | **`+13.26` mAP (`2.9×`)** |
| **3: Unfreeze** | `epoch0_unfreeze` (all Ep 0) | **`23.49`** | **`42.27`** | **`23.15`** | **`43.99`** | `0.102 / 0.582` | `0.93` | `102.62` CIDEr; `2` Ep-0 FP16 overflows; Ep-5 DaViT grad spike `49.44` |
| **3: Unfreeze** | **`progressive_unfreeze`** | `23.29` | `42.07` | `23.03` | `42.42` | `0.096 / 0.608` | `1.03` | **`104.02` CIDEr** (`+1.40`); `0` overflows; peak DaViT grad `40.61`; `~2.6×` faster early epochs (`126–191s` vs. `337–350s`) |

---

## 6. Qualitative Analysis

![Qualitative Inference Example on COCO 177015](../assets/figures/example_177015_pred.png)  
*Figure 10: Single-pass inference on COCO 2017 validation image `000000177015` showing dense parallel bounding box predictions overlapping accurately across subjects.*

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
While progressive unfreezing prevented collapse and improved COCO localization (`33.55` vs. `21.95` unified class-agnostic mAP), TextCaps (`+4.9` CIDEr), and Flickr30k (`+0.8` CIDEr), we observed a measurable regression on open-domain captioning (COCO CIDEr `134.3 → 104.4`, NoCaps `118.7 → 100.6`). Dense bounding-box regression gradients through the unfrozen DaViT stage shift shared visual representations toward geometric boundaries at the expense of open-vocabulary semantics—an instance of the multi-task **alignment tax**.

### 7.2 Future Directions
1. **PEFT / Task-Specific LoRA Branches:** Isolate spatial localization gradients into low-rank adapters while preserving frozen or separate LoRA pathways for caption generation.
2. **Dynamic Loss Balancing (GradNorm / Uncertainty Weighting):** Automatically balance gradient norms between $L_{\text{det}}$ and $L_{\text{cap}}$ instead of static `1.0 : 1.0` weighting.
3. **Logit-Level KL Knowledge Distillation:** Regularize the fine-tuned BART decoder against a frozen `Florence-2-base` teacher during Stage 3–4 unfreezing to preserve zero-shot captioning vocabulary on NoCaps.

---

## 8. References

1. Xiao et al., *Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks*, CVPR 2024.
2. Ding et al., *DaViT: Dual Attention Vision Transformers*, ECCV 2022.
3. Carion et al., *End-to-End Object Detection with Transformers (DETR)*, ECCV 2020.
4. Li et al., *DN-DETR: Accelerate DETR Training by Introducing Query DeNoising*, CVPR 2022.
5. Lin et al., *Focal Loss for Dense Object Detection*, ICCV 2017.
6. Rezatofighi et al., *Generalized Intersection over Union (GIoU)*, CVPR 2019.
7. Liu et al., *Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection*, ECCV 2024.
8. Minderer et al., *Simple Open-Vocabulary Object Detection with Vision Transformers (OWL-ViT)*, ECCV 2022.
9. Chen et al., *Pix2Seq: A Language Modeling Framework for Object Detection*, ICLR 2022.
10. Lin et al., *Microsoft COCO*, ECCV 2014; Plummer et al., *Flickr30k Entities*, ICCV 2015; Krishna et al., *Visual Genome*, IJCV 2017; Sidorov et al., *TextCaps*, ECCV 2020; Agrawal et al., *NoCaps*, ICCV 2019.
