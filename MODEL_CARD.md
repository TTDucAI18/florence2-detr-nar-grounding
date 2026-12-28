---
language:
  - en
license: mit
library_name: transformers
tags:
  - vision-language
  - florence-2
  - detr
  - dn-detr
  - object-localization
  - class-agnostic-detection
  - image-captioning
  - pytorch
datasets:
  - coco
  - flickr30k
  - visual_genome
  - lmms-lab/TextCaps
  - lmms-lab/nocaps
metrics:
  - mAP
  - cider
base_model: microsoft/Florence-2-base
---

# Model Card: Florence-2 + Class-Agnostic Non-Autoregressive DN-DETR Head

## Model Description

This model performs **Class-Agnostic Non-Autoregressive (NAR) Object Localization** via dual-head multi-task adaptation on `microsoft/Florence-2-base` (~238M parameters). It attaches a visual-only 4-layer **Denoising DETR head (`DetrNarHead`, `NUM_CLASSES = 2`)** directly to unpooled DaViT vision tokens (`forward_features_unpool`), replacing token-by-token coordinate generation with constant-time $\mathcal{O}(1)$ single-pass set prediction (`100` object queries) while retaining the autoregressive BART encoder-decoder for scene-level image captioning.

- **Author:** Truong Trong Duc ([`TTDucAI18`](https://github.com/TTDucAI18))
- **Repository:** [`TTDucAI18/florence2-detr-nar-grounding`](https://github.com/TTDucAI18/florence2-detr-nar-grounding)
- **IEEE Manuscript Bundle:** [`paper_ieee/`](paper_ieee/main.pdf)
- **License:** MIT

## Architecture Summary

- **Backbone:** `microsoft/Florence-2-base` (DaViT vision tower + BART encoder-decoder)
- **Spatial Encoding:** `PositionEmbeddingSine2D` (`num_pos_feats=128`, `temperature=10000`)
- **Bottleneck & Adapter:** `Linear(dv, 256) + LayerNorm` (`linear_proj`) and `Linear(256, d_text) + LayerNorm` (`bart_adapter`)
- **Localization Head (`DetrNarHead`):** 4-layer `TransformerDecoder` (`d_model=256`, `nhead=8`, `dim_feedforward=1024`, `GELU`, `dropout=0.1`), 100 learnable queries, class-agnostic 2-class logits (foreground `0` / background `1`), 4-D normalized `(cx, cy, w, h)` box regression
- **Training Stabilization:** Sigmoid Focal Loss (`alpha=0.75, gamma=2.0` during from-scratch Phase 1; `alpha=0.25, gamma=2.0` during warm-started Phase 2), Hungarian bipartite matching (`2.0 * cls + 5.0 * L1 + 2.0 * GIoU`), and DN-DETR denoising queries (`dn_number=5`, `noise_scale=0.4`, `label_noise=0.2`)

## Training Procedure

Trained in two phases on 2× NVIDIA RTX A5000 (24 GB VRAM) using BF16 mixed precision:
1. **Phase 1 (50 epochs, frozen backbone, `focal_alpha=0.75`):** Trained only `linear_proj`, `bart_adapter`, and `DetrNarHead` (~6.8M trainable params, 2.9%) on COCO 2017 + Visual Genome (`26.83` mAP; `27.08` mAP in Linear-Proj-Only).
2. **Phase 2 (50 epochs, DDP, `focal_alpha=0.25`):** 4-stage progressive unfreezing (`Stage 1` Ep 0–4 adapters/DETR → `Stage 2` Ep 5–9 + last DaViT stage → `Stage 3` Ep 10–14 + top-2 BART decoder layers + caption loss ON → `Stage 4` Ep 15–49 + top-4 BART decoder layers + `lm_head`), maintaining an effective batch size of `~80` via dynamic micro-batching and gradient accumulation.

## Evaluation Results

### Unified Native-Pixel Localization & Captioning (`COCO val2017`, `4,952` images)

| Benchmark / Protocol | Metric | Florence-2-base (ZS) | Phase 2 DETR NAR (`best_phase2.pth`) |
|---|---|---|---|
| COCO `val2017` (Unified 1-cls, native px) | mAP / AP50 / AP75 | `21.95 / 32.74 / 23.40` (`beam=1`) | **`33.55 / 54.12 / 34.73`** (**+11.61 mAP**) |
| COCO `val2017` (Unified 1-cls, native px) | AP$_S$ / AP$_M$ / AP$_L$ / AR100 | `9.03 / 24.71 / 43.64 / 49.20` | **`10.60 / 38.43 / 66.29 / 52.22`** |
| COCO `val2017` (80-cls AR ref) | mAP / AP50 | `30.76 / 42.11` *(drops `40.0%` unmatched boxes)* | — |
| COCO `val2017` Captioning | CIDEr | **`134.3`** | `104.4` (`-29.9`) |
| Flickr30k val Captioning | CIDEr | `78.5` | **`79.3`** (**+0.8**) |
| TextCaps val Captioning | CIDEr | `70.1` | **`75.0`** (**+4.9**) |
| NoCaps val Captioning | CIDEr | **`118.7`** | `100.6` (`-18.1`) |

- **Peak Phase 2 Validation Metrics (Epoch 38):** `35.17` mAP | `56.35` AP50 | `53.86` AR100.
- **Same-GPU Object-Density Latency (Tesla T4, `FP16`, `sdpa`, `bs=1`, `4,952` COCO `val2017` images):**
  - NAR DETR (`DetrNarHead`): **`57.54 ± 0.97 ms`** overall (`17.38 FPS`, `slope = 0.004 ms/object`: `57.53 ms` for `1–5`, `57.53 ms` for `6–15`, `57.60 ms` for `>15` objects)
  - AR Florence-2 `<OD>` (`beam=1`): `400.91 ± 316.40 ms` overall (`254.52 ms` $\rightarrow$ `502.92 ms` $\rightarrow$ `787.42 ms`; **NAR `6.97×` overall, `13.67×` at `>15` objects**)
  - AR Florence-2 `<OD>` (`beam=3`, `1,342` stratified): `680.79 ± 462.36 ms` overall (`937.11 ms` at `>15` objects; **NAR `16.27×` at `>15` objects**)
  - *(On RTX A5000 BF16: `26.17 ± 6.09 ms` NAR grounding vs. `104.45 ± 10.45 ms` BART `num_beams=5` captioning.)*

## Limitations & Bias ("Alignment Tax")

1. **Class-Agnostic Localization (`NUM_CLASSES=2`):** `DetrNarHead` outputs class-agnostic foreground localization scores paired with scene-level BART captioning rather than per-box open-vocabulary category labels.
2. **Multi-Task Alignment Tax:** Jointly fine-tuning DaViT with dense bounding-box gradients degrades open-domain captioning (COCO CIDEr `-29.9`, NoCaps `-18.1`) relative to the frozen baseline while improving OCR-focused TextCaps (`+4.9`) and Flickr30k (`+0.8`).

## How to Use

```bash
git clone https://github.com/TTDucAI18/florence2-detr-nar-grounding.git
cd florence2-detr-nar-grounding
pip install -r requirements.txt

python predict.py --image path/to/image.jpg --ckpt ./checkpoints/phase2/best_phase2.pth --output out.jpg
```

## Citation

```bibtex
@misc{truong2026florencedetrnar,
  author       = {Truong, Trong Duc},
  title        = {Class-Agnostic Non-Autoregressive Object Localization via Dual-Head Adaptation on Florence-2},
  year         = {2026},
  howpublished = {\url{https://github.com/TTDucAI18/florence2-detr-nar-grounding}}
}
```
