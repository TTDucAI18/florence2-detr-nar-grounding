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
  - object-detection
  - visual-grounding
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

# Model Card: Florence-2 + Non-Autoregressive DN-DETR Grounding Head

## Model Description

This model extends `microsoft/Florence-2-base` (~238M parameters) by attaching a parallel **Non-Autoregressive (NAR) Denoising DETR head (`DetrNarHead`)** directly to the unpooled DaViT vision tower (`forward_features_unpool`), replacing token-by-token coordinate generation with single-pass set prediction (`100` object queries) while retaining the BART encoder-decoder for autoregressive image captioning.

- **Author:** Truong Trong Duc ([`TTDucAI18`](https://github.com/TTDucAI18))
- **Repository:** [`TTDucAI18/florence2-detr-nar-grounding`](https://github.com/TTDucAI18/florence2-detr-nar-grounding)
- **License:** MIT

## Architecture Summary

- **Backbone:** `microsoft/Florence-2-base` (DaViT vision tower + BART encoder-decoder)
- **Spatial Encoding:** `PositionEmbeddingSine2D` (`num_pos_feats=128`, `temperature=10000`)
- **Bottleneck & Adapter:** `Linear(dv, 256) + LayerNorm` (`linear_proj`) and `Linear(256, d_text) + LayerNorm` (`bart_adapter`)
- **Detection Head (`DetrNarHead`):** 4-layer `TransformerDecoder` (`d_model=256`, `nhead=8`, `dim_feedforward=1024`, `GELU`, `dropout=0.1`), 100 learnable queries, 2-class logits (foreground/background), 4-D normalized `(cx, cy, w, h)` box regression
- **Training Stabilization:** Sigmoid Focal Loss (`alpha=0.25, gamma=2.0`), Hungarian bipartite matching (`2.0 * cls + 5.0 * L1 + 2.0 * GIoU`), and DN-DETR denoising queries (`dn_number=5`, `noise_scale=0.4`, `label_noise=0.2`)

## Training Procedure

Trained in two phases on 2× NVIDIA RTX A5000 (24 GB VRAM) using BF16 mixed precision:
1. **Phase 1 (50 epochs, frozen backbone):** Trained only `linear_proj`, `bart_adapter`, and `DetrNarHead` (~6.8M trainable params, 2.9%) on COCO 2017 + Visual Genome.
2. **Phase 2 (50 epochs, DDP):** 4-stage progressive unfreezing (`Stage 1` Ep 0–4 adapters/DETR → `Stage 2` Ep 5–9 + last DaViT stage → `Stage 3` Ep 10–14 + top-2 BART decoder layers + caption loss ON → `Stage 4` Ep 15–49 + top-4 BART decoder layers + `lm_head`), maintaining an effective batch size of `~80` via dynamic micro-batching and gradient accumulation.

## Evaluation Results

Compared against our locally reproduced `microsoft/Florence-2-base` zero-shot baseline under identical evaluation scripts (`phase_2/final_evaluation.py` & `phase_2/zero_shot_eval.py`):

| Benchmark | Task | Metric | Florence-2-base (Local Zero-Shot) | Phase 2 DETR NAR (Ours) |
|---|---|---|---|---|
| COCO 2017 val | Grounding / Detection | mAP | `29.7` | **`33.9`** (**+4.2**) |
| COCO 2017 val | Captioning | CIDEr | **`134.3`** | `104.4` |
| Flickr30k val | Captioning | CIDEr | `78.5` | **`79.3`** (**+0.8**) |
| TextCaps val | Captioning | CIDEr | `70.1` | **`75.0`** (**+4.9**) |
| NoCaps val | Captioning | CIDEr | **`118.7`** | `100.6` |

- **Peak Phase 2 Validation Metrics (Epoch 38):** `35.17` mAP | `56.35` AP50 | `53.86` AR100.
- **Inference Latency (RTX A5000, COCO 2017 val, 4,952 images):**
  - NAR DETR Grounding: **`26.17 ± 6.09 ms`** avg (`26.04 ms` median, ~38.2 FPS)
  - AR BART Captioning (`num_beams=5`): `104.45 ± 10.45 ms` avg (`102.83 ms` median)

## Limitations & Bias ("Alignment Tax")

Jointly fine-tuning the shared DaViT visual space with dense spatial bounding-box gradients induces an *alignment tax* on open-domain generative captioning (observed as drops on COCO CIDEr and zero-shot NoCaps CIDEr compared to the frozen baseline). Additionally, the current `DetrNarHead` predicts class-agnostic foreground localization confidence (`NUM_CLASSES=2`) paired with scene-level captioning rather than per-box open-vocabulary class labels.

## How to Use

```bash
git clone https://github.com/TTDucAI18/florence2-detr-nar-grounding.git
cd florence2-detr-nar-grounding
pip install -r requirements.txt

# Place your trained checkpoint at ./checkpoints/phase2/best_phase2.pth
python predict.py --image path/to/image.jpg --ckpt ./checkpoints/phase2/best_phase2.pth --output out.jpg
```

## Citation

```bibtex
@misc{truong2026florencedetrnar,
  author       = {Truong, Trong Duc},
  title        = {Accelerating Vision-Language Grounding: Integrating a Non-Autoregressive DETR Head into Florence-2},
  year         = {2026},
  howpublished = {\url{https://github.com/TTDucAI18/florence2-detr-nar-grounding}}
}
```
