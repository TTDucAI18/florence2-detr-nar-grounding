"""
Florence-2 DETR NAR — Unified Inference CLI
===========================================
Run single-pass Non-Autoregressive (NAR) object grounding and optional
autoregressive captioning on any input image.

Example:
    python predict.py --image sample.jpg --ckpt checkpoints/phase2/best_phase2.pth --output out.jpg
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

# Ensure phase_2 modules are importable when invoked from repo root
_PHASE2_DIR = Path(__file__).resolve().parent / "phase_2"
if str(_PHASE2_DIR) not in sys.path:
    sys.path.insert(0, str(_PHASE2_DIR))


_BOX_PALETTE = [
    (16, 185, 129),   # emerald
    (59, 130, 246),   # blue
    (245, 158, 11),   # amber
    (236, 72, 153),   # pink
    (139, 92, 246),   # violet
    (6, 182, 212),    # cyan
]


def _load_font(size: int = 14) -> ImageFont.ImageFont:
    """Load a crisp TrueType font if available, else fall back to default."""
    for candidate in ("arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def resolve_device(device: Optional[str] = None) -> str:
    """Resolve inference device string."""
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_florence_nar_model(
    ckpt_path: str,
    device: Optional[str] = None,
    model_id: Optional[str] = None,
) -> Tuple[Any, Any, str]:
    """Load Florence-2 base backbone + DETR NAR head and restore checkpoint weights."""
    from transformers import AutoModelForCausalLM, AutoProcessor
    from config import CFG
    from model import FlorenceModel

    ckpt_file = Path(ckpt_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    resolved_device = resolve_device(device)
    hf_id = model_id or CFG["MODEL_ID"]

    processor = AutoProcessor.from_pretrained(hf_id, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(hf_id, trust_remote_code=True)

    model = FlorenceModel(
        base,
        CFG,
        num_image_tokens=processor.image_processor.image_seq_length,
        text_hidden=base.config.text_config.d_model,
    ).to(resolved_device)

    ckpt = torch.load(str(ckpt_file), map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    model.train_caption = True
    return processor, model, resolved_device


def draw_predictions(image: Image.Image, boxes: List[Dict[str, Any]]) -> Image.Image:
    """Render bounding boxes and confidence badges on a copy of the image."""
    vis = image.copy()
    draw = ImageDraw.Draw(vis)
    font = _load_font(14)
    width, height = vis.size

    for idx, item in enumerate(boxes):
        x1, y1, x2, y2 = item["bbox_xyxy"]
        score = item["score"]
        color = _BOX_PALETTE[idx % len(_BOX_PALETTE)]

        x1_c = max(0, min(width - 1, int(round(x1))))
        y1_c = max(0, min(height - 1, int(round(y1))))
        x2_c = max(0, min(width, int(round(x2))))
        y2_c = max(0, min(height, int(round(y2))))
        if x2_c - x1_c < 2 or y2_c - y1_c < 2:
            continue

        draw.rectangle([x1_c, y1_c, x2_c, y2_c], outline=color, width=3)
        label = f"obj {score:.2f}"
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        badge_y1 = max(0, y1_c - th - 6)
        badge_y2 = max(th + 6, y1_c)
        draw.rectangle([x1_c, badge_y1, min(width, x1_c + tw + 8), badge_y2], fill=color)
        draw.text((x1_c + 4, badge_y1 + 2), label, fill=(255, 255, 255), font=font)

    return vis


def _sync_if_cuda(device: str) -> None:
    """Synchronize CUDA stream for accurate wall-clock latency measurements."""
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.no_grad()
def run_inference(
    image: Image.Image,
    processor: Any,
    model: Any,
    device: str,
    threshold: float = 0.35,
    max_boxes: int = 50,
    skip_caption: bool = False,
    num_beams: int = 3,
    max_new_tokens: int = 64,
) -> Dict[str, Any]:
    """Run NAR grounding (and optional AR captioning) on a PIL RGB image."""
    from config import CFG

    rgb_image = image.convert("RGB")
    width, height = rgb_image.size
    use_bf16 = device.startswith("cuda") and bool(CFG.get("BF16", False))

    # 1. Non-Autoregressive DETR Grounding
    ground_in = processor(
        text=[CFG.get("TASK_GROUNDING", "<CAPTION_TO_PHRASE_GROUNDING>")],
        images=[rgb_image],
        return_tensors="pt",
        padding=True,
    )
    pv_ground = ground_in["pixel_values"].to(device)

    _sync_if_cuda(device)
    t0 = time.perf_counter()
    with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
        logits, pred_xyxy = model.predict_boxes(pv_ground)
    _sync_if_cuda(device)
    grounding_ms = (time.perf_counter() - t0) * 1000.0

    scores = logits[0, :, 0].sigmoid().float().cpu().numpy()
    boxes_norm = pred_xyxy[0].float().cpu().numpy()
    scale = np.array([width, height, width, height], dtype=np.float32)

    boxes: List[Dict[str, Any]] = []
    for idx in np.argsort(-scores):
        score = float(scores[idx])
        if score < threshold:
            break
        if len(boxes) >= max_boxes:
            break
        x1, y1, x2, y2 = (boxes_norm[idx] * scale).tolist()
        x1 = max(0.0, min(float(width), x1))
        y1 = max(0.0, min(float(height), y1))
        x2 = max(0.0, min(float(width), x2))
        y2 = max(0.0, min(float(height), y2))
        if (x2 - x1) < 2.0 or (y2 - y1) < 2.0:
            continue
        boxes.append(
            {
                "score": round(score, 4),
                "bbox_xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "bbox_xywh": [round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)],
            }
        )

    # 2. Optional Autoregressive Captioning
    caption = ""
    captioning_ms: Optional[float] = None
    if not skip_caption:
        cap_task = CFG.get("TASK_CAPTIONING", "<CAPTION>")
        cap_in = processor(
            text=[cap_task],
            images=[rgb_image],
            return_tensors="pt",
            padding=True,
        )
        pv_cap = cap_in["pixel_values"].to(device)
        input_ids = cap_in["input_ids"].to(device)

        _sync_if_cuda(device)
        t1 = time.perf_counter()
        with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
            gen_ids = model.florence.generate(
                input_ids=input_ids,
                pixel_values=pv_cap,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                early_stopping=True,
            )
        _sync_if_cuda(device)
        captioning_ms = (time.perf_counter() - t1) * 1000.0
        caption = processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
        caption = caption.replace(cap_task, "").strip()

    annotated = draw_predictions(rgb_image, boxes)
    return {
        "image_size": [width, height],
        "caption": caption,
        "num_boxes": len(boxes),
        "boxes": boxes,
        "grounding_ms": round(grounding_ms, 2),
        "captioning_ms": round(captioning_ms, 2) if captioning_ms is not None else None,
        "annotated_image": annotated,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Florence-2 + DN-DETR NAR inference CLI (grounding + captioning)."
    )
    parser.add_argument("--image", required=True, help="Path to input image.")
    parser.add_argument("--ckpt", required=True, help="Path to trained checkpoint (.pt / .pth).")
    parser.add_argument("--output", default=None, help="Optional path to save annotated image.")
    parser.add_argument("--json-out", default=None, help="Optional path to save JSON predictions.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.35,
        help="Confidence threshold for predicted boxes (default: 0.35).",
    )
    parser.add_argument(
        "--max-boxes",
        type=int,
        default=50,
        help="Maximum number of predicted boxes to keep (default: 50).",
    )
    parser.add_argument("--device", default=None, help="Device override (e.g. cuda, cpu).")
    parser.add_argument(
        "--skip-caption",
        action="store_true",
        help="Run only non-autoregressive DETR grounding without caption generation.",
    )
    return parser.parse_args()


def main() -> None:
    warnings.filterwarnings("ignore")
    args = parse_args()

    image_path = Path(args.image)
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    processor, model, device = load_florence_nar_model(args.ckpt, device=args.device)
    image = Image.open(image_path).convert("RGB")
    result = run_inference(
        image=image,
        processor=processor,
        model=model,
        device=device,
        threshold=args.threshold,
        max_boxes=args.max_boxes,
        skip_caption=args.skip_caption,
    )

    print(f"Device            : {device}")
    print(f"Image size        : {result['image_size'][0]}x{result['image_size'][1]}")
    print(f"Grounding latency : {result['grounding_ms']:.2f} ms (single-pass NAR)")
    if result["captioning_ms"] is not None:
        print(f"Captioning latency: {result['captioning_ms']:.2f} ms (AR beam search)")
        print(f"Caption           : {result['caption']}")
    print(f"Detected boxes    : {result['num_boxes']} (threshold >= {args.threshold})")
    for i, box in enumerate(result["boxes"], start=1):
        print(f"  [{i:02d}] score={box['score']:.4f} | xyxy={box['bbox_xyxy']}")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        result["annotated_image"].save(out_path)
        print(f"Saved visualization -> {out_path}")

    if args.json_out:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: v for k, v in result.items() if k != "annotated_image"}
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved JSON results  -> {json_path}")


if __name__ == "__main__":
    main()
