import argparse
import warnings

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoModelForCausalLM, AutoProcessor

from config import CFG
from model import FlorenceModel

warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Phase 2 Florence-2 DETR NAR inference (captioning + grounding)."
    )
    parser.add_argument("--image", required=True, help="Path to input image.")
    parser.add_argument(
        "--ckpt",
        default="./checkpoints/phase2/best_phase2.pth",
        help="Path to Phase 2 checkpoint (.pt / .pth).",
    )
    parser.add_argument(
        "--output",
        default="prediction_vis.jpg",
        help="Output path for visualization image.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.3,
        help="Confidence threshold for filtering predicted boxes.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device override (e.g. cuda or cpu). Defaults to auto-detect.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading processor and base model...")
    processor = AutoProcessor.from_pretrained(CFG["MODEL_ID"], trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(CFG["MODEL_ID"], trust_remote_code=True)

    print("Initializing FlorenceModel...")
    model = FlorenceModel(
        base,
        CFG,
        processor.image_processor.image_seq_length,
        base.config.text_config.d_model,
    ).to(device)

    print(f"Loading checkpoint: {args.ckpt}")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(sd, strict=False)
    model.eval()

    image = Image.open(args.image).convert("RGB")
    w, h = image.size
    print(f"Loaded image: {args.image} | Size: {w}x{h}")

    print("\n--- 1. Image Captioning ---")
    proc_in = processor(text=["<CAPTION>"], images=[image], return_tensors="pt", padding=True)
    pv = proc_in["pixel_values"].to(device)
    input_ids = proc_in["input_ids"].to(device)
    with torch.no_grad():
        gen = model.florence.generate(
            input_ids=input_ids,
            pixel_values=pv,
            max_new_tokens=64,
            num_beams=3,
            early_stopping=True,
        )
    cap_pred = processor.batch_decode(gen, skip_special_tokens=True)[0].replace("<CAPTION>", "").strip()
    print(f"Predicted Caption: {cap_pred}")

    print("\n--- 2. Object Detection ---")
    proc_in = processor(
        text=["<CAPTION_TO_PHRASE_GROUNDING>"],
        images=[image],
        return_tensors="pt",
        padding=True,
    )
    pv = proc_in["pixel_values"].to(device)
    with torch.no_grad():
        logits, pred_xyxy = model.predict_boxes(pv)

    fg = logits[0, :, 0].sigmoid().cpu().numpy()
    pb = pred_xyxy[0].cpu().numpy()

    order = np.argsort(-fg)
    print(f"Top predicted boxes (score >= {args.threshold}) in [x, y, w, h]:")
    vis_img = image.copy()
    draw = ImageDraw.Draw(vis_img)

    for idx in order:
        sc = float(fg[idx])
        if sc < args.threshold:
            continue
        x1, y1, x2, y2 = [int(v) for v in (pb[idx] * np.array([w, h, w, h]))]
        box_w = x2 - x1
        box_h = y2 - y1
        print(f"Score: {sc:.3f} | Box: [{x1}, {y1}, {box_w}, {box_h}] (x, y, w, h)")
        draw.rectangle([x1, y1, x2, y2], outline="green", width=3)
        draw.text((x1, max(0, y1 - 10)), f"Pred: {sc:.2f}", fill="green")

    vis_img.save(args.output)
    print(f"Saved visualization to {args.output}")


if __name__ == "__main__":
    main()
