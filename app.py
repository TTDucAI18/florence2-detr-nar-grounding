"""
Florence-2 DETR NAR — Interactive Gradio Demo
=============================================
Launch an interactive web UI to run parallel NAR object grounding and
autoregressive captioning on uploaded images.

Usage:
    python app.py --ckpt ./checkpoints/phase2/best_phase2.pth
    # or via environment variable:
    FLORENCE_NAR_CKPT=./checkpoints/phase2/best_phase2.pth python app.py
"""
from __future__ import annotations

import argparse
import os
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from predict import load_florence_nar_model, run_inference


_MODEL_CACHE: Dict[str, Any] = {}


def get_cached_model(ckpt_path: str, device: Optional[str] = None) -> Tuple[Any, Any, str]:
    """Load and cache processor + model across Gradio requests."""
    if not ckpt_path:
        raise ValueError(
            "Checkpoint path is not configured. Pass --ckpt <path> or set FLORENCE_NAR_CKPT."
        )
    cache_key = f"{ckpt_path}::{device or 'auto'}"
    if cache_key not in _MODEL_CACHE:
        _MODEL_CACHE[cache_key] = load_florence_nar_model(ckpt_path, device=device)
    return _MODEL_CACHE[cache_key]


def build_demo(ckpt_path: str, device: Optional[str] = None):
    """Build Gradio Blocks interface."""
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError(
            "Gradio is required to run app.py. Install it with: pip install gradio>=4.0"
        ) from exc

    def infer_handler(
        image: Optional[Image.Image],
        threshold: float,
        max_boxes: int,
        run_caption: bool,
    ) -> Tuple[Optional[Image.Image], str, List[List[Any]], str]:
        if image is None:
            return None, "Please upload an image.", [], "No image provided."

        processor, model, resolved_device = get_cached_model(ckpt_path, device=device)
        res = run_inference(
            image=image,
            processor=processor,
            model=model,
            device=resolved_device,
            threshold=float(threshold),
            max_boxes=int(max_boxes),
            skip_caption=not run_caption,
        )

        rows = [
            [
                idx + 1,
                b["score"],
                b["bbox_xyxy"][0],
                b["bbox_xyxy"][1],
                b["bbox_xyxy"][2],
                b["bbox_xyxy"][3],
            ]
            for idx, b in enumerate(res["boxes"])
        ]
        latency_str = f"Grounding (NAR): {res['grounding_ms']:.2f} ms"
        if res["captioning_ms"] is not None:
            latency_str += f" | Captioning (AR): {res['captioning_ms']:.2f} ms"
        latency_str += f" | Device: {resolved_device}"

        caption_text = res["caption"] if run_caption else "(Captioning skipped)"
        return res["annotated_image"], caption_text, rows, latency_str

    with gr.Blocks(title="Florence-2 + DN-DETR NAR Grounding Demo") as demo:
        gr.Markdown(
            "# Florence-2 + Non-Autoregressive DN-DETR Grounding\n"
            "Single-pass parallel bounding box regression via a 4-layer DN-DETR head attached "
            "to Florence-2's DaViT vision tower, paired with optional autoregressive captioning."
        )
        with gr.Row():
            with gr.Column(scale=1):
                in_img = gr.Image(type="pil", label="Input Image")
                thresh_slider = gr.Slider(
                    minimum=0.10, maximum=0.90, value=0.35, step=0.05,
                    label="Confidence Threshold",
                )
                max_boxes_slider = gr.Slider(
                    minimum=5, maximum=100, value=30, step=5,
                    label="Max Predicted Boxes",
                )
                cap_checkbox = gr.Checkbox(value=True, label="Generate Autoregressive Caption")
                run_btn = gr.Button("Run Grounding + Captioning", variant="primary")
            with gr.Column(scale=1):
                out_img = gr.Image(type="pil", label="Predicted Bounding Boxes (NAR)")
                out_cap = gr.Textbox(label="Generated Caption (BART Decoder)", lines=2)
                out_lat = gr.Textbox(label="Inference Latency", lines=1)
                out_table = gr.Dataframe(
                    headers=["#", "Score", "x1", "y1", "x2", "y2"],
                    datatype=["number", "number", "number", "number", "number", "number"],
                    label="Detected Regions (xyxy pixels)",
                )

        run_btn.click(
            fn=infer_handler,
            inputs=[in_img, thresh_slider, max_boxes_slider, cap_checkbox],
            outputs=[out_img, out_cap, out_table, out_lat],
        )
    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch Gradio demo for Florence-2 DETR NAR.")
    parser.add_argument(
        "--ckpt",
        default=os.environ.get("FLORENCE_NAR_CKPT", "./checkpoints/phase2/best_phase2.pth"),
        help="Path to Phase 2 checkpoint (or set FLORENCE_NAR_CKPT env var).",
    )
    parser.add_argument("--device", default=None, help="Device override (cuda or cpu).")
    parser.add_argument("--host", default="127.0.0.1", help="Server host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=7860, help="Server port (default: 7860).")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    demo = build_demo(ckpt_path=args.ckpt, device=args.device)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
