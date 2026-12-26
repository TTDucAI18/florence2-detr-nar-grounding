"""
Florence-2 DETR NAR — Phase 2 Visualization (Standalone)
=========================================================
Generates TWO separate grids per eval:
  1. GROUNDING grid: pred boxes (green) + GT boxes (red), NO caption text
  2. CAPTIONING grid: clean image + GT caption vs Predicted caption, NO boxes

Standalone:  python visualize.py --checkpoint ./checkpoints/phase2/best.pt
"""
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from datasets import collate_fn

PRED_COLORS = [(0, 255, 0)]  # Green for predictions
GT_COLOR = (255, 60, 60)     # Red for ground truth


def _font(size=14):
    for path in ["arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        try: return ImageFont.truetype(path, size)
        except (OSError, IOError): pass
    return ImageFont.load_default()


# ── Grounding visualization (boxes only) ─────────────────────────────────

def draw_grounding(pil_img, pred_xyxy, pred_scores, gt_xyxy=None,
                   thresh=0.3, max_pred=15, latency_ms=None):
    """Draw pred (green) + GT (red) boxes. No caption text."""
    w, h = pil_img.size
    img = pil_img.copy()
    draw = ImageDraw.Draw(img)
    fn = _font(13)

    # GT boxes — red, thin
    if gt_xyxy is not None:
        for j in range(len(gt_xyxy)):
            coords = [int(v) for v in (gt_xyxy[j] * np.array([w, h, w, h]))]
            draw.rectangle(coords, outline=GT_COLOR, width=2)

    # Pred boxes — green, thick, sorted by score desc
    if pred_scores is not None and len(pred_scores) > 0:
        order = np.argsort(-pred_scores)
        drawn = 0
        for idx in order:
            if drawn >= max_pred: break
            sc = pred_scores[idx]
            if sc < thresh: continue
            x1, y1, x2, y2 = [int(v) for v in (pred_xyxy[idx] * np.array([w, h, w, h]))]
            x1, y1, x2, y2 = max(0,x1), max(0,y1), min(w,x2), min(h,y2)
            if x2-x1 < 3 or y2-y1 < 3: continue
            color = PRED_COLORS[drawn % len(PRED_COLORS)]
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            label = f"{sc:.2f}"
            bb = draw.textbbox((0,0), label, font=fn)
            tw, th_ = bb[2]-bb[0], bb[3]-bb[1]
            draw.rectangle([x1, y1-th_-4, x1+tw+6, y1], fill=(0,0,0,180))
            draw.text((x1+3, y1-th_-2), label, fill=color, font=fn)
            drawn += 1

    # Stats bar at bottom
    n_gt = len(gt_xyxy) if gt_xyxy is not None else 0
    n_pred = int((pred_scores > thresh).sum()) if pred_scores is not None else 0
    top_sc = f"{pred_scores.max():.2f}" if pred_scores is not None and len(pred_scores) > 0 else "—"
    lat_str = f"  Lat:{latency_ms:.0f}ms" if latency_ms is not None else ""
    stats = f"GT:{n_gt}  Pred:{n_pred}  Top:{top_sc}{lat_str}"
    draw.rectangle([0, h-20, w, h], fill=(0,0,0))
    draw.text((5, h-18), stats, fill=(200,200,200), font=_font(12))
    return img


# ── Captioning visualization (text only) ─────────────────────────────────

def draw_captioning(pil_img, cap_gt, cap_pred, latency_ms=None):
    """Show clean image with GT vs Predicted caption at top. No boxes."""
    w, h = pil_img.size
    # Create larger canvas with text area at top
    text_h = 60
    canvas = Image.new("RGB", (w, h + text_h), (25, 25, 30))
    canvas.paste(pil_img, (0, text_h))
    draw = ImageDraw.Draw(canvas)
    fn = _font(13)

    # GT caption (red-ish)
    gt_text = f"GT:   {cap_gt[:90]}" if cap_gt else "GT:   (none)"
    draw.text((8, 6), gt_text, fill=(255, 180, 180), font=fn)

    # Pred caption (green-ish)
    lat_str = f" [{latency_ms:.0f}ms]" if latency_ms is not None else ""
    pred_text = f"Pred: {cap_pred[:80]}{lat_str}" if cap_pred else "Pred: (none)"
    draw.text((8, 30), pred_text, fill=(180, 255, 180), font=fn)

    return canvas


# ── Grid builder ─────────────────────────────────────────────────────────

def _make_grid(images, ncols=2, pad=8, target_w=480):
    if not images: return Image.new("RGB", (100, 100), (30,30,30))
    resized = []
    for im in images:
        sc = target_w / im.size[0]
        resized.append(im.resize((target_w, int(im.size[1]*sc)), Image.LANCZOS))
    cell_h = max(im.size[1] for im in resized)
    nrows = (len(resized) + ncols - 1) // ncols
    gw = ncols * target_w + (ncols+1) * pad
    gh = nrows * cell_h + (nrows+1) * pad
    grid = Image.new("RGB", (gw, gh), (25,25,30))
    for i, im in enumerate(resized):
        r, c = divmod(i, ncols)
        grid.paste(im, (pad+c*(target_w+pad), pad+r*(cell_h+pad)))
    return grid


# ── Main entry point ─────────────────────────────────────────────────────

@torch.no_grad()
def visualize_predictions(model_raw, processor, eval_datasets, cfg, device,
                          epoch=0, num_samples=6, score_thresh=0.3,
                          save_dir=None, eval_captioning=True):
    """Generate TWO separate grids: grounding (boxes) + captioning (text)."""
    model_raw.eval()
    model = model_raw.module if hasattr(model_raw, "module") else model_raw
    save_dir = Path(save_dir or Path(cfg["OUTPUT_DIR"]) / "vis")
    save_dir.mkdir(parents=True, exist_ok=True)

    for split_name, ds in eval_datasets.items():
        req_samples = num_samples * 2 if eval_captioning else num_samples
        n = min(len(ds), req_samples)
        
        indices = random.sample(range(len(ds)), n)
        
        if eval_captioning:
            mid = n // 2
            ground_indices = indices[:mid]
            cap_indices = indices[mid:]
        else:
            ground_indices = indices
            cap_indices = []

        ground_imgs = []
        cap_imgs = []

        # 1. Grounding images
        for idx in ground_indices:
            sample = ds[idx]
            pil = sample["image"]
            gt = sample["boxes"].numpy() if len(sample["boxes"]) > 0 else None

            # Run model for grounding
            proc_in = processor(text=["<CAPTION_TO_PHRASE_GROUNDING>"], images=[pil],
                                return_tensors="pt", padding=True)
            pv = proc_in["pixel_values"].to(device)
            
            t0 = time.time()
            logits, pred_xyxy = model.predict_boxes(pv)
            latency = (time.time() - t0) * 1000
            
            fg = logits[0, :, 0].sigmoid().cpu().numpy()
            pb = pred_xyxy[0].cpu().numpy()

            gimg = draw_grounding(pil, pb, fg, gt_xyxy=gt, thresh=score_thresh, latency_ms=latency)
            ground_imgs.append(gimg)

        # 2. Captioning images
        for idx in cap_indices:
            sample = ds[idx]
            pil = sample["image"]
            
            # Use the actual caption instead of the object list
            all_caps = sample.get("all_captions", [])
            gt_cap = all_caps[0] if all_caps else sample.get("caption", "")

            # Run model for captioning
            proc_in = processor(text=["<CAPTION>"], images=[pil],
                                return_tensors="pt", padding=True)
            pv = proc_in["pixel_values"].to(device)
            try:
                t0 = time.time()
                gen = model.florence.generate(
                    input_ids=proc_in["input_ids"].to(device),
                    pixel_values=pv, max_new_tokens=64,
                    num_beams=3, early_stopping=True)
                latency = (time.time() - t0) * 1000
                cap_pred = processor.batch_decode(gen, skip_special_tokens=True)[0]
                cap_pred = cap_pred.replace("<CAPTION>", "").strip()
            except Exception:
                cap_pred = "(error)"
                latency = None
            cimg = draw_captioning(pil, gt_cap, cap_pred, latency_ms=latency)
            cap_imgs.append(cimg)

        tag = split_name.replace("/", "_")

        # Save grounding grid
        if ground_imgs:
            grid_g = _make_grid(ground_imgs)
            gp = save_dir / f"ep{epoch:03d}_{tag}_grounding.jpg"
            grid_g.save(str(gp), quality=92)
            print(f"  [VIS] Grounding: {len(ground_imgs)} imgs -> {gp}")

        # Save captioning grid
        if cap_imgs:
            grid_c = _make_grid(cap_imgs)
            cp = save_dir / f"ep{epoch:03d}_{tag}_captioning.jpg"
            grid_c.save(str(cp), quality=92)
            print(f"  [VIS] Captioning: {len(cap_imgs)} imgs -> {cp}")

    model_raw.train()


# ── Standalone ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse, gc
    from transformers import AutoModelForCausalLM, AutoProcessor
    from config import CFG
    from model import FlorenceModel
    from datasets import build_eval_dataset

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num_samples", type=int, default=8)
    parser.add_argument("--score_thresh", type=float, default=0.3)
    parser.add_argument("--save_dir", default="./vis_output")
    args = parser.parse_args()

    device = CFG["DEVICE"]
    processor = AutoProcessor.from_pretrained(CFG["MODEL_ID"], trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(CFG["MODEL_ID"], trust_remote_code=True)
    model = FlorenceModel(base, CFG, processor.image_processor.image_seq_length,
                          base.config.text_config.d_model).to(device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    del ckpt; gc.collect()
    eval_ds = build_eval_dataset(CFG)
    visualize_predictions(model, processor, eval_ds, CFG, device,
                          num_samples=args.num_samples, score_thresh=args.score_thresh,
                          save_dir=args.save_dir)
