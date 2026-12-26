"""
Florence-2 DETR NAR — Phase 2 Evaluation (Standalone)
======================================================
COCO-style mAP (AP50, AR100) + CIDEr + fg_score distribution stats.
"""
import random
import time

import numpy as np
import torch
import torch.utils.data
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm.auto import tqdm

from datasets import collate_fn


@torch.no_grad()
def evaluate_model(model_raw, processor, eval_datasets, cfg, device,
                   max_samples=500, eval_captioning=False):
    """Evaluate grounding (mAP/AP50/AR100) and optionally captioning (CIDEr)."""
    model_raw.eval()
    model = model_raw.module if hasattr(model_raw, "module") else model_raw
    results = {}

    for split_name, ds in eval_datasets.items():
        n = min(len(ds), max_samples)
        random.seed(time.time())
        indices = random.sample(range(len(ds)), n)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.Subset(ds, indices),
            batch_size=cfg.get("EVAL_BATCH_SIZE", 8),
            shuffle=False, num_workers=0,
            collate_fn=lambda b: collate_fn(b, processor),
        )
        all_cands, all_refs = [], []
        coco_gt_dict = {"images": [], "annotations": [],
                        "categories": [{"id": 0, "name": "object"}]}
        coco_pred_list = []
        gid = 0; aid = 0
        all_fg_top5 = []; all_high_conf = []

        for batch in tqdm(loader, desc=f"eval {split_name}", leave=False):
            pv = batch["pixel_values"].to(device)
            gt_boxes = batch["gt_boxes"].to(device)
            gt_cls = batch["gt_cls"].to(device)

            logits, pred_xyxy = model.predict_boxes(pv)

            for i in range(pv.size(0)):
                coco_gt_dict["images"].append({"id": gid, "width": 1000, "height": 1000})
                vg = (gt_cls[i] >= 0).sum().item()
                for j in range(vg):
                    g = gt_boxes[i, j].cpu().numpy() * 1000
                    coco_gt_dict["annotations"].append({
                        "id": aid, "image_id": gid, "category_id": 0,
                        "bbox": [g[0], g[1], g[2]-g[0], g[3]-g[1]],
                        "area": (g[2]-g[0])*(g[3]-g[1]), "iscrowd": 0})
                    aid += 1
                fg = logits[i][:, 0].sigmoid().cpu().numpy()
                pb = pred_xyxy[i].cpu().numpy()
                all_fg_top5.extend(sorted(fg)[-5:])
                all_high_conf.append((fg > 0.5).sum())
                for q in range(len(fg)):
                    if fg[q] > 0.001:
                        b = pb[q] * 1000
                        coco_pred_list.append({"image_id": gid, "category_id": 0,
                                               "bbox": [b[0], b[1], b[2]-b[0], b[3]-b[1]],
                                               "score": float(fg[q])})
                gid += 1

            if eval_captioning:
                try:
                    gen_ids = model.florence.generate(
                        input_ids=batch["input_ids"].to(device), pixel_values=pv,
                        max_new_tokens=64, num_beams=3, early_stopping=True)
                    texts = processor.batch_decode(gen_ids, skip_special_tokens=True)
                    all_cands.extend([t.replace("<CAPTION>", "").strip() for t in texts])
                    all_refs.extend(batch["all_captions"])
                except Exception as e:
                    print(f"  [WARN] Caption gen error: {e}")

            if gid <= pv.size(0) + 1:
                _fg = logits[0][:, 0].sigmoid().cpu().numpy()
                print(f"  [DEBUG] fg top5={[f'{x:.4f}' for x in sorted(_fg)[-5:]]}, "
                      f"box[0]={pred_xyxy[0,0].cpu().numpy()}")
            torch.cuda.empty_cache()

        # mAP
        map_s = ap50 = ar100 = 0.0
        if coco_pred_list and coco_gt_dict["annotations"]:
            try:
                coco_gt = COCO(); coco_gt.dataset = coco_gt_dict; coco_gt.createIndex()
                coco_dt = coco_gt.loadRes(coco_pred_list)
                ev = COCOeval(coco_gt, coco_dt, "bbox")
                ev.params.imgIds = list(range(gid))
                ev.evaluate(); ev.accumulate(); ev.summarize()
                map_s, ap50, ar100 = ev.stats[0]*100, ev.stats[1]*100, ev.stats[8]*100
            except Exception as e:
                print(f"  [ERR] COCOeval: {e}")

        # CIDEr
        cider = 0.0
        if all_cands:
            try:
                from pycocoevalcap.cider.cider import Cider
                gts = {i: refs for i, refs in enumerate(all_refs)}
                res = {i: [c] for i, c in enumerate(all_cands)}
                cider, _ = Cider().compute_score(gts, res)
                cider *= 100
            except ImportError:
                print("  [WARN] pycocoevalcap not installed")

        if all_fg_top5:
            arr = np.array(all_fg_top5)
            print(f"  [SCORES] fg: mean={arr.mean():.4f}, max={arr.max():.4f}, "
                  f"avg >0.5/img: {np.mean(all_high_conf):.1f}")

        print(f"  {split_name}: mAP={map_s:.2f} | AP50={ap50:.2f} | "
              f"AR100={ar100:.2f} | CIDEr={cider:.2f} ({n} samples)")
        results[split_name] = {"map": map_s, "ap50": ap50, "ar100": ar100, "cider": cider}

    model_raw.train()
    return results
