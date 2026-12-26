"""
Florence-2 DETR NAR — Linear Projection Only — Evaluation
============================================================
COCO-style mAP evaluation.
Returns mAP score for checkpoint tracking (best-mAP saving).
"""
import collections
import random
import time

import numpy as np
import torch
import torch.utils.data
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm.auto import tqdm

from datasets import collate_fn


def compute_iou_single(box1, box2):
    """Compute IoU between two boxes in xyxy format."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    a2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
    return inter / max(a1 + a2 - inter, 1e-8)


@torch.no_grad()
def evaluate_model(
    model_raw, processor, eval_datasets, cfg, device,
    max_samples=500,
):
    """Evaluate model on detection (mAP) using COCO metrics.

    Args:
        model_raw:       model (possibly DataParallel-wrapped)
        processor:       Florence-2 processor
        eval_datasets:   dict {split_name: Dataset}
        cfg:             config dict
        device:          torch device
        max_samples:     max samples per split

    Returns:
        dict: {split_name: {"map": float, "map50": float, "map75": float,
                            "map_small": float, "map_medium": float, "map_large": float,
                            "num_preds": int, "num_gts": int,
                            "fg_score_mean": float, "fg_score_max": float,
                            "high_conf_count": int}}
    """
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
            shuffle=False,
            num_workers=0,
            collate_fn=lambda b: collate_fn(b, processor),
        )

        coco_gt_dict = {
            "images": [],
            "annotations": [],
            "categories": [{"id": 0, "name": "object"}],
        }
        coco_pred_list = []
        global_img_id = 0
        global_ann_id = 0

        # Accumulators for detailed metrics
        all_fg_scores = []
        total_preds = 0
        total_gts = 0

        for batch in tqdm(loader, desc=f"eval {split_name}", leave=False):
            pv = batch["pixel_values"].to(device)
            gt_boxes = batch["gt_boxes"].to(device)
            gt_cls = batch["gt_cls"].to(device)

            # DETR head inference
            logits, pred_xyxy = model.predict_boxes(pv)

            for i in range(pv.size(0)):
                img_id = global_img_id
                global_img_id += 1
                coco_gt_dict["images"].append({"id": img_id, "width": 1000, "height": 1000})

                valid_gts = (gt_cls[i] >= 0).sum().item()
                total_gts += valid_gts
                for j in range(valid_gts):
                    g_box = gt_boxes[i, j].cpu().numpy()
                    x1, y1, x2, y2 = g_box * 1000
                    coco_gt_dict["annotations"].append({
                        "id": global_ann_id, "image_id": img_id, "category_id": 0,
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "area": (x2 - x1) * (y2 - y1), "iscrowd": 0,
                    })
                    global_ann_id += 1

                fg_scores = logits[i][:, 0].sigmoid().cpu().numpy()
                all_fg_scores.extend(fg_scores.tolist())
                p_boxes = pred_xyxy[i].cpu().numpy()
                for q in range(len(fg_scores)):
                    score = float(fg_scores[q])
                    if score > 0.001:
                        x1, y1, x2, y2 = p_boxes[q] * 1000
                        coco_pred_list.append({
                            "image_id": img_id, "category_id": 0,
                            "bbox": [x1, y1, x2 - x1, y2 - y1], "score": score,
                        })
                        total_preds += 1

            # Debug first batch
            if global_img_id <= pv.size(0) + 1:
                _fg = logits[0][:, 0].sigmoid().cpu().numpy()
                _top5 = sorted(_fg)[-5:]
                _box0 = pred_xyxy[0, 0].cpu().numpy()
                print(f"  [DEBUG] fg_scores top5={[f'{x:.4f}' for x in _top5]}, box[0]={_box0}")
            torch.cuda.empty_cache()

        # --- Compute mAP ---
        map_score = 0.0
        map50 = 0.0
        map75 = 0.0
        map_small = 0.0
        map_medium = 0.0
        map_large = 0.0

        if coco_pred_list and coco_gt_dict["annotations"]:
            try:
                coco_gt = COCO()
                coco_gt.dataset = coco_gt_dict
                coco_gt.createIndex()
                coco_dt = coco_gt.loadRes(coco_pred_list)
                coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
                coco_eval.params.imgIds = list(range(global_img_id))
                coco_eval.evaluate()
                coco_eval.accumulate()
                coco_eval.summarize()
                # COCO stats: [AP, AP50, AP75, APs, APm, APl, ...]
                map_score = coco_eval.stats[0] * 100
                map50 = coco_eval.stats[1] * 100
                map75 = coco_eval.stats[2] * 100
                map_small = coco_eval.stats[3] * 100
                map_medium = coco_eval.stats[4] * 100
                map_large = coco_eval.stats[5] * 100
            except Exception as e:
                print(f"[DEBUG] COCOeval error: {e}")

        # Score distribution statistics
        fg_arr = np.array(all_fg_scores) if all_fg_scores else np.array([0.0])
        fg_mean = float(fg_arr.mean())
        fg_max = float(fg_arr.max())
        high_conf = int((fg_arr > 0.5).sum())

        print(f"  {split_name}: mAP={map_score:.2f} | mAP50={map50:.2f} | "
              f"mAP75={map75:.2f} | preds={total_preds} | gts={total_gts} | "
              f"fg_mean={fg_mean:.4f} | fg_max={fg_max:.4f} | "
              f">0.5={high_conf} ({n} samples)")

        results[split_name] = {
            "map": map_score,
            "map50": map50,
            "map75": map75,
            "map_small": map_small,
            "map_medium": map_medium,
            "map_large": map_large,
            "num_preds": total_preds,
            "num_gts": total_gts,
            "fg_score_mean": fg_mean,
            "fg_score_max": fg_max,
            "high_conf_count": high_conf,
        }

    model_raw.train()
    return results
