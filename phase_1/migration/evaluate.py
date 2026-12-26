"""
Florence-2 DETR NAR Grounding Head - Evaluation
=================================================
COCO-style mAP evaluation + optional CIDEr scoring.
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
    max_samples=500, eval_captioning=False,
):
    """Evaluate model on detection (mAP) and optionally captioning (CIDEr).

    Args:
        model_raw:       model (possibly DataParallel-wrapped)
        processor:       Florence-2 processor
        eval_datasets:   dict {split_name: Dataset}
        cfg:             config dict
        device:          torch device
        max_samples:     max samples per split
        eval_captioning: if True, also compute CIDEr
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

        all_cands, all_refs = [], []
        coco_gt_dict = {
            "images": [],
            "annotations": [],
            "categories": [{"id": 0, "name": "object"}],
        }
        coco_pred_list = []
        global_img_id = 0
        global_ann_id = 0

        for batch in tqdm(loader, desc=f"eval {split_name}", leave=False):
            pv = batch["pixel_values"].to(device)
            gt_boxes = batch["gt_boxes"].to(device)
            gt_cls = batch["gt_cls"].to(device)
            refs_batch = batch["all_captions"]

            # --- Grounding (DETR head) ---
            logits, pred_xyxy = model.predict_boxes(pv)

            for i in range(pv.size(0)):
                img_id = global_img_id
                global_img_id += 1
                coco_gt_dict["images"].append({"id": img_id, "width": 1000, "height": 1000})

                valid_gts = (gt_cls[i] >= 0).sum().item()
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
                p_boxes = pred_xyxy[i].cpu().numpy()
                for q in range(len(fg_scores)):
                    score = float(fg_scores[q])
                    if score > 0.001:
                        x1, y1, x2, y2 = p_boxes[q] * 1000
                        coco_pred_list.append({
                            "image_id": img_id, "category_id": 0,
                            "bbox": [x1, y1, x2 - x1, y2 - y1], "score": score,
                        })

            # --- Captioning (optional) ---
            if eval_captioning:
                cap_prompt = "<CAPTION>"
                gen_input_ids = batch.get("input_ids", None)
                if gen_input_ids is None:
                    dummy_inputs = processor(
                        text=[cap_prompt] * pv.size(0),
                        images=[torch.zeros(3, 224, 224)] * pv.size(0),
                        return_tensors="pt", padding=True,
                    )
                    gen_input_ids = dummy_inputs["input_ids"]
                gen_input_ids = gen_input_ids.to(device)
                gen_ids = model.florence.generate(
                    input_ids=gen_input_ids, pixel_values=pv,
                    max_new_tokens=64, num_beams=3, early_stopping=True,
                )
                gen_texts = processor.batch_decode(gen_ids, skip_special_tokens=True)
                for txt in gen_texts:
                    all_cands.append(txt.replace(cap_prompt, "").strip())
                all_refs.extend(refs_batch)

            # Debug first batch
            if global_img_id <= pv.size(0) + 1:
                _fg = logits[0][:, 0].sigmoid().cpu().numpy()
                _top5 = sorted(_fg)[-5:]
                _box0 = pred_xyxy[0, 0].cpu().numpy()
                print(f"  [DEBUG] fg_scores top5={[f'{x:.4f}' for x in _top5]}, box[0]={_box0}")
            torch.cuda.empty_cache()

        # --- Compute mAP, AP50, AR100 ---
        map_score = 0.0
        ap50 = 0.0
        ar100 = 0.0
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
                stats = coco_eval.stats
                map_score = (stats[0] * 100) if len(stats) > 0 else 0.0
                ap50 = (stats[1] * 100) if len(stats) > 1 else 0.0
                ar100 = (stats[8] * 100) if len(stats) > 8 else 0.0
            except Exception as e:
                print(f"[DEBUG] COCOeval error: {e}")

        # --- Compute CIDEr ---
        cider = 0.0
        if all_cands:
            try:
                from pycocoevalcap.cider.cider import Cider
                gts = {i: refs for i, refs in enumerate(all_refs)}
                res = {i: [cand] for i, cand in enumerate(all_cands)}
                cider_scorer = Cider()
                cider, _ = cider_scorer.compute_score(gts, res)
                cider = cider * 100
            except ImportError:
                print("[DEBUG] pycocoevalcap not installed, CIDEr = 0")

        print(f"  {split_name}: mAP={map_score:.2f} | AP50={ap50:.2f} | AR100={ar100:.2f} | CIDEr={cider:.2f} ({n} samples)")
        results[split_name] = {"map": map_score, "ap50": ap50, "ar100": ar100, "cider": cider}

    model_raw.train()
    return results
