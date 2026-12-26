#!/usr/bin/env python3
"""
Florence-2 DETR NAR — Linear Projection Only — Training Script
================================================================
Architecture:  Florence DaViT (frozen) → Linear Projection → DETR NAR Head
               NO extra DaViT layers. Detection only (no captioning).

Features:
  - Multi-GPU DataParallel (auto-detect 2× A5000)
  - Comprehensive training logging:
      * training_log.csv   — per-step log (step, loss, lr, epoch, timestamp)
      * epoch_log.csv      — per-epoch summary (loss, mAP, mAP50, mAP75, lr, ...)
      * training_log.jsonl — machine-readable JSONL for programmatic analysis
  - Checkpoint management:
      * 3 most recent periodic checkpoints
      * 1 best-mAP checkpoint (overwritten on improvement)
  - Early stopping on loss plateau
  - BF16 mixed precision (A5000 Ampere native)

Usage:
    python train.py
    python train.py --resume /path/to/checkpoint.pt --resume_epoch 10
    python train.py --resume /path/to/checkpoint.pt --skip_optim
"""
import argparse
import csv
import gc
import json
import math
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor, get_cosine_schedule_with_warmup

from checkpoint import CheckpointManager
from config import CFG, DEVICE, NUM_GPUS, print_config
from datasets import (
    build_datasets_for_phase,
    build_eval_datasets,
    check_all_datasets,
    collate_fn,
)
from evaluate import evaluate_model
from model import FlorenceLinearProjModel, freeze_base


# ── Seeding ────────────────────────────────────────────────────────────────

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ── RAM logging ────────────────────────────────────────────────────────────

def log_ram(tag=""):
    vm = psutil.virtual_memory()
    used, total, pct = vm.used / 1e9, vm.total / 1e9, vm.percent
    bar_len = 20
    bar = "#" * int(pct // (100 / bar_len)) + "." * (bar_len - int(pct // (100 / bar_len)))
    status = "!!" if pct > 85 else ("--" if pct > 70 else "OK")
    print(f"[{status}] RAM {tag}: {used:.1f}/{total:.1f} GB ({pct:.0f}%) [{bar}]")


# ── GPU memory logging ────────────────────────────────────────────────────

def log_gpu_mem(tag=""):
    """Log GPU memory usage for all available GPUs."""
    if not torch.cuda.is_available():
        return
    for i in range(torch.cuda.device_count()):
        alloc = torch.cuda.memory_allocated(i) / 1e9
        reserved = torch.cuda.memory_reserved(i) / 1e9
        total = torch.cuda.get_device_properties(i).total_mem / 1e9
        print(f"  [GPU {i}] {tag}: alloc={alloc:.1f}GB, reserved={reserved:.1f}GB, total={total:.1f}GB")


# ── Training Logger ───────────────────────────────────────────────────────

class TrainingLogger:
    """Comprehensive training logger: CSV (per-step & per-epoch) + JSONL.

    Logs are designed for easy import into pandas / matplotlib / Excel
    for generating training curves, loss plots, and mAP progression.
    """

    def __init__(self, log_dir, step_csv_name, epoch_csv_name, jsonl_name):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Per-step CSV
        self.step_csv_path = self.log_dir / step_csv_name
        self._init_step_csv()

        # Per-epoch CSV
        self.epoch_csv_path = self.log_dir / epoch_csv_name
        self._init_epoch_csv()

        # JSONL (machine-readable, append-only)
        self.jsonl_path = self.log_dir / jsonl_name

    def _init_step_csv(self):
        if not self.step_csv_path.exists():
            with open(self.step_csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp", "epoch", "step", "global_step",
                    "loss", "loss_avg", "lr",
                    "gpu0_mem_gb", "gpu1_mem_gb",
                ])

    def _init_epoch_csv(self):
        if not self.epoch_csv_path.exists():
            with open(self.epoch_csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp", "epoch", "global_step",
                    "train_loss", "lr",
                    "mAP", "mAP50", "mAP75",
                    "mAP_small", "mAP_medium", "mAP_large",
                    "num_preds", "num_gts",
                    "fg_score_mean", "fg_score_max", "high_conf_count",
                    "best_mAP", "epoch_duration_sec",
                    "gpu0_mem_gb", "gpu1_mem_gb",
                    "ram_used_gb", "ram_percent",
                ])

    def log_step(self, epoch, step, global_step, loss, loss_avg, lr):
        """Log a single training step."""
        gpu0 = torch.cuda.memory_allocated(0) / 1e9 if torch.cuda.is_available() else 0
        gpu1 = torch.cuda.memory_allocated(1) / 1e9 if torch.cuda.device_count() > 1 else 0
        ts = datetime.now().isoformat()

        with open(self.step_csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                ts, epoch, step, global_step,
                f"{loss:.6f}", f"{loss_avg:.6f}", f"{lr:.8f}",
                f"{gpu0:.2f}", f"{gpu1:.2f}",
            ])

    def log_epoch(self, epoch, global_step, train_loss, lr,
                  eval_results, best_map, epoch_duration):
        """Log a full epoch summary."""
        gpu0 = torch.cuda.memory_allocated(0) / 1e9 if torch.cuda.is_available() else 0
        gpu1 = torch.cuda.memory_allocated(1) / 1e9 if torch.cuda.device_count() > 1 else 0
        vm = psutil.virtual_memory()
        ts = datetime.now().isoformat()

        # Extract eval metrics (use first split, typically coco2017/val)
        eval_data = {}
        if eval_results:
            for split_name, data in eval_results.items():
                eval_data = data
                break

        row = [
            ts, epoch, global_step,
            f"{train_loss:.6f}", f"{lr:.8f}",
            f"{eval_data.get('map', 0.0):.4f}",
            f"{eval_data.get('map50', 0.0):.4f}",
            f"{eval_data.get('map75', 0.0):.4f}",
            f"{eval_data.get('map_small', 0.0):.4f}",
            f"{eval_data.get('map_medium', 0.0):.4f}",
            f"{eval_data.get('map_large', 0.0):.4f}",
            eval_data.get("num_preds", 0),
            eval_data.get("num_gts", 0),
            f"{eval_data.get('fg_score_mean', 0.0):.6f}",
            f"{eval_data.get('fg_score_max', 0.0):.6f}",
            eval_data.get("high_conf_count", 0),
            f"{best_map:.4f}",
            f"{epoch_duration:.1f}",
            f"{gpu0:.2f}", f"{gpu1:.2f}",
            f"{vm.used / 1e9:.2f}", f"{vm.percent:.1f}",
        ]

        with open(self.epoch_csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(row)

        # Also write JSONL entry
        jsonl_entry = {
            "type": "epoch",
            "timestamp": ts,
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": train_loss,
            "lr": lr,
            "eval": eval_data,
            "best_map": best_map,
            "epoch_duration_sec": epoch_duration,
            "gpu_mem": {"gpu0_gb": gpu0, "gpu1_gb": gpu1},
            "ram": {"used_gb": vm.used / 1e9, "percent": vm.percent},
        }
        with open(self.jsonl_path, "a") as f:
            f.write(json.dumps(jsonl_entry, default=str) + "\n")

    def log_event(self, event_type, data):
        """Log an arbitrary event (e.g. 'config', 'resume', 'best_map_update')."""
        entry = {
            "type": event_type,
            "timestamp": datetime.now().isoformat(),
            **data,
        }
        with open(self.jsonl_path, "a") as f:
            f.write(json.dumps(entry, default=str) + "\n")


# ── Build model ────────────────────────────────────────────────────────────

def build_model_and_optimizer(cfg, device):
    """Build Florence model with linear projection, freeze base, create optimizer."""
    processor = AutoProcessor.from_pretrained(cfg["MODEL_ID"], trust_remote_code=True)
    num_image_tokens = processor.image_processor.image_seq_length
    base = AutoModelForCausalLM.from_pretrained(cfg["MODEL_ID"], trust_remote_code=True)
    if cfg["USE_GRAD_CHECKPOINTING"]:
        base.gradient_checkpointing_enable()

    model = FlorenceLinearProjModel(
        base, cfg, num_image_tokens=num_image_tokens,
    ).to(device)
    freeze_base(model)

    params = [
        {"params": model.linear_proj.parameters(), "lr": cfg["LR_LINEAR"]},
        {"params": model.detr.parameters(), "lr": cfg["LR_DETR"]},
    ]
    optim = torch.optim.AdamW(params, weight_decay=cfg["WEIGHT_DECAY"])
    return processor, model, optim


# ── Training loop (one epoch) ─────────────────────────────────────────────

def train_one_epoch(model, loader, optim, scheduler, scaler, cfg, epoch,
                    global_step, logger):
    """Train for one epoch. Returns (avg_loss, global_step, step_losses)."""
    model.train()
    device = cfg["DEVICE"]
    total_loss = 0.0
    num_steps = 0
    step_losses = []  # individual step losses for detailed logging
    use_amp = cfg["BF16"] and torch.cuda.is_available()

    pbar = tqdm(loader, desc=f"Epoch {epoch}", leave=True)
    for step, batch in enumerate(pbar):
        pv = batch["pixel_values"].to(device)
        gt_boxes = batch["gt_boxes"].to(device)
        gt_cls = batch["gt_cls"].to(device)

        with autocast(enabled=use_amp, dtype=torch.bfloat16 if cfg["BF16"] else torch.float16):
            loss_det = model(pv, gt_boxes, gt_cls)
            if hasattr(model, "module"):
                loss_det = loss_det.mean()
            else:
                loss_det = loss_det.mean()
            loss = cfg["LAMBDA_GROUND"] * loss_det
            loss = loss / cfg["GRAD_ACCUM"]

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (step + 1) % cfg["GRAD_ACCUM"] == 0:
            if scaler is not None:
                scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                cfg["MAX_GRAD_NORM"],
            )
            if scaler is not None:
                scaler.step(optim)
                scaler.update()
            else:
                optim.step()
            scheduler.step()
            optim.zero_grad(set_to_none=True)
            global_step += 1

        step_loss = loss.item() * cfg["GRAD_ACCUM"]
        total_loss += step_loss
        num_steps += 1
        step_losses.append(step_loss)

        if (step + 1) % cfg["LOG_EVERY"] == 0:
            avg = total_loss / num_steps
            lr = scheduler.get_last_lr()[0]
            pbar.set_postfix(loss=f"{step_loss:.4f}", avg=f"{avg:.4f}", lr=f"{lr:.2e}")

            # Log to CSV
            logger.log_step(epoch, step + 1, global_step, step_loss, avg, lr)

            # Monitor fg_score distribution periodically
            if (step + 1) % (cfg["LOG_EVERY"] * 5) == 0:
                try:
                    model_inner = model.module if hasattr(model, "module") else model
                    with torch.no_grad():
                        _logits, _pred_xyxy = model_inner.predict_boxes(pv[:2])
                        _fg = _logits[0, :, 0].sigmoid().cpu()
                        _top5 = sorted(_fg.numpy())[-5:]
                        _mean_fg = _fg.mean().item()
                        _high_conf = (_fg > 0.5).sum().item()
                        _box0 = _pred_xyxy[0, 0].cpu().numpy()
                        _box_std = _pred_xyxy[0].std(dim=0).cpu().numpy()
                        print(f"  [MONITOR] fg top5={[f'{x:.3f}' for x in _top5]}, "
                              f"mean={_mean_fg:.3f}, >0.5={_high_conf}, "
                              f"box[0]={_box0}, box_std={_box_std}")
                except Exception:
                    pass

    avg_loss = total_loss / max(num_steps, 1)
    return avg_loss, global_step, step_losses


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Florence-2 DETR NAR — Linear Projection Only — Phase 1 Training"
    )
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint .pt file")
    parser.add_argument("--resume_epoch", type=int, default=None,
                        help="Epoch to resume from")
    parser.add_argument("--skip_optim", action="store_true",
                        help="Skip loading optimizer/scheduler states (forces fresh LR)")
    args = parser.parse_args()

    # Override CFG with CLI args
    if args.resume:
        CFG["RESUME_FROM"] = args.resume
    if args.resume_epoch is not None:
        CFG["RESUME_EPOCH"] = args.resume_epoch

    torch.backends.cudnn.benchmark = True
    set_seed(CFG["SEED"])
    print_config()

    device = CFG["DEVICE"]

    # ── Initialise training logger ──
    logger = TrainingLogger(
        log_dir=CFG["LOG_DIR"],
        step_csv_name=CFG["TRAINING_LOG_CSV"],
        epoch_csv_name=CFG["EPOCH_LOG_CSV"],
        jsonl_name=CFG["TRAINING_LOG_JSON"],
    )

    # Log the full config
    logger.log_event("config", {
        "cfg": {k: str(v) for k, v in CFG.items()},
        "num_gpus": NUM_GPUS,
    })

    # ── Build model ──
    processor, model, optim = build_model_and_optimizer(CFG, device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,} / {total:,} ({100 * trainable / total:.1f}%)")

    logger.log_event("model_info", {
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": 100 * trainable / total,
    })

    # Wrap with DataParallel if multi-GPU
    num_gpus = CFG["NUM_GPUS"]
    if CFG["USE_MULTI_GPU"] and num_gpus > 1:
        model = nn.DataParallel(model)
        print(f"DataParallel enabled: {num_gpus} GPUs")

    model_inner = model.module if hasattr(model, "module") else model

    # ── Datasets ──
    log_ram("before build dataset")
    print("\n=== Checking datasets ===")
    if not check_all_datasets(CFG):
        print("ERROR: Dataset check failed! Fix paths in config.py or set DATA_ROOT env var.")
        sys.exit(1)

    print("\n=== Building train dataset ===")
    train_ds = build_datasets_for_phase(CFG, "train")
    gc.collect()
    log_ram("after train_ds")

    print("\n=== Building eval datasets ===")
    eval_ds = build_eval_datasets(CFG)
    gc.collect()
    log_ram("after eval_ds")

    # ── Resume checkpoint ──
    start_epoch = 0
    global_step = 0
    if CFG.get("RESUME_FROM") and os.path.isfile(CFG["RESUME_FROM"]):
        print(f"\nLoading checkpoint {CFG['RESUME_FROM']} ...")
        ckpt = torch.load(CFG["RESUME_FROM"], map_location="cpu", weights_only=False)
        model_inner.load_state_dict(ckpt["model_state_dict"], strict=False)
        if not args.skip_optim and "optimizer_state_dict" in ckpt:
            try:
                optim.load_state_dict(ckpt["optimizer_state_dict"])
                print("  Optimizer state loaded.")
            except Exception as e:
                print(f"  WARNING: Could not load optimizer state: {e}")
        else:
            print("  [INFO] Skipped loading Optimizer states (fresh LR).")
        start_epoch = CFG.get("RESUME_EPOCH") or (ckpt.get("epoch", -1) + 1)
        global_step = ckpt.get("global_step", 0)

        logger.log_event("resume", {
            "checkpoint": CFG["RESUME_FROM"],
            "start_epoch": start_epoch,
            "global_step": global_step,
            "skip_optim": args.skip_optim,
        })

        del ckpt
        gc.collect()
        log_ram("after load checkpoint")
        print(f"  Resumed: start_epoch={start_epoch}, global_step={global_step}")

    # ── Scheduler ──
    est_samples_per_epoch = CFG["MAX_TRAIN_SAMPLES"] * 3
    est_steps_per_epoch = est_samples_per_epoch // (CFG["BATCH_SIZE"] * CFG["GRAD_ACCUM"])
    total_steps = est_steps_per_epoch * CFG["NUM_EPOCHS"]
    scheduler = get_cosine_schedule_with_warmup(
        optim, num_warmup_steps=CFG["WARMUP_STEPS"], num_training_steps=total_steps
    )
    # Advance scheduler to correct position if resuming
    for _ in range(global_step):
        scheduler.step()

    # ── Scaler ──
    use_amp = CFG["BF16"] and torch.cuda.is_available()
    scaler = GradScaler(enabled=use_amp)

    # ── Checkpoint manager ──
    ckpt_mgr = CheckpointManager(
        CFG["OUTPUT_DIR"], name=CFG["CHECKPOINT_NAME"], keep_top_k=CFG["KEEP_TOP_K"]
    )
    # Load previous best mAP if resuming
    ckpt_mgr.load_best_map_score()

    # ── Pre-training eval ──
    print("\n" + "=" * 60)
    print("PRE-TRAINING EVALUATION")
    print("=" * 60)
    pre_results = evaluate_model(
        model, processor, eval_ds, CFG, device, max_samples=200
    )
    logger.log_event("pre_training_eval", {"results": pre_results})

    log_gpu_mem("after pre-eval")

    # ── Training loop ──
    best_loss = float("inf")
    patience = 0

    print(f"\nStarting training: epochs {start_epoch}-{CFG['NUM_EPOCHS'] - 1}, "
          f"~{est_samples_per_epoch} samples/epoch, "
          f"batch={CFG['BATCH_SIZE']} "
          f"({'DataParallel x' + str(num_gpus) if num_gpus > 1 else 'single GPU'}), "
          f"grad_accum={CFG['GRAD_ACCUM']}")

    for epoch in range(start_epoch, CFG["NUM_EPOCHS"]):
        epoch_start_time = time.time()

        # Rebuild dataset each epoch with fresh random subset
        try:
            del loader
        except NameError:
            pass
        try:
            del train_ds_epoch
        except NameError:
            pass
        gc.collect()
        log_ram(f"before rebuild ep{epoch}")

        print(f"\n--- Epoch {epoch}: rebuilding dataset "
              f"(random {CFG['MAX_TRAIN_SAMPLES']} per source) ---")
        train_ds_epoch = build_datasets_for_phase(CFG, "train")
        gc.collect()
        log_ram(f"after rebuild ep{epoch}")

        loader = DataLoader(
            train_ds_epoch,
            batch_size=CFG["BATCH_SIZE"],
            shuffle=True,
            num_workers=CFG["NUM_WORKERS"],
            collate_fn=lambda b: collate_fn(b, processor),
            pin_memory=(CFG["NUM_WORKERS"] > 0),
        )

        avg_loss, global_step, step_losses = train_one_epoch(
            model, loader, optim, scheduler, scaler, CFG, epoch,
            global_step, logger
        )
        print(f"\nEpoch {epoch} mean loss: {avg_loss:.4f}")

        # ── Save periodic checkpoint ──
        torch.cuda.empty_cache()
        ckpt_path = None
        if CFG["SAVE_EVERY_EPOCH"]:
            ckpt_path = ckpt_mgr.save(
                epoch, global_step, model_inner.state_dict(),
                optim.state_dict(), scheduler.state_dict(),
                scaler.state_dict() if scaler is not None else None,
                CFG, extra={"avg_loss": avg_loss},
            )
            print("Saved:", ckpt_path)

        # ── Evaluation ──
        eval_results = {}
        eval_every = CFG.get("EVAL_EVERY_EPOCH", 2)
        if (epoch + 1) % eval_every == 0 or epoch == CFG["NUM_EPOCHS"] - 1:
            print(f"\n--- Evaluation (epoch {epoch}) ---")
            eval_results = evaluate_model(
                model, processor, eval_ds, CFG, device,
                max_samples=CFG.get("EVAL_MAX_SAMPLES", 500),
            )

            # Check for best mAP and save if improved
            for split_name, data in eval_results.items():
                current_map = data.get("map", 0.0)
                was_best = ckpt_mgr.save_best_map(
                    epoch, global_step, current_map,
                    model_inner.state_dict(),
                    optim.state_dict(), scheduler.state_dict(),
                    scaler.state_dict() if scaler is not None else None,
                    CFG, extra={"avg_loss": avg_loss, "eval_results": eval_results},
                )
                if was_best:
                    logger.log_event("best_map_update", {
                        "epoch": epoch,
                        "map": current_map,
                        "split": split_name,
                    })

        # ── Log epoch summary ──
        epoch_duration = time.time() - epoch_start_time
        current_lr = scheduler.get_last_lr()[0]
        logger.log_epoch(
            epoch, global_step, avg_loss, current_lr,
            eval_results, ckpt_mgr.get_best_map(), epoch_duration
        )

        # Also log step-level loss statistics for this epoch
        if step_losses:
            loss_arr = np.array(step_losses)
            logger.log_event("epoch_loss_stats", {
                "epoch": epoch,
                "loss_mean": float(loss_arr.mean()),
                "loss_std": float(loss_arr.std()),
                "loss_min": float(loss_arr.min()),
                "loss_max": float(loss_arr.max()),
                "loss_median": float(np.median(loss_arr)),
                "loss_p25": float(np.percentile(loss_arr, 25)),
                "loss_p75": float(np.percentile(loss_arr, 75)),
                "num_steps": len(step_losses),
            })

        log_gpu_mem(f"end ep{epoch}")

        # ── Early stopping (by loss) ──
        if avg_loss < best_loss:
            best_loss = avg_loss
            patience = 0
        else:
            patience += 1
            if patience >= CFG["EARLY_STOP_PATIENCE"]:
                print(f"Early stopping at epoch {epoch} (patience={patience}).")
                logger.log_event("early_stop", {"epoch": epoch, "patience": patience})
                break

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Best mAP: {ckpt_mgr.get_best_map():.2f}%")
    print(f"Best loss: {best_loss:.4f}")

    # ── Post-training eval ──
    print("\n" + "=" * 60)
    print("POST-TRAINING EVALUATION")
    print("=" * 60)
    post_results = evaluate_model(
        model, processor, eval_ds, CFG, device, max_samples=500
    )
    logger.log_event("post_training_eval", {"results": post_results})

    # ── Print log file locations ──
    print("\n" + "=" * 60)
    print("  LOG FILES")
    print("=" * 60)
    print(f"  Step-level CSV:   {logger.step_csv_path}")
    print(f"  Epoch-level CSV:  {logger.epoch_csv_path}")
    print(f"  JSONL log:        {logger.jsonl_path}")
    print(f"  Checkpoints:      {CFG['OUTPUT_DIR']}")
    print(f"  Best mAP model:   {ckpt_mgr.best_map_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
