#!/usr/bin/env python3
"""
Florence-2 DETR NAR Grounding Head - Phase 1 Training Script
==============================================================
Modular training script for Linux + A5000 (24GB VRAM).
Supports multi-GPU DataParallel when 2+ GPUs detected.

Usage:
    # Default (uses config.py paths):
    python train.py

    # Override data root:
    DATA_ROOT=/path/to/data python train.py

    # Resume from checkpoint:
    python train.py --resume /path/to/checkpoint.pt --resume_epoch 10
"""
import argparse
import csv
import gc
import math
import os
import random
import sys
import time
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
from model import FlorencePhase1Model, freeze_base


# ── Seeding ────────────────────────────────────────────────────────────────

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ── RAM / VRAM logging ────────────────────────────────────────────────────

def log_ram(tag=""):
    vm = psutil.virtual_memory()
    used, total, pct = vm.used / 1e9, vm.total / 1e9, vm.percent
    bar_len = 20
    bar = "#" * int(pct // (100 / bar_len)) + "." * (bar_len - int(pct // (100 / bar_len)))
    status = "!!" if pct > 85 else ("--" if pct > 70 else "OK")
    print(f"[{status}] RAM {tag}: {used:.1f}/{total:.1f} GB ({pct:.0f}%) [{bar}]")


def log_vram(tag=""):
    """Log per-GPU VRAM usage (alloc/reserved/total)."""
    if not torch.cuda.is_available():
        return
    for i in range(torch.cuda.device_count()):
        alloc = torch.cuda.memory_allocated(i) / 1e9
        resv = torch.cuda.memory_reserved(i) / 1e9
        props = torch.cuda.get_device_properties(i)
        total = (props.total_mem if hasattr(props, "total_mem")
                 else props.total_memory) / 1e9
        print(f"  [VRAM GPU{i}] {tag}: {alloc:.1f}/{total:.1f} GB "
              f"({100 * alloc / total:.0f}%) reserved={resv:.1f} GB")


# ── Gradient norm computation ─────────────────────────────────────────────

def compute_grad_norms(model):
    """Compute per-module gradient norms for linear_proj and detr."""
    groups = {"linear_proj": model.linear_proj, "detr": model.detr}
    norms = {}
    for name, mod in groups.items():
        grads = [p.grad.data.norm(2).item() for p in mod.parameters()
                 if p.requires_grad and p.grad is not None]
        if grads:
            norms[name] = {"mean": np.mean(grads), "max": np.max(grads),
                           "n_params": len(grads)}
    return norms


# ── CSV Loggers ────────────────────────────────────────────────────────────

class CSVLogger:
    """Per-step CSV logger (training_log.csv) – logs every LOG_EVERY steps."""

    def __init__(self, output_dir, filename="training_log.csv"):
        self.path = Path(output_dir) / filename
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        self.fields = [
            "timestamp", "epoch", "step", "global_step",
            "loss_total", "loss_cap", "loss_det",
            "lr_linear", "lr_detr",
            "grad_norm_linear_proj", "grad_norm_detr",
            "fg_mean", "fg_max", "fg_gt05",
            "vram_gpu0_gb", "vram_gpu1_gb", "ram_pct", "samples_sec",
        ]
        if not self.path.exists():
            with open(self.path, "w", newline="") as f:
                csv.writer(f).writerow(self.fields)

    def log(self, row_dict):
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow([row_dict.get(k, "") for k in self.fields])


class EpochCSVLogger:
    """Per-epoch CSV logger (phase1_log.csv) – logs after each epoch eval."""

    def __init__(self, output_dir, filename="phase1_log.csv"):
        self.path = Path(output_dir) / filename
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        self.fields = [
            "epoch", "avg_loss", "avg_cap", "avg_det",
            "lr_linear", "lr_detr",
            "cur_map", "cur_ap50", "cur_ar100", "cur_cider", "best_map",
        ]
        if not self.path.exists():
            with open(self.path, "w", newline="") as f:
                csv.writer(f).writerow(self.fields)

    def log(self, row_dict):
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow([row_dict.get(k, "") for k in self.fields])


# ── Stability Monitor ─────────────────────────────────────────────────────

class StabilityMonitor:
    """Detect NaN/Inf loss and spikes relative to a rolling window."""

    def __init__(self, spike_threshold=5.0, window=50):
        self.losses = []
        self.spike_threshold = spike_threshold
        self.window = window
        self.warnings = []

    def check(self, loss_val, step, grad_norms=None):
        warnings = []
        if np.isnan(loss_val) or np.isinf(loss_val):
            warnings.append(f"⚠️  CRITICAL: NaN/Inf loss at step {step}!")
        self.losses.append(loss_val)
        if len(self.losses) > self.window:
            recent_mean = np.mean(self.losses[-self.window:])
            if loss_val > recent_mean * self.spike_threshold:
                warnings.append(
                    f"⚠️  Loss spike at step {step}: "
                    f"{loss_val:.4f} (vs mean {recent_mean:.4f})")
        if grad_norms:
            for name, info in grad_norms.items():
                if info["max"] > 10.0:
                    warnings.append(
                        f"⚠️  Gradient explosion in {name}: "
                        f"max_norm={info['max']:.2f}")
        self.warnings.extend(warnings)
        return warnings


# ── Build model ────────────────────────────────────────────────────────────

def build_model_and_optimizer(cfg, device):
    processor = AutoProcessor.from_pretrained(cfg["MODEL_ID"], trust_remote_code=True)
    num_image_tokens = processor.image_processor.image_seq_length
    base = AutoModelForCausalLM.from_pretrained(cfg["MODEL_ID"], trust_remote_code=True)
    if cfg["USE_GRAD_CHECKPOINTING"]:
        base.gradient_checkpointing_enable()
    text_hidden = base.config.text_config.d_model
    model = FlorencePhase1Model(
        base, cfg, num_image_tokens=num_image_tokens, text_hidden=text_hidden
    ).to(device)
    freeze_base(model)

    params = [
        {"params": model.linear_proj.parameters(), "lr": cfg["LR_LINEAR"], "name": "linear_proj"},
        {"params": model.detr.parameters(), "lr": cfg["LR_DETR"], "name": "detr"},
    ]
    optim = torch.optim.AdamW(params, weight_decay=cfg["WEIGHT_DECAY"])
    return processor, model, optim


# ── Training loop (one epoch) ─────────────────────────────────────────────

def train_one_epoch(model, loader, optim, scheduler, scaler, cfg, epoch,
                    global_step, csv_logger, stability_mon):
    model.train()
    device = cfg["DEVICE"]
    total_loss = 0.0
    total_cap = 0.0
    total_det = 0.0
    num_steps = 0
    use_amp = cfg["BF16"] and torch.cuda.is_available()
    ep_start = time.time()
    model_inner = model.module if hasattr(model, "module") else model
    bs = cfg["BATCH_SIZE"]

    pbar = tqdm(loader, desc=f"Epoch {epoch}", leave=True)
    for step, batch in enumerate(pbar):
        step_start = time.time()
        pv = batch["pixel_values"].to(device)
        input_ids = batch["input_ids"].to(device)
        attn_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        gt_boxes = batch["gt_boxes"].to(device)
        gt_cls = batch["gt_cls"].to(device)

        with autocast(enabled=use_amp, dtype=torch.bfloat16 if cfg["BF16"] else torch.float16):
            if hasattr(model, "module"):
                loss_cap, loss_det = model(pv, input_ids, attn_mask, labels, gt_boxes, gt_cls)
                loss_cap = loss_cap.mean()
                loss_det = loss_det.mean()
            else:
                loss_cap, loss_det = model(pv, input_ids, attn_mask, labels, gt_boxes, gt_cls)
                loss_cap = loss_cap.mean()
                loss_det = loss_det.mean()

            loss = cfg["LAMBDA_CAPTION"] * loss_cap + cfg["LAMBDA_GROUND"] * loss_det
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
        cap_val = loss_cap.item()
        det_val = loss_det.item()
        total_loss += step_loss
        total_cap += cap_val
        total_det += det_val
        num_steps += 1

        # ---- Per-step logging (tqdm bar) ----
        if (step + 1) % cfg["LOG_EVERY"] == 0:
            avg = total_loss / num_steps
            elapsed = time.time() - step_start
            sps = bs / max(elapsed, 0.001)
            lr_dict = {pg.get("name", f"g{i}"): pg["lr"]
                       for i, pg in enumerate(optim.param_groups)}
            pbar.set_postfix(
                loss=f"{step_loss:.4f}", cap=f"{cap_val:.4f}",
                det=f"{det_val:.4f}", avg=f"{avg:.4f}",
                lr=f"{lr_dict.get('detr', 0):.2e}",
                sps=f"{sps:.0f}")

        # ---- Gradient norms (every LOG_GRAD_EVERY steps) ----
        grad_norms = None
        if (step + 1) % cfg.get("LOG_GRAD_EVERY", 100) == 0:
            grad_norms = compute_grad_norms(model_inner)
            parts = [f"{k}:{v['mean']:.4f}(max={v['max']:.4f})"
                     for k, v in grad_norms.items()]
            print(f"  [GRAD] step {step + 1}: {', '.join(parts)}")

        # ---- Stability check ----
        if (step + 1) % cfg["LOG_EVERY"] == 0:
            warnings = stability_mon.check(step_loss, global_step, grad_norms)
            for w in warnings:
                print(f"  {w}")

        # ---- VRAM logging ----
        if (step + 1) % cfg.get("LOG_VRAM_EVERY", 200) == 0:
            log_vram(f"ep{epoch} step{step + 1}")

        # ---- Monitor fg_score distribution (quick inference) ----
        if (step + 1) % (cfg["LOG_EVERY"] * 5) == 0:
            try:
                with torch.no_grad():
                    _logits, _pred_xyxy = model_inner.predict_boxes(pv[:2])
                    _fg = _logits[0, :, 0].sigmoid().cpu()
                    _top5 = sorted(_fg.numpy())[-5:]
                    _mean_fg = _fg.mean().item()
                    _max_fg = _fg.max().item()
                    _high_conf = (_fg > 0.5).sum().item()
                    _box0 = _pred_xyxy[0, 0].cpu().numpy()
                    _box_std = _pred_xyxy[0].std(dim=0).cpu().numpy()
                    print(f"  [MONITOR] fg top5={[f'{x:.3f}' for x in _top5]}, "
                          f"mean={_mean_fg:.3f}, >0.5={_high_conf}, "
                          f"box[0]={_box0}, box_std={_box_std}")
            except Exception:
                pass
            fg_mean_log = _mean_fg if '_mean_fg' in dir() else ""
            fg_max_log = _max_fg if '_max_fg' in dir() else ""
            fg_gt05_log = _high_conf if '_high_conf' in dir() else ""
        else:
            fg_mean_log = ""
            fg_max_log = ""
            fg_gt05_log = ""

        # ---- CSV per-step logging ----
        if cfg.get("LOG_CSV") and csv_logger and (step + 1) % cfg["LOG_EVERY"] == 0:
            lr_dict = {pg.get("name", f"g{i}"): pg["lr"]
                       for i, pg in enumerate(optim.param_groups)}
            gn = grad_norms or {}
            # VRAM snapshot for CSV
            vram_gpu0 = ""
            vram_gpu1 = ""
            if torch.cuda.is_available():
                vram_gpu0 = f"{torch.cuda.memory_allocated(0) / 1e9:.2f}"
                if torch.cuda.device_count() > 1:
                    vram_gpu1 = f"{torch.cuda.memory_allocated(1) / 1e9:.2f}"
            csv_logger.log({
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "epoch": epoch,
                "step": step + 1,
                "global_step": global_step,
                "loss_total": f"{step_loss:.4f}",
                "loss_cap": f"{cap_val:.4f}",
                "loss_det": f"{det_val:.4f}",
                "lr_linear": f"{lr_dict.get('linear_proj', 0):.2e}",
                "lr_detr": f"{lr_dict.get('detr', 0):.2e}",
                "grad_norm_linear_proj": (
                    f"{gn.get('linear_proj', {}).get('mean', '')}" if gn else ""),
                "grad_norm_detr": (
                    f"{gn.get('detr', {}).get('mean', '')}" if gn else ""),
                "fg_mean": fg_mean_log,
                "fg_max": fg_max_log,
                "fg_gt05": fg_gt05_log,
                "vram_gpu0_gb": vram_gpu0,
                "vram_gpu1_gb": vram_gpu1,
                "ram_pct": f"{psutil.virtual_memory().percent:.0f}",
                "samples_sec": f"{bs / max(time.time() - step_start, 0.001):.0f}",
            })

    ep_time = time.time() - ep_start
    avg_loss = total_loss / max(num_steps, 1)
    avg_cap = total_cap / max(num_steps, 1)
    avg_det = total_det / max(num_steps, 1)
    print(f"\n  Epoch {epoch} time: {ep_time / 60:.1f} min, "
          f"{num_steps * bs / ep_time:.0f} samples/sec")

    # Return last lr_dict for epoch logging
    lr_dict = {pg.get("name", f"g{i}"): pg["lr"]
               for i, pg in enumerate(optim.param_groups)}
    return avg_loss, avg_cap, avg_det, global_step, lr_dict


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Florence-2 DETR NAR Phase 1 Training")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pt file")
    parser.add_argument("--resume_epoch", type=int, default=None, help="Epoch to resume from")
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

    # ---- Build model ----
    processor, model, optim = build_model_and_optimizer(CFG, device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,} / {total:,} ({100 * trainable / total:.1f}%)")

    # Wrap with DataParallel if multi-GPU
    num_gpus = CFG["NUM_GPUS"]
    if CFG["USE_MULTI_GPU"] and num_gpus > 1:
        model = nn.DataParallel(model)
        print(f"DataParallel enabled: {num_gpus} GPUs")

    model_inner = model.module if hasattr(model, "module") else model

    # ---- Datasets ----
    log_ram("before build dataset")
    log_vram("before build dataset")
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

    # ---- Resume checkpoint ----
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
        del ckpt
        gc.collect()
        log_ram("after load checkpoint")
        print(f"  Resumed: start_epoch={start_epoch}, global_step={global_step}")

    # ---- Scheduler ----
    est_samples_per_epoch = CFG["MAX_TRAIN_SAMPLES"] * 3
    est_steps_per_epoch = est_samples_per_epoch // (CFG["BATCH_SIZE"] * CFG["GRAD_ACCUM"])
    total_steps = est_steps_per_epoch * CFG["NUM_EPOCHS"]
    scheduler = get_cosine_schedule_with_warmup(
        optim, num_warmup_steps=CFG["WARMUP_STEPS"], num_training_steps=total_steps
    )
    # Advance scheduler to correct position if resuming
    for _ in range(global_step):
        scheduler.step()

    # ---- Scaler ----
    use_amp = CFG["BF16"] and torch.cuda.is_available()
    scaler = GradScaler(enabled=use_amp)

    # ---- Checkpoint manager ----
    ckpt_mgr = CheckpointManager(
        CFG["OUTPUT_DIR"], name=CFG["CHECKPOINT_NAME"], keep_top_k=CFG["KEEP_TOP_K"]
    )

    # ---- CSV loggers ----
    csv_logger = CSVLogger(CFG["OUTPUT_DIR"]) if CFG.get("LOG_CSV") else None
    epoch_csv_logger = EpochCSVLogger(CFG["OUTPUT_DIR"])
    stability_mon = StabilityMonitor()

    # ---- Pre-training eval ----
    print("\n" + "=" * 60)
    print("PRE-TRAINING EVALUATION")
    print("=" * 60)
    log_vram("pre-eval")
    pre_results = evaluate_model(model, processor, eval_ds, CFG, device, max_samples=200)

    # ---- Training loop ----
    best_map = 0.0
    best_metric = float("inf")
    patience = 0

    print(f"\nStarting training: epochs {start_epoch}-{CFG['NUM_EPOCHS'] - 1}, "
          f"~{est_samples_per_epoch} samples/epoch, "
          f"batch={CFG['BATCH_SIZE']} "
          f"({'DataParallel x' + str(num_gpus) if num_gpus > 1 else 'single GPU'}), "
          f"grad_accum={CFG['GRAD_ACCUM']}")

    for epoch in range(start_epoch, CFG["NUM_EPOCHS"]):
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
            drop_last=True,  # Fix: prevent partial-batch gradient spill with GRAD_ACCUM > 1
        )

        avg_loss, avg_cap, avg_det, global_step, lr_dict = train_one_epoch(
            model, loader, optim, scheduler, scaler, CFG, epoch, global_step,
            csv_logger, stability_mon,
        )
        print(f"\nEpoch {epoch} — total={avg_loss:.4f}, cap={avg_cap:.4f}, "
              f"det={avg_det:.4f}")

        # Save checkpoint
        torch.cuda.empty_cache()
        if CFG["SAVE_EVERY_EPOCH"]:
            path = ckpt_mgr.save(
                epoch, global_step, model_inner.state_dict(),
                optim.state_dict(), scheduler.state_dict(),
                scaler.state_dict() if scaler is not None else None,
                CFG, extra={"avg_loss": avg_loss, "avg_cap": avg_cap,
                            "avg_det": avg_det},
            )
            print("Saved:", path)

        # Mid-training eval every 2 epochs
        cur_map = 0.0
        cur_ap50 = 0.0
        cur_ar100 = 0.0
        cur_cider = 0.0

        if (epoch + 1) % 2 == 0 or epoch == CFG["NUM_EPOCHS"] - 1:
            print(f"\n--- Mid-training eval (epoch {epoch}) ---")
            log_vram(f"pre-eval ep{epoch}")
            mid_results = evaluate_model(
                model, processor, eval_ds, CFG, device,
                max_samples=200, eval_captioning=False,
            )
            if mid_results:
                first_res = list(mid_results.values())[0]
                cur_map = first_res.get("map", 0.0)
                cur_ap50 = first_res.get("ap50", 0.0)
                cur_ar100 = first_res.get("ar100", 0.0)
                cur_cider = first_res.get("cider", 0.0)

            if cur_map > best_map:
                best_map = cur_map
                print(f"  ✅ New best mAP: {best_map:.2f}")

        # ---- Epoch CSV logging ----
        epoch_csv_logger.log({
            "epoch": epoch,
            "avg_loss": f"{avg_loss:.4f}",
            "avg_cap": f"{avg_cap:.4f}",
            "avg_det": f"{avg_det:.4f}",
            "lr_linear": f"{lr_dict.get('linear_proj', 0):.2e}",
            "lr_detr": f"{lr_dict.get('detr', 0):.2e}",
            "cur_map": f"{cur_map:.2f}",
            "cur_ap50": f"{cur_ap50:.2f}",
            "cur_ar100": f"{cur_ar100:.2f}",
            "cur_cider": f"{cur_cider:.2f}",
            "best_map": f"{best_map:.2f}",
        })

        # Early stopping by loss
        if avg_loss < best_metric:
            best_metric = avg_loss
            patience = 0
        else:
            patience += 1
            if patience >= CFG["EARLY_STOP_PATIENCE"]:
                print("Early stopping.")
                break

    print("\nPhase 1 training finished.")

    # ---- Post-training eval ----
    print("\n" + "=" * 60)
    print("POST-TRAINING EVALUATION")
    print("=" * 60)
    log_vram("post-eval")
    post_results = evaluate_model(model, processor, eval_ds, CFG, device, max_samples=500)

    # ---- Summary ----
    if stability_mon.warnings:
        print(f"\n⚠️  {len(stability_mon.warnings)} stability warnings:")
        for w in stability_mon.warnings[-10:]:
            print(f"    {w}")
    else:
        print("\n✅ Training completed with no stability warnings.")

    if csv_logger:
        print(f"\n📊 Per-step log: {csv_logger.path}")
    print(f"📊 Epoch log:    {epoch_csv_logger.path}")


if __name__ == "__main__":
    main()
