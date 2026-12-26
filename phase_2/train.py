"""
Florence-2 DETR NAR — Phase 2 Training (DDP)
==============================================
Usage:
    torchrun --nproc_per_node=2 train.py
    torchrun --nproc_per_node=2 train.py --phase1_ckpt /path/to/phase1.pt
    torchrun --nproc_per_node=2 train.py --resume /path/to/ckpt.pt --resume_epoch 5

Checkpointing:
    - Epoch checkpoints: OUTPUT_DIR/phase2_florence_detr_epXXX_stepYYY.pt (keep_top_k=3)
    - Best checkpoint:   OUTPUT_DIR/best_phase2.pth  ← written whenever mAP improves
"""
import argparse, csv, gc, os, random, sys, time
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import ConcatDataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor, get_cosine_schedule_with_warmup

from checkpoint import CheckpointManager
from config import CFG, get_unfreeze_stage, get_batch_size_for_stage, print_config
from datasets import (
    build_eval_dataset, build_train_dataset, build_hf_dataset_cache, collate_fn,
    HFCaptioningDataset,
)
from evaluate import evaluate_model
from model import FlorenceModel, apply_unfreeze_stage, build_phase2_optimizer
from visualize import visualize_predictions


# ── Helpers ───────────────────────────────────────────────────────────────

def is_main(): return not dist.is_initialized() or dist.get_rank() == 0
def local_rank(): return int(os.environ.get("LOCAL_RANK", 0))
def world_size(): return dist.get_world_size() if dist.is_initialized() else 1

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def log_ram(tag=""):
    if not is_main(): return
    vm = psutil.virtual_memory()
    u, t, p = vm.used/1e9, vm.total/1e9, vm.percent
    bl = 20; bar = "#"*int(p//(100/bl)) + "."*(bl - int(p//(100/bl)))
    st = "!!" if p > 85 else ("--" if p > 70 else "OK")
    print(f"[{st}] RAM {tag}: {u:.1f}/{t:.1f} GB ({p:.0f}%) [{bar}]")

def log_vram(tag=""):
    if not is_main() or not torch.cuda.is_available(): return
    for i in range(torch.cuda.device_count()):
        alloc = torch.cuda.memory_allocated(i) / 1e9
        resv = torch.cuda.memory_reserved(i) / 1e9
        total = torch.cuda.get_device_properties(i).total_mem / 1e9 if hasattr(torch.cuda.get_device_properties(i), 'total_mem') else torch.cuda.get_device_properties(i).total_memory / 1e9
        print(f"  [VRAM GPU{i}] {tag}: {alloc:.1f}/{total:.1f} GB ({100*alloc/total:.0f}%) reserved={resv:.1f} GB")

def compute_grad_norms(model):
    groups = {"detr": model.detr, "linear": model.linear_proj,
              "adapter": model.bart_adapter, "davit": model.florence.vision_tower,
              "bart": model.florence.language_model}
    norms = {}
    for name, mod in groups.items():
        grads = [p.grad.data.norm(2).item() for p in mod.parameters()
                 if p.requires_grad and p.grad is not None]
        if grads:
            norms[name] = {"mean": np.mean(grads), "max": np.max(grads), "n_params": len(grads)}
    return norms


class CSVLogger:
    def __init__(self, output_dir, filename="training_log.csv"):
        self.path = Path(output_dir) / filename
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        self.fields = [
            "timestamp", "epoch", "step", "global_step", "stage",
            "loss_total", "loss_cap", "loss_det",
            "lr_detr", "lr_davit", "lr_bart",
            "grad_norm_detr", "grad_norm_davit", "grad_norm_bart",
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
    def __init__(self, output_dir, filename="phase2_log.csv"):
        self.path = Path(output_dir) / filename
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        self.fields = [
            "epoch", "avg_loss", "avg_cap", "avg_det",
            "lr_linear", "lr_detr",
            "cur_map", "cur_ap50", "cur_ar100", "cur_cider", "best_map"
        ]
        if not self.path.exists():
            with open(self.path, "w", newline="") as f:
                csv.writer(f).writerow(self.fields)
    def log(self, row_dict):
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow([row_dict.get(k, "") for k in self.fields])



class StabilityMonitor:
    def __init__(self, spike_threshold=5.0, window=50):
        self.losses = []; self.spike_threshold = spike_threshold
        self.window = window; self.warnings = []
    def check(self, loss_val, step, grad_norms=None):
        warnings = []
        if np.isnan(loss_val) or np.isinf(loss_val):
            warnings.append(f"⚠️  CRITICAL: NaN/Inf loss at step {step}!")
        self.losses.append(loss_val)
        if len(self.losses) > self.window:
            recent_mean = np.mean(self.losses[-self.window:])
            if loss_val > recent_mean * self.spike_threshold:
                warnings.append(f"⚠️  Loss spike at step {step}: {loss_val:.4f} (vs mean {recent_mean:.4f})")
        if grad_norms:
            for name, info in grad_norms.items():
                if info["max"] > 10.0:
                    warnings.append(f"⚠️  Gradient explosion in {name}: max_norm={info['max']:.2f}")
        self.warnings.extend(warnings)
        return warnings


# ── HF Dataset Pre-Cache (must run BEFORE DDP init) ──────────────────────

def _prepare_hf_caches(cfg):
    """
    Download and cache all HuggingFace captioning datasets to pickle files.
    Must be called on rank 0 BEFORE dist.init_process_group().
    Returns the cache directory path (set into cfg["HF_CACHE_DIR"]).

    If a download fails, training continues without that dataset.
    Run `python download_hf_datasets.py` for a dedicated download tool with
    retries, proxy support, and mirror support.
    """
    hf_items = cfg.get("HF_CAPTIONING_DATASETS", [])
    if not hf_items:
        return ""

    cache_dir = Path(cfg["OUTPUT_DIR"]) / "hf_dataset_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n  [HF cache] Cache dir: {cache_dir.resolve()}")

    failed = []
    for item in hf_items:
        name = item.get("name", "hf_dataset")
        cache_file = cache_dir / f"{name}.pkl"
        if cache_file.exists():
            size_mb = cache_file.stat().st_size / 1e6
            print(f"  [HF cache] {name}: already cached ({size_mb:.0f} MB) -> {cache_file.name}")
        else:
            ok = build_hf_dataset_cache(item, cache_file)
            if not ok:
                failed.append(name)

    if failed:
        print(f"\n  WARNING: HF cache FAILED for: {failed}")
        print(f"  Training will skip these datasets.")
        print(f"  To pre-download with retry/proxy support, run:")
        print(f"    python download_hf_datasets.py --output_dir {cfg['OUTPUT_DIR']}")
        print(f"    # China/slow network: python download_hf_datasets.py --hf_endpoint https://hf-mirror.com")

    return str(cache_dir)


# ── Training Summary ──────────────────────────────────────────────────────

def print_training_summary(cfg, train_ds, eval_ds, start_epoch, global_step,
                           current_stage, bs_per_gpu, grad_accum, total_steps, spe):
    """Print a comprehensive summary of datasets and training setup before loop."""
    W = 70
    def sep(c="="): print(c * W)
    def row(label, value): print(f"  {label:<28} {value}")

    sep()
    print("  TRAINING SUMMARY  (Phase 2 — Florence-2 DETR NAR)")
    sep()

    # ── Hardware ───────────────────────────────────────────────────────
    print("\n  ■ Hardware")
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        alloc = torch.cuda.memory_allocated(i) / 1e9
        total_vram = p.total_memory / 1e9
        row(f"  GPU {i}: {p.name}",
            f"{total_vram:.0f} GB VRAM | alloc={alloc:.2f} GB")

    # ── Checkpoints ─────────────────────────────────────────────────
    print("\n  ■ Checkpoints")
    p1 = cfg.get("PHASE1_CKPT", "")
    p1_ok = os.path.isfile(p1) if p1 else False
    row("  Phase 1 ckpt", f"{'OK' if p1_ok else 'NOT FOUND'}: {p1}")

    resume = cfg.get("RESUME_FROM", "")
    if resume:
        row("  Resume from", f"{resume} (epoch {start_epoch}, step {global_step})")
    else:
        row("  Resume from", "(none — fresh start)")

    out_dir = Path(cfg["OUTPUT_DIR"])
    row("  Output dir", str(out_dir))
    row("  Epoch checkpoints", f"keep top-{cfg['KEEP_TOP_K']} → {out_dir / (cfg['CHECKPOINT_NAME']+'_epXXX.pt')}")
    row("  Best checkpoint",   str(out_dir / cfg.get('BEST_CKPT_NAME', 'best_phase2.pth')))

    # ── Datasets ────────────────────────────────────────────────────
    print("\n  ■ Training Datasets")
    sub_datasets = list(train_ds.datasets) if hasattr(train_ds, 'datasets') else [train_ds]
    total_train = sum(len(d) for d in sub_datasets)
    for d in sub_datasets:
        name = type(d).__name__
        src  = getattr(d, 'name', getattr(d, 'dataset_path', ''))
        row(f"    {name}", f"{len(d):>7,} samples" + (f" [{src}]" if src else ""))
    row("  TOTAL train", f"{total_train:>7,} samples")

    print("\n  ■ Eval Datasets")
    for split, ds in eval_ds.items():
        row(f"    {split}", f"{len(ds):>7,} samples")

    # ── Training Schedule ────────────────────────────────────────────
    print("\n  ■ Training Schedule")
    eff_bs = bs_per_gpu * world_size() * grad_accum
    row("  Start epoch / global step", f"ep {start_epoch} / step {global_step}")
    row("  Total epochs",             cfg['NUM_EPOCHS'])
    row("  Current stage",            f"{current_stage} — {cfg['UNFREEZE_SCHEDULE'].get(0,{}).get('desc','')}")
    row("  Batch per GPU",            bs_per_gpu)
    row("  Grad accum steps",         grad_accum)
    row("  Effective batch size",      f"{eff_bs} ({bs_per_gpu} × {world_size()} GPUs × {grad_accum} accum)")
    row("  Steps / epoch",            spe)
    row("  Total steps",              total_steps)
    row("  Warmup steps",             cfg['WARMUP_STEPS'])
    row("  LR DETR",                  cfg['LR_DETR'])
    row("  LR DaViT",                 cfg['LR_DAVIT'])
    row("  LR BART dec",              cfg['LR_BART_DEC'])
    row("  Lambda cap / ground",      f"{cfg['LAMBDA_CAPTION']} / {cfg['LAMBDA_GROUND']}")
    row("  BF16 / grad ckpt",         f"{cfg['BF16']} / {cfg['USE_GRAD_CHECKPOINTING']}")
    row("  Early stop patience",      cfg['EARLY_STOP_PATIENCE'])

    sep()
    print()


def build_model(cfg, device):
    processor = AutoProcessor.from_pretrained(cfg["MODEL_ID"], trust_remote_code=True)
    nit = processor.image_processor.image_seq_length
    base = AutoModelForCausalLM.from_pretrained(cfg["MODEL_ID"], trust_remote_code=True)
    th = base.config.text_config.d_model
    model = FlorenceModel(base, cfg, num_image_tokens=nit, text_hidden=th).to(device)

    # Load Phase 1 checkpoint
    p1 = cfg.get("PHASE1_CKPT")
    if p1 and os.path.isfile(p1):
        if is_main():
            print(f"\n{'='*60}")
            print(f"  ✅ Loading Phase 1 checkpoint: {p1}")
            print(f"{'='*60}")
        ckpt = torch.load(p1, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
        if is_main():
            if missing:    print(f"  Missing keys  ({len(missing)}): {missing[:5]}{'...' if len(missing)>5 else ''}")
            if unexpected: print(f"  Unexpected keys ({len(unexpected)}): {unexpected[:5]}{'...' if len(unexpected)>5 else ''}")
            print(f"  Phase 1 weights loaded successfully.")
        del ckpt; gc.collect()
    elif is_main():
        print(f"\n{'='*60}")
        print(f"  ⚠️  WARNING: Phase 1 checkpoint NOT found!")
        print(f"  Path tried: {p1!r}")
        print(f"  Training will start from Florence-2 pretrained weights only.")
        print(f"  To fix: set PHASE1_CKPT env var or pass --phase1_ckpt <path>")
        print(f"{'='*60}")

    # Apply Stage 1 unfreezing
    if is_main(): print(f"\n  Applying initial unfreeze stage (Stage 1)...")
    stage_cfg = get_unfreeze_stage(0)
    apply_unfreeze_stage(model, stage_cfg, cfg, rebuild_optimizer=False)
    optimizer = build_phase2_optimizer(model, cfg)
    return processor, model, optimizer


# ── Training Loop ─────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optim, scheduler, scaler, cfg, epoch,
                    global_step, csv_logger, stability_mon, current_stage,
                    grad_accum):
    model.train()
    device = torch.device(f"cuda:{local_rank()}")
    t_loss = t_cap = t_det = 0.0; n_steps = 0
    use_amp = cfg["BF16"] and torch.cuda.is_available()
    ep_start = time.time()
    model_inner = model.module if hasattr(model, "module") else model
    bs = cfg["BATCH_SIZE_PER_GPU"].get(current_stage, 10)

    pbar = tqdm(loader, desc=f"Epoch {epoch} [S{current_stage}]", leave=True,
                disable=not is_main())

    for step, batch in enumerate(pbar):
        step_start = time.time()
        pv = batch["pixel_values"].to(device)
        iid = batch["input_ids"].to(device)
        am = batch["attention_mask"].to(device)
        lb = batch["labels"].to(device)
        gb = batch["gt_boxes"].to(device)
        gc_ = batch["gt_cls"].to(device)

        with autocast(enabled=use_amp, dtype=torch.bfloat16 if cfg["BF16"] else torch.float16):
            lc, ld = model(pv, iid, am, lb, gb, gc_)
            lc, ld = lc.mean(), ld.mean()
            loss = (cfg["LAMBDA_CAPTION"] * lc + cfg["LAMBDA_GROUND"] * ld) / grad_accum

        if step == 0 and is_main():
            sources = batch.get("sources", [])
            src_counts = {}
            for s in sources: src_counts[s] = src_counts.get(s, 0) + 1
            print(f"  [DEBUG] step0: cap={lc.item():.4f}, det={ld.item():.4f}, "
                  f"sources={src_counts}, labels_unique={lb.unique()[:8].tolist()}")

        if scaler is not None: scaler.scale(loss).backward()
        else: loss.backward()

        if (step + 1) % grad_accum == 0:
            if scaler: scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], cfg["MAX_GRAD_NORM"])
            if scaler: scaler.step(optim); scaler.update()
            else: optim.step()
            scheduler.step()
            optim.zero_grad(set_to_none=True)
            global_step += 1

        sl = loss.item() * grad_accum
        t_loss += sl; t_cap += lc.item(); t_det += ld.item(); n_steps += 1

        if is_main() and (step + 1) % cfg["LOG_EVERY"] == 0:
            elapsed = time.time() - step_start
            sps = bs * world_size() / max(elapsed, 0.001)
            pbar.set_postfix(loss=f"{sl:.3f}", cap=f"{t_cap/n_steps:.3f}",
                             det=f"{t_det/n_steps:.3f}",
                             lr=f"{scheduler.get_last_lr()[0]:.1e}", sps=f"{sps:.0f}")

        grad_norms = None
        if is_main() and (step + 1) % cfg.get("LOG_GRAD_EVERY", 100) == 0:
            grad_norms = compute_grad_norms(model_inner)
            parts = [f"{k}:{v['mean']:.4f}(max={v['max']:.4f})" for k, v in grad_norms.items()]
            print(f"  [GRAD] step {step+1}: {', '.join(parts)}")

        if is_main() and (step + 1) % cfg["LOG_EVERY"] == 0:
            warnings = stability_mon.check(sl, global_step, grad_norms)
            for w in warnings: print(f"  {w}")

        if is_main() and (step + 1) % cfg.get("LOG_VRAM_EVERY", 200) == 0:
            log_vram(f"ep{epoch} step{step+1}")

        if is_main() and (step + 1) % (cfg["LOG_EVERY"] * 5) == 0:
            try:
                has_fg = (gc_[:, 0] >= 0)
                fg_idx = has_fg.nonzero(as_tuple=True)[0][:2] if has_fg.any() else torch.arange(min(2, pv.size(0)))
                pv_mon = pv[fg_idx]
                with torch.no_grad():
                    _l, _ = model_inner.predict_boxes(pv_mon)
                    fg = _l[0,:,0].sigmoid().cpu()
                    print(f"  [MON] fg top5={[f'{x:.3f}' for x in sorted(fg.numpy())[-5:]]}, "
                          f"mean={fg.mean().item():.3f}, >0.5={int((fg > 0.5).sum())}")
            except Exception: pass

        if is_main() and cfg.get("LOG_CSV") and (step + 1) % cfg["LOG_EVERY"] == 0:
            lr_dict = {pg.get("name", f"g{i}"): pg["lr"] for i, pg in enumerate(optim.param_groups)}
            gn = grad_norms or {}
            csv_logger.log({
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "epoch": epoch, "step": step + 1, "global_step": global_step,
                "stage": current_stage, "loss_total": f"{sl:.4f}",
                "loss_cap": f"{lc.item():.4f}", "loss_det": f"{ld.item():.4f}",
                "lr_detr": f"{lr_dict.get('detr', 0):.2e}",
                "lr_davit": f"{lr_dict.get('davit', 0):.2e}",
                "lr_bart": f"{lr_dict.get('bart', 0):.2e}",
                "grad_norm_detr": f"{gn.get('detr', {}).get('mean', '')}" if gn else "",
                "grad_norm_davit": f"{gn.get('davit', {}).get('mean', '')}" if gn else "",
                "grad_norm_bart": f"{gn.get('bart', {}).get('mean', '')}" if gn else "",
                "ram_pct": f"{psutil.virtual_memory().percent:.0f}",
            })

    ep_time = time.time() - ep_start
    if is_main():
        print(f"\n  Epoch {epoch} time: {ep_time/60:.1f} min, "
              f"{n_steps * bs * world_size() / ep_time:.0f} samples/sec")
    # Return last lr_dict for epoch logging
    lr_dict = {pg.get("name", f"g{i}"): pg["lr"] for i, pg in enumerate(optim.param_groups)}
    return t_loss/max(n_steps,1), t_cap/max(n_steps,1), t_det/max(n_steps,1), global_step, lr_dict


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Phase 2 Training (DDP)")
    parser.add_argument("--phase1_ckpt", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--resume_epoch", type=int, default=None)
    parser.add_argument("--skip_optim", action="store_true")
    args = parser.parse_args()

    if args.phase1_ckpt: CFG["PHASE1_CKPT"] = args.phase1_ckpt
    if args.resume: CFG["RESUME_FROM"] = args.resume
    if args.resume_epoch is not None: CFG["RESUME_EPOCH"] = args.resume_epoch

    # ── DDP init ──
    lr = local_rank()
    use_ddp = torch.cuda.device_count() > 1 and "LOCAL_RANK" in os.environ

    # ── HF Dataset pre-cache (rank 0 only, BEFORE DDP init) ──────────────
    # HuggingFace datasets use multiprocessing RLocks that cannot be created
    # in DDP spawned processes.  We download + pickle on rank 0 first.
    if lr == 0:  # local rank 0, always runs before DDP barrier
        print("\n=== Pre-caching HuggingFace datasets (rank 0) ===")
        hf_cache_dir = _prepare_hf_caches(CFG)
        if hf_cache_dir:
            CFG["HF_CACHE_DIR"] = hf_cache_dir

    if use_ddp:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(lr)
        dist.barrier()  # wait for rank 0 to finish caching
        # Broadcast HF_CACHE_DIR from rank 0 so all ranks use the same cache
        if lr != 0:
            # Non-zero ranks derive cache dir from output dir (same formula)
            hf_cache_dir = str(Path(CFG["OUTPUT_DIR"]) / "hf_dataset_cache")
            if Path(hf_cache_dir).exists():
                CFG["HF_CACHE_DIR"] = hf_cache_dir
    device = torch.device(f"cuda:{lr}")
    CFG["DEVICE"] = device

    # ── A5000 GPU Optimizations ────────────────────────────────────
    torch.backends.cudnn.benchmark = True
    # TF32 on A5000 (Ampere): ~3× faster matmul with negligible accuracy loss
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    set_seed(CFG["SEED"] + lr)
    if is_main(): print_config()

    processor, model, optim = build_model(CFG, device)

    # Wrap with DDP
    if use_ddp:
        model = DDP(model, device_ids=[lr], output_device=lr,
                    find_unused_parameters=True)
        if is_main(): print(f"DDP: {world_size()} GPUs")
        # Fix 5: DDP verification — log from ALL ranks
        print(f"  [DDP VERIFY] rank={lr}, device=cuda:{lr}, "
              f"alloc={torch.cuda.memory_allocated(lr)/1e9:.2f} GB")
        dist.barrier()
    else:
        print(f"  [SINGLE GPU] device=cuda:{lr}")
    model_inner = model.module if hasattr(model, "module") else model

    # Datasets
    if is_main(): log_ram("before datasets")
    if is_main(): print("\n=== Building train dataset ===")
    train_ds, additional_ds_list = build_train_dataset(CFG); gc.collect()
    if is_main(): print("\n=== Building eval dataset ===")
    eval_ds = build_eval_dataset(CFG); gc.collect()
    if is_main(): log_ram("after datasets")

    # Resume
    start_epoch = 0; global_step = 0
    if CFG.get("RESUME_FROM") and os.path.isfile(CFG["RESUME_FROM"]):
        if is_main(): print(f"\nResuming Phase 2: {CFG['RESUME_FROM']}")
        ckpt = torch.load(CFG["RESUME_FROM"], map_location="cpu", weights_only=False)
        model_inner.load_state_dict(ckpt["model_state_dict"], strict=False)
        if not args.skip_optim and "optimizer_state_dict" in ckpt:
            try: optim.load_state_dict(ckpt["optimizer_state_dict"])
            except Exception as e:
                if is_main(): print(f"  WARN: optimizer load failed: {e}")
        start_epoch = CFG.get("RESUME_EPOCH") or (ckpt.get("epoch", -1) + 1)
        global_step = ckpt.get("global_step", 0)
        del ckpt; gc.collect()

    # Current stage
    current_stage_cfg = get_unfreeze_stage(start_epoch)
    current_stage = current_stage_cfg["stage"]
    bs_per_gpu, grad_accum = get_batch_size_for_stage(current_stage)

    # Scheduler
    actual_train_size = len(train_ds)
    spe = actual_train_size // (bs_per_gpu * world_size() * grad_accum)
    total_steps = spe * CFG["NUM_EPOCHS"]
    if is_main(): print(f"  Scheduler: {actual_train_size} samples, {spe} steps/ep, {total_steps} total")
    scheduler = get_cosine_schedule_with_warmup(optim, CFG["WARMUP_STEPS"], total_steps)
    for _ in range(global_step): scheduler.step()

    # Resume stage
    if start_epoch > 0:
        if is_main(): print(f"\n  Resume: applying unfreeze stage for epoch {start_epoch}")
        optim = apply_unfreeze_stage(model_inner, current_stage_cfg, CFG, rebuild_optimizer=True)
        if current_stage >= 2 and CFG["USE_GRAD_CHECKPOINTING"]:
            model_inner.enable_grad_checkpointing(True, bart=(current_stage >= 3))
        scheduler = get_cosine_schedule_with_warmup(optim, CFG["WARMUP_STEPS"], total_steps)
        for _ in range(global_step): scheduler.step()

    use_fp16_scaler = not CFG["BF16"] and torch.cuda.is_available()
    scaler = GradScaler(enabled=use_fp16_scaler) if use_fp16_scaler else None
    ckpt_mgr = CheckpointManager(CFG["OUTPUT_DIR"], CFG["CHECKPOINT_NAME"], CFG["KEEP_TOP_K"])
    csv_logger = CSVLogger(CFG["OUTPUT_DIR"]) if is_main() else None
    epoch_csv_logger = EpochCSVLogger(CFG["OUTPUT_DIR"]) if is_main() else None
    stability_mon = StabilityMonitor()

    # ── Pre-training summary (rank 0 only) ─────────────────────────────
    if is_main():
        print_training_summary(
            CFG, train_ds, eval_ds, start_epoch, global_step,
            current_stage, bs_per_gpu, grad_accum, total_steps, spe
        )

    # Pre-training eval (rank 0 only)
    if is_main():
        print("\n" + "="*60 + "\n  PRE-TRAINING EVAL\n" + "="*60)
        evaluate_model(model, processor, eval_ds, CFG, device, max_samples=500, eval_captioning=True)
        visualize_predictions(model, processor, eval_ds, CFG, device, epoch=-1,
                              num_samples=CFG["NUM_VIS_SAMPLES"], eval_captioning=True)

    if use_ddp: dist.barrier()

    # ── Training loop ─────────────────────────────────────────────────
    best_map = 0.0; patience = 0

    for epoch in range(start_epoch, CFG["NUM_EPOCHS"]):
        gc.collect()
        if is_main():
            log_ram(f"ep{epoch} start")
            print(f"\n{'='*60}\n  EPOCH {epoch}\n{'='*60}")

        # ── Stage transition ──
        new_stage_cfg = get_unfreeze_stage(epoch)
        new_stage = new_stage_cfg["stage"]
        if new_stage != current_stage:
            if is_main(): print(f"\n🔓 STAGE TRANSITION: {current_stage} → {new_stage}")
            optim = apply_unfreeze_stage(model_inner, new_stage_cfg, CFG, rebuild_optimizer=True)
            # Enable grad checkpointing for Stage 2+
            if new_stage >= 2 and CFG["USE_GRAD_CHECKPOINTING"]:
                model_inner.enable_grad_checkpointing(True, bart=(new_stage >= 3))
            # Clear GPU cache before new (heavier) stage
            torch.cuda.empty_cache()
            gc.collect()
            # Rebuild scheduler for REMAINING steps (not total) to avoid LR restart
            bs_per_gpu, grad_accum = get_batch_size_for_stage(new_stage)
            spe = actual_train_size // (bs_per_gpu * world_size() * grad_accum)
            remaining_epochs = CFG["NUM_EPOCHS"] - epoch
            remaining_steps = spe * remaining_epochs
            scheduler = get_cosine_schedule_with_warmup(optim, min(CFG["WARMUP_STEPS"], remaining_steps // 4), remaining_steps)
            # No fast-forward needed — fresh schedule starts from current epoch
            current_stage = new_stage
            current_stage_cfg = new_stage_cfg
            if is_main():
                print(f"  [STAGE {new_stage}] bs={bs_per_gpu}/gpu, accum={grad_accum}, "
                      f"eff_bs={bs_per_gpu * world_size() * grad_accum}")
                log_vram(f"after stage {new_stage} unfreeze")
            # Re-wrap DDP since parameters changed
            if use_ddp:
                model = DDP(model_inner, device_ids=[lr], output_device=lr,
                            find_unused_parameters=True)

        # ── Shard rotation + Flickr filtering ──
        if additional_ds_list:
            for ads in additional_ds_list:
                ads.set_epoch(epoch)
            all_sub = list(train_ds.datasets) if hasattr(train_ds, 'datasets') else [train_ds]
            # Fix 3: Skip Flickr when captioning is OFF (no grounding boxes = wasted batch)
            caption_enabled = current_stage_cfg.get("caption", False)
            if not caption_enabled and CFG.get("SKIP_FLICKR_NO_CAPTION", False):
                from datasets import Flickr30kDataset
                all_sub = [ds for ds in all_sub if not isinstance(ds, Flickr30kDataset)]
                if is_main(): print(f"  [FILTER] Flickr removed (caption OFF), {len(all_sub)} sub-datasets")
            train_ds_epoch = ConcatDataset(all_sub) if len(all_sub) > 1 else all_sub[0]
            actual_train_size = len(train_ds_epoch)
            if is_main(): print(f"  [Additional] Epoch dataset: {actual_train_size} total samples")
        else:
            train_ds_epoch = train_ds

        # ── DataLoader with DistributedSampler ──
        sampler = DistributedSampler(train_ds_epoch, num_replicas=world_size(),
                                     rank=lr if use_ddp else 0, shuffle=True,
                                     seed=CFG["SEED"]) if use_ddp else None
        if sampler: sampler.set_epoch(epoch)

        loader = DataLoader(
            train_ds_epoch,
            batch_size=bs_per_gpu,
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=CFG["NUM_WORKERS"],
            collate_fn=lambda b: collate_fn(
                b, processor,
                caption_loss_sources=CFG.get("CAPTION_LOSS_SOURCES",
                                              {"coco", "flickr", "nocaps", "textcaps"})
            ),
            pin_memory=True,
            drop_last=True,
            persistent_workers=(CFG["NUM_WORKERS"] > 0),
            prefetch_factor=(2 if CFG["NUM_WORKERS"] > 0 else None),
        )

        avg_loss, avg_cap, avg_det, global_step, lr_dict = train_one_epoch(
            model, loader, optim, scheduler, scaler, CFG, epoch,
            global_step, csv_logger, stability_mon, current_stage, grad_accum)

        if is_main():
            print(f"\nEpoch {epoch} — total={avg_loss:.4f}, cap={avg_cap:.4f}, "
                  f"det={avg_det:.4f}, stage={current_stage}")

        torch.cuda.empty_cache()

        # Save (rank 0 only)
        if is_main() and CFG["SAVE_EVERY_EPOCH"]:
            path = ckpt_mgr.save(epoch, global_step, model_inner.state_dict(),
                                 optim.state_dict(), scheduler.state_dict(),
                                 scaler.state_dict() if scaler else None, CFG,
                                 extra={"avg_loss": avg_loss, "avg_cap": avg_cap,
                                        "avg_det": avg_det, "stage": current_stage})
            print("Saved:", path)

        # Eval (rank 0)
        cur_map = 0.0
        cur_ap50 = 0.0
        cur_ar100 = 0.0
        cur_cider = 0.0
        should_stop = torch.tensor(0, dtype=torch.int, device=device)

        if is_main():
            print(f"\n--- Eval + Vis (epoch {epoch}) ---")
            mid = evaluate_model(model, processor, eval_ds, CFG, device,
                                 max_samples=1000, eval_captioning=True)
            visualize_predictions(model, processor, eval_ds, CFG, device, epoch=epoch,
                                  num_samples=CFG["NUM_VIS_SAMPLES"], eval_captioning=True)
            
            if mid:
                cur_res = list(mid.values())[0] # assuming one split
                cur_map = cur_res.get("map", 0.0)
                cur_ap50 = cur_res.get("ap50", 0.0)
                cur_ar100 = cur_res.get("ar100", 0.0)
                cur_cider = cur_res.get("cider", 0.0)

            if cur_map > best_map:
                best_map = cur_map; patience = 0
                # ── Save best_phase2.pth (never deleted by keep_top_k) ──
                best_path = ckpt_mgr.save_best(
                    epoch, global_step,
                    model_inner.state_dict(),
                    optim.state_dict(),
                    scheduler.state_dict(),
                    scaler.state_dict() if scaler else None,
                    CFG,
                    best_name=CFG.get("BEST_CKPT_NAME", "best_phase2.pth"),
                    extra={"best_map": best_map, "cur_ap50": cur_ap50,
                           "cur_cider": cur_cider, "epoch": epoch},
                )
                print(f"  ✅ New best mAP: {best_map:.4f} (AP50={cur_ap50:.2f}, "
                      f"AR100={cur_ar100:.2f}, CIDEr={cur_cider:.2f})")
                print(f"  💾 Saved best checkpoint: {best_path}")
            else:
                patience += 1
                print(f"  mAP={cur_map:.2f} (best={best_map:.2f}, patience={patience}/{CFG['EARLY_STOP_PATIENCE']})")
                if patience >= CFG["EARLY_STOP_PATIENCE"]:
                    print(f"  Early stopping.")
                    should_stop += 1
        
        if is_main() and epoch_csv_logger:
            epoch_csv_logger.log({
                "epoch": epoch,
                "avg_loss": f"{avg_loss:.4f}",
                "avg_cap": f"{avg_cap:.4f}",
                "avg_det": f"{avg_det:.4f}",
                "lr_linear": f"{lr_dict.get('linear', 0):.2e}",
                "lr_detr": f"{lr_dict.get('detr', 0):.2e}",
                "cur_map": f"{cur_map:.2f}",
                "cur_ap50": f"{cur_ap50:.2f}",
                "cur_ar100": f"{cur_ar100:.2f}",
                "cur_cider": f"{cur_cider:.2f}",
                "best_map": f"{best_map:.2f}"
            })

        if use_ddp:
            dist.broadcast(should_stop, src=0)
        if should_stop.item() > 0:
            break

        if use_ddp: dist.barrier()
        del loader; gc.collect()

    # Final eval
    if is_main():
        print("\n" + "="*60 + "\n  POST-TRAINING EVAL\n" + "="*60)
        evaluate_model(model, processor, eval_ds, CFG, device, max_samples=500, eval_captioning=True)
        visualize_predictions(model, processor, eval_ds, CFG, device, epoch=999,
                              num_samples=CFG["NUM_VIS_SAMPLES"]*2, eval_captioning=True)
        if stability_mon.warnings:
            print(f"\n⚠️  {len(stability_mon.warnings)} stability warnings:")
            for w in stability_mon.warnings[-10:]: print(f"    {w}")
        else:
            print("\n✅ Training completed with no stability warnings.")
        print(f"\n📊 Training log saved to: {csv_logger.path}")
        print("\nPhase 2 training finished.")

    if use_ddp: dist.destroy_process_group()


if __name__ == "__main__":
    main()
