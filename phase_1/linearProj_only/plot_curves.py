#!/usr/bin/env python3
"""
Florence-2 DETR NAR — Linear Projection Only — Plot Training Curves
=====================================================================
Reads the CSV / JSONL logs produced by train.py and generates
publication-ready training curve plots.

Outputs (saved to LOG_DIR):
  - training_loss_curve.png     : per-step loss curve
  - epoch_loss_curve.png        : per-epoch avg loss
  - mAP_curve.png               : mAP / mAP50 / mAP75 over epochs
  - lr_schedule.png              : learning rate schedule
  - loss_distribution.png        : box-plot of loss per epoch
  - combined_dashboard.png       : multi-panel dashboard
  - fg_score_evolution.png       : foreground score evolution

Usage:
    python plot_curves.py                             # use default log dir
    python plot_curves.py --log_dir ./logs/my_run     # custom log dir
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np


def read_step_csv(path):
    """Read per-step training log CSV."""
    data = {"epoch": [], "step": [], "global_step": [], "loss": [], "loss_avg": [], "lr": []}
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                data["epoch"].append(int(row["epoch"]))
                data["step"].append(int(row["step"]))
                data["global_step"].append(int(row["global_step"]))
                data["loss"].append(float(row["loss"]))
                data["loss_avg"].append(float(row["loss_avg"]))
                data["lr"].append(float(row["lr"]))
            except (ValueError, KeyError):
                continue
    return {k: np.array(v) for k, v in data.items()}


def read_epoch_csv(path):
    """Read per-epoch summary CSV."""
    data = {
        "epoch": [], "train_loss": [], "lr": [],
        "mAP": [], "mAP50": [], "mAP75": [],
        "mAP_small": [], "mAP_medium": [], "mAP_large": [],
        "fg_score_mean": [], "fg_score_max": [],
        "high_conf_count": [], "best_mAP": [],
        "epoch_duration_sec": [],
    }
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                data["epoch"].append(int(row["epoch"]))
                data["train_loss"].append(float(row["train_loss"]))
                data["lr"].append(float(row["lr"]))
                data["mAP"].append(float(row["mAP"]))
                data["mAP50"].append(float(row["mAP50"]))
                data["mAP75"].append(float(row["mAP75"]))
                data["mAP_small"].append(float(row.get("mAP_small", 0)))
                data["mAP_medium"].append(float(row.get("mAP_medium", 0)))
                data["mAP_large"].append(float(row.get("mAP_large", 0)))
                data["fg_score_mean"].append(float(row.get("fg_score_mean", 0)))
                data["fg_score_max"].append(float(row.get("fg_score_max", 0)))
                data["high_conf_count"].append(int(row.get("high_conf_count", 0)))
                data["best_mAP"].append(float(row.get("best_mAP", 0)))
                data["epoch_duration_sec"].append(float(row.get("epoch_duration_sec", 0)))
            except (ValueError, KeyError):
                continue
    return {k: np.array(v) for k, v in data.items()}


def read_loss_stats_jsonl(path):
    """Read epoch loss distribution stats from JSONL."""
    stats = []
    with open(path, "r") as f:
        for line in f:
            try:
                entry = json.loads(line.strip())
                if entry.get("type") == "epoch_loss_stats":
                    stats.append(entry)
            except json.JSONDecodeError:
                continue
    return stats


def plot_step_loss(step_data, save_dir):
    """Plot per-step training loss curve."""
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(step_data["global_step"], step_data["loss"], alpha=0.3, color="steelblue",
            linewidth=0.5, label="Step loss")
    ax.plot(step_data["global_step"], step_data["loss_avg"], color="navy",
            linewidth=1.5, label="Running avg")
    ax.set_xlabel("Global Step")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss (Per Step)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_dir / "training_loss_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: training_loss_curve.png")


def plot_epoch_loss(epoch_data, save_dir):
    """Plot per-epoch average training loss."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(epoch_data["epoch"], epoch_data["train_loss"], "o-", color="crimson",
            linewidth=2, markersize=5, label="Train Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Average Loss")
    ax.set_title("Training Loss (Per Epoch)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_dir / "epoch_loss_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: epoch_loss_curve.png")


def plot_map_curves(epoch_data, save_dir):
    """Plot mAP progression over epochs."""
    fig, ax = plt.subplots(figsize=(10, 5))
    epochs = epoch_data["epoch"]

    # Only plot non-zero mAP values (epochs with evaluation)
    mask = epoch_data["mAP"] > 0
    if mask.any():
        ax.plot(epochs[mask], epoch_data["mAP"][mask], "o-", color="forestgreen",
                linewidth=2, markersize=6, label="mAP")
        ax.plot(epochs[mask], epoch_data["mAP50"][mask], "s--", color="dodgerblue",
                linewidth=1.5, markersize=5, label="mAP@50")
        ax.plot(epochs[mask], epoch_data["mAP75"][mask], "^--", color="darkorange",
                linewidth=1.5, markersize=5, label="mAP@75")
        ax.plot(epochs[mask], epoch_data["best_mAP"][mask], ":", color="red",
                linewidth=1.5, label="Best mAP")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("mAP (%)")
    ax.set_title("Detection mAP Over Training")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_dir / "mAP_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: mAP_curve.png")


def plot_lr_schedule(step_data, save_dir):
    """Plot learning rate schedule."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(step_data["global_step"], step_data["lr"], color="purple", linewidth=1.5)
    ax.set_xlabel("Global Step")
    ax.set_ylabel("Learning Rate")
    ax.set_title("Learning Rate Schedule")
    ax.grid(True, alpha=0.3)
    ax.ticklabel_format(style="scientific", axis="y", scilimits=(0, 0))
    fig.tight_layout()
    fig.savefig(save_dir / "lr_schedule.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: lr_schedule.png")


def plot_loss_distribution(loss_stats, save_dir):
    """Plot loss distribution (box plot) per epoch."""
    if not loss_stats:
        return
    fig, ax = plt.subplots(figsize=(12, 5))
    epochs = [s["epoch"] for s in loss_stats]
    means = [s["loss_mean"] for s in loss_stats]
    stds = [s["loss_std"] for s in loss_stats]
    mins = [s["loss_min"] for s in loss_stats]
    maxs = [s["loss_max"] for s in loss_stats]
    p25 = [s["loss_p25"] for s in loss_stats]
    p75 = [s["loss_p75"] for s in loss_stats]

    ax.fill_between(epochs, mins, maxs, alpha=0.1, color="steelblue", label="Min-Max")
    ax.fill_between(epochs, p25, p75, alpha=0.3, color="steelblue", label="P25-P75")
    ax.plot(epochs, means, "o-", color="navy", linewidth=2, markersize=4, label="Mean")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Loss Distribution Per Epoch")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_dir / "loss_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: loss_distribution.png")


def plot_fg_score_evolution(epoch_data, save_dir):
    """Plot foreground score evolution."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    mask = epoch_data["fg_score_mean"] > 0
    if mask.any():
        epochs = epoch_data["epoch"][mask]
        ax1.plot(epochs, epoch_data["fg_score_mean"][mask], "o-", color="teal",
                 linewidth=2, label="Mean FG Score")
        ax1.plot(epochs, epoch_data["fg_score_max"][mask], "s--", color="coral",
                 linewidth=1.5, label="Max FG Score")
        ax1.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5, label="Threshold 0.5")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Score")
        ax1.set_title("Foreground Score Evolution")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.bar(epochs, epoch_data["high_conf_count"][mask], color="forestgreen", alpha=0.7)
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Count")
        ax2.set_title("High-Confidence Predictions (score > 0.5)")
        ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_dir / "fg_score_evolution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: fg_score_evolution.png")


def plot_combined_dashboard(step_data, epoch_data, loss_stats, save_dir):
    """Create a multi-panel dashboard."""
    fig, axes = plt.subplots(2, 3, figsize=(20, 10))
    fig.suptitle("Training Dashboard — Linear Projection Only", fontsize=16, fontweight="bold")

    # Panel 1: Step loss
    ax = axes[0, 0]
    ax.plot(step_data["global_step"], step_data["loss"], alpha=0.2, color="steelblue", linewidth=0.5)
    ax.plot(step_data["global_step"], step_data["loss_avg"], color="navy", linewidth=1.5)
    ax.set_title("Step Loss")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)

    # Panel 2: Epoch loss
    ax = axes[0, 1]
    ax.plot(epoch_data["epoch"], epoch_data["train_loss"], "o-", color="crimson", linewidth=2)
    ax.set_title("Epoch Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)

    # Panel 3: mAP curves
    ax = axes[0, 2]
    mask = epoch_data["mAP"] > 0
    if mask.any():
        ax.plot(epoch_data["epoch"][mask], epoch_data["mAP"][mask], "o-", color="forestgreen",
                linewidth=2, label="mAP")
        ax.plot(epoch_data["epoch"][mask], epoch_data["mAP50"][mask], "s--", color="dodgerblue",
                linewidth=1.5, label="mAP50")
        ax.plot(epoch_data["epoch"][mask], epoch_data["mAP75"][mask], "^--", color="darkorange",
                linewidth=1.5, label="mAP75")
        ax.legend(fontsize=8)
    ax.set_title("mAP Progression")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("mAP (%)")
    ax.grid(True, alpha=0.3)

    # Panel 4: LR schedule
    ax = axes[1, 0]
    ax.plot(step_data["global_step"], step_data["lr"], color="purple", linewidth=1.5)
    ax.set_title("Learning Rate")
    ax.set_xlabel("Step")
    ax.set_ylabel("LR")
    ax.ticklabel_format(style="scientific", axis="y", scilimits=(0, 0))
    ax.grid(True, alpha=0.3)

    # Panel 5: Loss distribution
    ax = axes[1, 1]
    if loss_stats:
        epochs = [s["epoch"] for s in loss_stats]
        means = [s["loss_mean"] for s in loss_stats]
        p25 = [s["loss_p25"] for s in loss_stats]
        p75 = [s["loss_p75"] for s in loss_stats]
        ax.fill_between(epochs, p25, p75, alpha=0.3, color="steelblue")
        ax.plot(epochs, means, "o-", color="navy", linewidth=2, markersize=3)
    ax.set_title("Loss Range (P25-P75)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)

    # Panel 6: FG score evolution
    ax = axes[1, 2]
    mask = epoch_data["fg_score_mean"] > 0
    if mask.any():
        ax.plot(epoch_data["epoch"][mask], epoch_data["fg_score_mean"][mask],
                "o-", color="teal", linewidth=2, label="Mean")
        ax.plot(epoch_data["epoch"][mask], epoch_data["fg_score_max"][mask],
                "s--", color="coral", linewidth=1.5, label="Max")
        ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5)
        ax.legend(fontsize=8)
    ax.set_title("FG Score Evolution")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.grid(True, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_dir / "combined_dashboard.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: combined_dashboard.png")


def main():
    parser = argparse.ArgumentParser(description="Plot training curves from logs")
    parser.add_argument("--log_dir", type=str, default="./logs/linearproj_phase1",
                        help="Directory containing training log files")
    args = parser.parse_args()

    log_dir = Path(args.log_dir)
    if not log_dir.exists():
        print(f"ERROR: Log directory not found: {log_dir}")
        sys.exit(1)

    step_csv = log_dir / "training_log.csv"
    epoch_csv = log_dir / "epoch_log.csv"
    jsonl_log = log_dir / "training_log.jsonl"

    print("=" * 60)
    print("  GENERATING TRAINING CURVES")
    print("=" * 60)

    # Read data
    step_data = read_step_csv(step_csv) if step_csv.exists() else None
    epoch_data = read_epoch_csv(epoch_csv) if epoch_csv.exists() else None
    loss_stats = read_loss_stats_jsonl(jsonl_log) if jsonl_log.exists() else []

    save_dir = log_dir / "plots"
    save_dir.mkdir(exist_ok=True)

    if step_data and len(step_data["global_step"]) > 0:
        plot_step_loss(step_data, save_dir)
        plot_lr_schedule(step_data, save_dir)
    else:
        print("  SKIP: No step-level data found")

    if epoch_data and len(epoch_data["epoch"]) > 0:
        plot_epoch_loss(epoch_data, save_dir)
        plot_map_curves(epoch_data, save_dir)
        plot_fg_score_evolution(epoch_data, save_dir)
    else:
        print("  SKIP: No epoch-level data found")

    if loss_stats:
        plot_loss_distribution(loss_stats, save_dir)

    if step_data and epoch_data and len(step_data["global_step"]) > 0 and len(epoch_data["epoch"]) > 0:
        plot_combined_dashboard(step_data, epoch_data, loss_stats, save_dir)

    print(f"\n  All plots saved to: {save_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
