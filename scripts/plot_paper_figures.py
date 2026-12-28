"""
Generate publication-ready IEEE conference figures (PDF + PNG) from measured
remote GPU benchmark and ablation artifacts in docs/results/.

Outputs in assets/figures/:
  - latency_vs_density_strata.{pdf,png}
  - latency_scaling_scatter.{pdf,png}
  - ablation_dynamics.{pdf,png}
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STRATA = ["1-5", "6-15", ">15"]
STRATA_LABELS = ["Low\n(1–5 objs)", "Medium\n(6–15 objs)", "High\n(>15 objs)"]

# Okabe-Ito colorblind-safe palette
C_NAR = "#0072B2"
C_AR1 = "#D55E00"
C_AR3 = "#E69F00"
C_CE = "#CC79A7"
C_FOCAL = "#009E73"
C_NOPOS = "#7F7F7F"


def configure_ieee_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, bbox_inches="tight", dpi=300)
        print(f"  Saved -> {p}")
    plt.close(fig)


def plot_latency_strata(bench: dict[str, Any], out_dir: Path) -> None:
    lat = bench["latency"]
    nar_means = [lat["nar"][s]["model_ms"]["mean_ms"] for s in STRATA]
    nar_stds = [lat["nar"][s]["model_ms"]["std_ms"] for s in STRATA]
    ar1_means = [lat["ar_beams1"][s]["model_ms"]["mean_ms"] for s in STRATA]
    ar1_stds = [lat["ar_beams1"][s]["model_ms"]["std_ms"] for s in STRATA]

    has_b3 = lat.get("ar_beams3") is not None
    if has_b3:
        ar3_means = [lat["ar_beams3"][s]["model_ms"]["mean_ms"] for s in STRATA]
        ar3_stds = [lat["ar_beams3"][s]["model_ms"]["std_ms"] for s in STRATA]

    x = np.arange(len(STRATA))
    width = 0.25 if has_b3 else 0.34

    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    if has_b3:
        b_nar = ax.bar(x - width, nar_means, width, yerr=nar_stds, capsize=3,
                       label="Ours (DETR NAR)", color=C_NAR, edgecolor="black", linewidth=0.5)
        b_ar1 = ax.bar(x, ar1_means, width, yerr=ar1_stds, capsize=3,
                       label="Florence-2 <OD> AR (beam=1)", color=C_AR1, edgecolor="black", linewidth=0.5)
        b_ar3 = ax.bar(x + width, ar3_means, width, yerr=ar3_stds, capsize=3,
                       label="Florence-2 <OD> AR (beam=3)", color=C_AR3, edgecolor="black", linewidth=0.5)
        bars_to_label = [b_nar, b_ar1, b_ar3]
    else:
        b_nar = ax.bar(x - width / 2, nar_means, width, yerr=nar_stds, capsize=3,
                       label="Ours (DETR NAR)", color=C_NAR, edgecolor="black", linewidth=0.5)
        b_ar1 = ax.bar(x + width / 2, ar1_means, width, yerr=ar1_stds, capsize=3,
                       label="Florence-2 <OD> AR (beam=1)", color=C_AR1, edgecolor="black", linewidth=0.5)
        bars_to_label = [b_nar, b_ar1]

    for bar_group in bars_to_label:
        for rect in bar_group:
            h = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                max(h * 0.48, 22.0) if h > 160 else h + 18.0,
                f"{h:.1f}",
                ha="center",
                va="center" if h > 160 else "bottom",
                fontsize=7.2,
                fontweight="bold",
                color="white" if h > 160 else "black",
                bbox={"facecolor": rect.get_facecolor(), "alpha": 0.85, "edgecolor": "none", "pad": 1.0}
                if h > 160
                else None,
            )

    speedup_b1 = lat["speedup_vs_beams1"]
    for i, s in enumerate(STRATA):
        sp = speedup_b1[s]["model_speedup"]
        y_top = max(ar1_means[i] + ar1_stds[i], (ar3_means[i] + ar3_stds[i]) if has_b3 else 0)
        ax.text(
            x[i],
            y_top + 22.0,
            f"{sp:.1f}x faster (vs b=1)",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color="#222222",
        )

    gpu_name = bench.get("metadata", {}).get("gpu_name", "GPU")
    ax.set_xticks(x)
    ax.set_xticklabels(STRATA_LABELS)
    ax.set_ylabel("Single-Image Model Latency (ms, bs=1)")
    ax.set_title(f"Inference Latency by Object Density ({gpu_name})")
    max_y = max(ar3_means if has_b3 else ar1_means) + max(ar3_stds if has_b3 else ar1_stds)
    ax.set_ylim(0, max_y * 1.28)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)
    fig.tight_layout()
    save_fig(fig, out_dir, "latency_vs_density_strata")


def plot_latency_scatter(bench: dict[str, Any], csv_path: Path, out_dir: Path) -> None:
    k_vals: list[int] = []
    nar_ms: list[float] = []
    ar1_ms: list[float] = []
    ar1_toks: list[int] = []
    k_b3: list[int] = []
    ar3_ms: list[float] = []

    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            k = int(row["gt_count"])
            k_vals.append(k)
            nar_ms.append(float(row["nar_model_ms"]))
            ar1_ms.append(float(row["ar_b1_model_ms"]))
            ar1_toks.append(int(row["ar_b1_tokens"]))
            if row.get("ar_b3_model_ms"):
                k_b3.append(k)
                ar3_ms.append(float(row["ar_b3_model_ms"]))

    k_arr = np.asarray(k_vals, dtype=np.float64)
    nar_arr = np.asarray(nar_ms, dtype=np.float64)
    ar1_arr = np.asarray(ar1_ms, dtype=np.float64)
    tok_arr = np.asarray(ar1_toks, dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 3.0))

    # Left: Latency vs GT object count K
    ax1.scatter(k_arr, ar1_arr, s=7, alpha=0.22, color=C_AR1, edgecolors="none", label="AR <OD> (beam=1)")
    if k_b3:
        k3_arr = np.asarray(k_b3, dtype=np.float64)
        ar3_arr = np.asarray(ar3_ms, dtype=np.float64)
        ax1.scatter(k3_arr, ar3_arr, s=7, alpha=0.22, color=C_AR3, edgecolors="none", label="AR <OD> (beam=3)")
        reg3 = bench["latency"]["ar_beams3"]["scaling_model_ms_vs_k"]
        x_line = np.linspace(k3_arr.min(), k3_arr.max(), 100)
        ax1.plot(x_line, reg3["slope"] * x_line + reg3["intercept"], color="#A05A00", linewidth=1.8,
                 label=f"AR b=3 fit: {reg3['slope']:.1f}K + {reg3['intercept']:.0f} (r={reg3['r']:.2f})")

    ax1.scatter(k_arr, nar_arr, s=7, alpha=0.25, color=C_NAR, edgecolors="none", label="Ours DETR NAR")
    reg1 = bench["latency"]["ar_beams1"]["scaling_model_ms_vs_k"]
    reg_n = bench["latency"]["nar"]["scaling_model_ms_vs_k"]
    x_line = np.linspace(k_arr.min(), k_arr.max(), 100)
    ax1.plot(x_line, reg1["slope"] * x_line + reg1["intercept"], color="#8F3200", linewidth=1.8,
             label=f"AR b=1 fit: {reg1['slope']:.1f}K + {reg1['intercept']:.0f} (r={reg1['r']:.2f})")
    ax1.plot(x_line, reg_n["slope"] * x_line + reg_n["intercept"], color="#004470", linewidth=2.0,
             label=f"NAR fit: {reg_n['slope']:.2f}K + {reg_n['intercept']:.1f} (r={reg_n['r']:.2f})")

    ax1.set_xlabel("Ground-Truth Object Count K")
    ax1.set_ylabel("Model Latency (ms, bs=1)")
    ax1.set_title("(a) O(1) NAR vs. O(K) AR Latency Scaling")
    y_cap1 = max(float(np.percentile(ar1_arr, 99.5)) * 1.65, 2800.0)
    ax1.set_ylim(-50, y_cap1)
    ax1.legend(loc="upper left", fontsize=6.6, frameon=True, framealpha=0.92, markerscale=2.2)

    # Right: Generated tokens vs GT count K (mechanistic explanation of O(K))
    ax2.scatter(k_arr, tok_arr, s=7, alpha=0.25, color=C_AR1, edgecolors="none", label="AR <OD> tokens (beam=1)")
    reg_t = bench["latency"]["ar_beams1"].get("scaling_tokens_vs_k", {})
    if reg_t:
        ax2.plot(x_line, reg_t["slope"] * x_line + reg_t["intercept"], color="#8F3200", linewidth=1.8,
                 label=f"Fit: {reg_t['slope']:.1f}K + {reg_t['intercept']:.1f} (r={reg_t['r']:.2f})")
    ax2.axhline(100, color=C_NAR, linestyle="--", linewidth=1.8, label="NAR fixed queries (Q=100)")
    ax2.set_xlabel("Ground-Truth Object Count K")
    ax2.set_ylabel("Generated Tokens / Queries")
    ax2.set_title("(b) AR Sequence Length vs. Fixed NAR Queries")
    y_cap2 = max(float(np.percentile(tok_arr, 99.5)) * 1.55, 380.0)
    ax2.set_ylim(-10, y_cap2)
    ax2.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.92, markerscale=2.2)

    fig.tight_layout()
    save_fig(fig, out_dir, "latency_scaling_scatter")


def plot_ablation_dynamics(ablation: dict[str, Any], out_dir: Path) -> None:
    suites = ablation.get("suites", {})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))

    # Panel (a): Suite 1 (Loss & DN — mAP + fg_gt05 collapse recovery)
    ax_a = axes[0]
    if "loss_dn" in suites:
        s1 = suites["loss_dn"]
        for key, label, color, ls in [
            ("vanilla_ce", "Vanilla CE", C_CE, ":"),
            ("focal_no_dn", "+ Focal Loss", C_FOCAL, "--"),
            ("focal_dn", "+ Focal + DN-DETR", C_NAR, "-"),
        ]:
            if key in s1:
                eps = [r["epoch"] + 1 for r in s1[key]["epochs"]]
                maps = [r["mAP"] for r in s1[key]["epochs"]]
                ax_a.plot(eps, maps, label=label, color=color, linestyle=ls, marker="o", markersize=2.8, linewidth=1.6)
        ax_a.set_title("(a) Loss & DN Ablation")
        ax_a.set_xlabel("Epoch")
        ax_a.set_ylabel("COCO val mAP (%)")
        ax_a.set_ylim(0, 29.0)
        ax_a.legend(loc="upper left", fontsize=7, frameon=True)
    else:
        ax_a.set_visible(False)

    # Panel (b): Suite 2 (Positional Encoding)
    ax_b = axes[1]
    if "pos_embed" in suites:
        s2 = suites["pos_embed"]
        for key, label, color, ls in [
            ("no_pos_embed", "w/o 2D PosEmbed", C_NOPOS, "--"),
            ("with_pos_embed", "w/ 2D PosEmbed", C_NAR, "-"),
        ]:
            if key in s2:
                eps = [r["epoch"] + 1 for r in s2[key]["epochs"]]
                maps = [r["mAP"] for r in s2[key]["epochs"]]
                ax_b.plot(eps, maps, label=label, color=color, linestyle=ls, marker="s", markersize=2.8, linewidth=1.6)
        ax_b.set_title("(b) 2D Pos. Encoding Ablation")
        ax_b.set_xlabel("Epoch")
        ax_b.set_ylabel("COCO val mAP (%)")
        ax_b.set_ylim(0, 29.0)
        ax_b.legend(loc="upper left", fontsize=7, frameon=True)
    else:
        ax_b.set_visible(False)

    # Panel (c): Suite 3 (Unfreezing Schedule — mAP solid + CIDEr dashed)
    ax_c = axes[2]
    if "unfreeze" in suites:
        s3 = suites["unfreeze"]
        ax_c2 = ax_c.twinx()
        ax_c2.spines["top"].set_visible(False)
        for key, label, color in [
            ("epoch0_unfreeze", "Ep-0 Unfreeze", C_AR1),
            ("progressive_unfreeze", "4-Stage Prog.", C_NAR),
        ]:
            if key in s3:
                eps = [r["epoch"] + 1 for r in s3[key]["epochs"]]
                maps = [r["val_mAP"] for r in s3[key]["epochs"]]
                ciders = [r["val_CIDEr"] for r in s3[key]["epochs"]]
                ax_c.plot(eps, maps, label=f"{label} mAP", color=color, linestyle="-", marker="o", markersize=2.5, linewidth=1.5)
                ax_c2.plot(eps, ciders, label=f"{label} CIDEr", color=color, linestyle="--", linewidth=1.3, alpha=0.85)
        ax_c.set_title("(c) Unfreezing Schedule")
        ax_c.set_xlabel("Epoch")
        ax_c.set_ylabel("val mAP (%)")
        ax_c2.set_ylabel("val CIDEr")
        h1, l1 = ax_c.get_legend_handles_labels()
        h2, l2 = ax_c2.get_legend_handles_labels()
        ax_c.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=6.2, frameon=True, framealpha=0.9)
    else:
        ax_c.set_visible(False)

    fig.tight_layout()
    save_fig(fig, out_dir, "ablation_dynamics")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate IEEE paper figures from docs/results/")
    parser.add_argument("--bench_json", type=str, default="docs/results/density_benchmark_results.json")
    parser.add_argument("--bench_csv", type=str, default="docs/results/density_per_image_samples.csv")
    parser.add_argument("--ablation_json", type=str, default="docs/results/ablation_results.json")
    parser.add_argument("--suite3_json", type=str, default="docs/results/ablation_suite3_results.json")
    parser.add_argument("--out_dir", type=str, default="assets/figures")
    args = parser.parse_args()

    configure_ieee_style()
    out_dir = Path(args.out_dir)

    bench_path = Path(args.bench_json)
    csv_path = Path(args.bench_csv)
    if bench_path.is_file() and csv_path.is_file():
        with open(bench_path, "r", encoding="utf-8") as f:
            bench = json.load(f)
        plot_latency_strata(bench, out_dir)
        plot_latency_scatter(bench, csv_path, out_dir)
    else:
        print(f"[SKIP] Density benchmark inputs not found: {bench_path}, {csv_path}")

    ablation_path = Path(args.ablation_json)
    suite3_path = Path(args.suite3_json)
    if ablation_path.is_file():
        with open(ablation_path, "r", encoding="utf-8") as f:
            ablation = json.load(f)
        if suite3_path.is_file() and "unfreeze" not in ablation.get("suites", {}):
            with open(suite3_path, "r", encoding="utf-8") as f:
                s3 = json.load(f)
            if "unfreeze" in s3.get("suites", {}):
                ablation.setdefault("suites", {})["unfreeze"] = s3["suites"]["unfreeze"]
        plot_ablation_dynamics(ablation, out_dir)
    else:
        print(f"[SKIP] Ablation JSON not found: {ablation_path}")


if __name__ == "__main__":
    main()
