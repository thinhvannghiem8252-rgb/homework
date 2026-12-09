"""
IS-RNA-Scout v6.0 Phase 1 论文级 Test-Time Scaling 曲线图绘制：
输出 figures/fig5_v6_test_time_scaling.{png,pdf}（300 DPI，色盲安全，含 95% Bootstrap CI）。
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    summary_p = Path("results/v6_phase1_scaling_summary.json")
    data = json.loads(summary_p.read_text(encoding="utf-8"))

    modes = ["n1", "bon3", "bon5", "debate"]
    labels = ["N=1\n(1 call)", "Best-of-3\n(3 calls)", "Best-of-5\n(5 calls)", "3-Role Debate\n(~3.3 calls)"]
    x = np.arange(len(modes))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=300)
    colors = {"layer3_50": "#1f77b4", "layer3b_30": "#d95f02"}
    titles_ds = {"layer3_50": "Layer 3 (n=50, Hard OOD)", "layer3b_30": "Layer 3b (n=30, Prospective Blind)"}

    # Panel A: 3-Class Macro-F1 Scaling Curve with 95% CI
    ax = axes[0]
    for ds_key, marker, offset in [("layer3_50", "o", -0.06), ("layer3b_30", "s", 0.06)]:
        if ds_key not in data:
            continue
        ys, lo, hi = [], [], []
        for m in modes:
            mean_v = float(data[ds_key][m]["macro_f1_3class"])
            ci_lo, ci_hi = data[ds_key][m]["macro_f1_ci95"]
            ys.append(mean_v)
            lo.append(max(0.0, mean_v - ci_lo))
            hi.append(max(0.0, ci_hi - mean_v))
        ax.errorbar(
            x + offset, ys, yerr=[lo, hi],
            fmt=f"-{marker}", color=colors[ds_key], linewidth=2.2, markersize=7,
            capsize=4, elinewidth=1.4, label=titles_ds[ds_key],
        )
        for xi, yi, hi_i, lo_i in zip(x + offset, ys, hi, lo):
            va_y = min(1.04, yi + hi_i + 0.025) if ds_key == "layer3_50" else max(0.47, yi - lo_i - 0.032)
            ax.text(xi, va_y, f"{yi:.3f}", ha="center", va="center", fontsize=8.5, fontweight="bold", color=colors[ds_key])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.42, 1.09)
    ax.set_ylabel("3-Class Macro-F1 (95% Bootstrap CI)")
    ax.set_title("A. Test-Time Scaling: Macro-F1", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", frameon=True, fontsize=8.5)

    # Panel B: Positive Boundary Mean IoU Scaling Curve with 95% CI
    ax = axes[1]
    for ds_key, marker, offset in [("layer3_50", "o", -0.06), ("layer3b_30", "s", 0.06)]:
        if ds_key not in data:
            continue
        ys, lo, hi = [], [], []
        for m in modes:
            mean_v = float(data[ds_key][m]["mean_iou"])
            ci_lo, ci_hi = data[ds_key][m]["mean_iou_ci95"]
            ys.append(mean_v)
            lo.append(max(0.0, mean_v - ci_lo))
            hi.append(max(0.0, ci_hi - mean_v))
        ax.errorbar(
            x + offset, ys, yerr=[lo, hi],
            fmt=f"-{marker}", color=colors[ds_key], linewidth=2.2, markersize=7,
            capsize=4, elinewidth=1.4, label=titles_ds[ds_key],
        )
        for xi, yi, hi_i, lo_i in zip(x + offset, ys, hi, lo):
            va_y = min(0.86, yi + hi_i + 0.028) if ds_key == "layer3_50" else max(0.14, yi - lo_i - 0.035)
            ax.text(xi, va_y, f"{yi:.3f}", ha="center", va="center", fontsize=8.5, fontweight="bold", color=colors[ds_key])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.10, 0.90)
    ax.set_ylabel("Positive Boundary Mean IoU (95% CI)")
    ax.set_title("B. Test-Time Scaling: Boundary IoU", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", frameon=True, fontsize=8.5)

    # Panel C: Per-Subtype F1 Breakdown (IS110 vs IS1111) across Modes
    ax = axes[2]
    w = 0.19
    series = [
        ("layer3_50", "IS110", "L3 IS110", "#2b8cbe", -1.5 * w),
        ("layer3_50", "IS1111", "L3 IS1111", "#7bccc4", -0.5 * w),
        ("layer3b_30", "IS110", "L3b IS110", "#e66101", 0.5 * w),
        ("layer3b_30", "IS1111", "L3b IS1111", "#fdb863", 1.5 * w),
    ]
    for ds_key, cls, lbl, col, dx in series:
        if ds_key not in data:
            continue
        vals = [data[ds_key][m]["per_class_f1"][cls] for m in modes]
        bars = ax.bar(x + dx, vals, width=w * 0.92, color=col, edgecolor="#333333", linewidth=0.5, label=lbl)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.35, 1.15)
    ax.set_ylabel("Subtype F1 Score")
    ax.set_title("C. IS110 vs IS1111 Subtype F1", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", ncol=2, frameon=True, fontsize=8.0)

    fig.suptitle("IS-RNA-Scout v6.0 Phase 1: Test-Time Scaling (N=1 -> Best-of-3 -> Best-of-5 -> 3-Role Debate)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_dir = Path("figures")
    out_dir.mkdir(exist_ok=True)
    fig.savefig(out_dir / "fig5_v6_test_time_scaling.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "fig5_v6_test_time_scaling.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved figures/fig5_v6_test_time_scaling.{png,pdf}")


if __name__ == "__main__":
    main()
