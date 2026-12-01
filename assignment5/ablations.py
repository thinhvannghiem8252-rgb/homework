#!/usr/bin/env python3
"""Mandatory ablations (§4.8) and widened MLP capacity control (§4.2).

1. Widened MLP (hidden=512, ~1.47M params, seed 0)
2. Ablation 1: Data size curve (10%, 25%, 50%, 100% nested subsets, seed 0, MLP/CNN/ViT)
3. Ablation 2: ViT pos_embed zeroed & frozen (seed 0) + rollout heatmap comparison
4. Ablation 3: CNN input mask probe (border_only vs center_only, seed 0)
"""

import argparse
import json
import os
from typing import Any, Dict

import numpy as np
import torch

from data import CLASSES, apply_spatial_mask_np, load_arrays
from explain import compute_attention_rollout, normalize_image_tensor
from infer import load_model_from_checkpoint
from train import train_one_run


def run_widened_mlp(data_path: str, runs_dir: str, epochs: int = 40, num_workers: int = 4) -> Dict[str, Any]:
    out_dir = os.path.join(runs_dir, "mlp_w512_s0")
    return train_one_run(
        model_name="mlp",
        seed=0,
        data_path=data_path,
        out_dir=out_dir,
        epochs=epochs,
        num_workers=num_workers,
        model_kwargs={"hidden": 512},
    )


def _plot_ablation1_data_curve(results: Dict[str, Any], fig_dir: str) -> None:
    """Plot Ablation 1 learning curve without overlapping 100% annotations."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(fig_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=180)
    xs = [10, 25, 50, 100]
    styles = {
        "mlp": ("#6366F1", "s--", "MLP (no spatial prior)"),
        "cnn": ("#2563EB", "o-", "CNN (local prior)"),
        "vit": ("#059669", "^-", "ViT (global attention)"),
    }
    all_ys = []
    for m in ("mlp", "cnn", "vit"):
        ys = [results[m][str(p)]["macro_f1"] for p in xs]
        all_ys.extend(ys)
        color, fmt, label = styles[m]
        ax.plot(xs, ys, fmt, color=color, linewidth=2.0, markersize=7, label=label)
        for x_val, y_val in zip(xs, ys):
            if m == "cnn" and x_val == 100:
                offset = (0, -14)
            elif m == "vit" and x_val == 100:
                offset = (0, 8)
            else:
                offset = (0, 7)
            ax.annotate(f"{y_val:.3f}", (x_val, y_val), textcoords="offset points", xytext=offset, ha="center", fontsize=8)

    ax.set_xticks(xs)
    ax.set_xticklabels([f"{p}%" for p in xs])
    ax.set_ylim(max(0.0, min(all_ys) - 0.05), max(all_ys) + 0.06)
    ax.set_xlabel("Training Set Fraction (Nested Subsets, Seed 0)", fontsize=10)
    ax.set_ylabel("Test macro-F1", fontsize=10)
    ax.set_title("Ablation 1: Learning Curve Across Nested Training Set Fractions", fontsize=11.5, fontweight="bold")
    ax.grid(alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "ablation1_data_curve.png"), bbox_inches="tight")
    plt.close(fig)


def run_ablation1_data_curve(
    data_path: str,
    runs_dir: str,
    fig_dir: str,
    epochs: int = 40,
    num_workers: int = 4,
    reuse_full_runs: bool = True,
) -> Dict[str, Any]:
    """Ablation 1: Nested 10%, 25%, 50%, 100% training subsets for MLP, CNN, ViT (seed 0)."""
    fractions = [0.10, 0.25, 0.50, 1.00]
    results: Dict[str, Dict[str, Any]] = {m: {} for m in ("mlp", "cnn", "vit")}

    for model_name in ("mlp", "cnn", "vit"):
        for frac in fractions:
            pct = int(round(frac * 100))
            full_metrics_path = os.path.join(runs_dir, f"{model_name}_s0", "test_metrics.json")
            if frac == 1.0 and reuse_full_runs and os.path.exists(full_metrics_path):
                with open(full_metrics_path, "r", encoding="utf-8") as f:
                    res = json.load(f)
            else:
                out_dir = os.path.join(runs_dir, f"ablation1_{model_name}_p{pct}_s0")
                res = train_one_run(
                    model_name=model_name,
                    seed=0,
                    data_path=data_path,
                    out_dir=out_dir,
                    epochs=epochs,
                    num_workers=num_workers,
                    subset_frac=frac,
                )
            results[model_name][str(pct)] = {
                "acc": round(float(res["acc"]), 4),
                "bacc": round(float(res["bacc"]), 4),
                "macro_f1": round(float(res["macro_f1"]), 4),
                "auc_ovr": round(float(res["auc_ovr"]), 4),
                "auc_mel": round(float(res["auc_mel"]), 4),
            }

    _plot_ablation1_data_curve(results, fig_dir)

    out_json = os.path.join(runs_dir, "ablation1_data_curve.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


def run_ablation2_pos_embed(
    data_path: str,
    runs_dir: str,
    fig_dir: str,
    vit_full_ckpt: str,
    epochs: int = 40,
    num_workers: int = 4,
) -> Dict[str, Any]:
    """Ablation 2: ViT with pos_embed zeroed & frozen + rollout heatmap comparison."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = os.path.join(runs_dir, "ablation2_vit_nopos_s0")
    res_nopos = train_one_run(
        model_name="vit",
        seed=0,
        data_path=data_path,
        out_dir=out_dir,
        epochs=epochs,
        num_workers=num_workers,
        model_kwargs={"disable_pos_embed": True},
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vit_full, meta_full = load_model_from_checkpoint(vit_full_ckpt, device)
    vit_nopos, meta_nopos = load_model_from_checkpoint(os.path.join(out_dir, "best.pt"), device)

    arrays = load_arrays(data_path)
    test_x, test_y = arrays["test_x"], arrays["test_y"]

    # Pick 4 representative test images (mel, bcc, bkl, nv)
    sample_indices = [int(np.where(test_y == c)[0][0]) for c in (4, 1, 2, 5)]

    fig, axes = plt.subplots(len(sample_indices), 5, figsize=(11.2, 2.3 * len(sample_indices)), dpi=180)
    entropies_full, entropies_nopos = [], []
    for row, idx in enumerate(sample_indices):
        x_t = normalize_image_tensor(test_x[idx], tuple(meta_full["mean"]), tuple(meta_full["std"])).to(device)
        r_full = compute_attention_rollout(vit_full, x_t)
        r_nopos = compute_attention_rollout(vit_nopos, x_t)
        entropies_full.append(r_full["spatial_entropy"])
        entropies_nopos.append(r_nopos["spatial_entropy"])

        axes[row, 0].imshow(test_x[idx], interpolation="nearest")
        axes[row, 0].set_ylabel(f"idx={idx}\ntrue={CLASSES[int(test_y[idx])]}", fontsize=8.5, fontweight="bold")
        axes[row, 1].imshow(test_x[idx], interpolation="nearest")
        axes[row, 1].imshow(r_full["rollout_28x28"], cmap="jet", vmin=0, vmax=1, alpha=0.4)
        axes[row, 2].imshow(r_full["rollout_7x7_norm"], cmap="jet", vmin=0, vmax=1, interpolation="nearest")
        axes[row, 3].imshow(test_x[idx], interpolation="nearest")
        axes[row, 3].imshow(r_nopos["rollout_28x28"], cmap="jet", vmin=0, vmax=1, alpha=0.4)
        im_last = axes[row, 4].imshow(r_nopos["rollout_7x7_norm"], cmap="jet", vmin=0, vmax=1, interpolation="nearest")

        for col in range(5):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])

    titles = ["Input 28x28", "With pos_embed\n(overlay)", "With pos_embed\n(7x7 grid)", "No pos_embed\n(overlay)", "No pos_embed\n(7x7 grid)"]
    for col, t in enumerate(titles):
        axes[0, col].set_title(t, fontsize=9.5, fontweight="bold")
    fig.suptitle("Ablation 2: ViT Attention Rollout With vs. Without Positional Embedding", fontsize=11.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 0.94, 0.97])
    cbar_ax = fig.add_axes([0.95, 0.12, 0.015, 0.76])
    fig.colorbar(im_last, cax=cbar_ax, label="Normalized Rollout [0, 1]")
    os.makedirs(fig_dir, exist_ok=True)
    fig.savefig(os.path.join(fig_dir, "ablation2_pos_embed_rollout.png"), bbox_inches="tight")
    plt.close(fig)

    summary = {
        "vit_nopos_metrics": {
            "acc": round(float(res_nopos["acc"]), 4),
            "bacc": round(float(res_nopos["bacc"]), 4),
            "macro_f1": round(float(res_nopos["macro_f1"]), 4),
            "auc_ovr": round(float(res_nopos["auc_ovr"]), 4),
            "auc_mel": round(float(res_nopos["auc_mel"]), 4),
            "ece": round(float(res_nopos["ece"]), 4),
        },
        "mean_rollout_entropy_with_pos": round(float(np.mean(entropies_full)), 4),
        "mean_rollout_entropy_without_pos": round(float(np.mean(entropies_nopos)), 4),
        "max_possible_entropy_49_tokens": round(float(np.log(49)), 4),
    }
    with open(os.path.join(runs_dir, "ablation2_pos_embed.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def _plot_ablation3_mask_probe(results: Dict[str, Any], data_path: str, fig_dir: str) -> None:
    """Plot Ablation 3 masked examples + bar chart with non-overlapping legend."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arrays = load_arrays(data_path)
    sample_img = arrays["test_x"][int(np.where(arrays["test_y"] == 4)[0][0])]

    fig = plt.figure(figsize=(10.5, 4.2), dpi=180)
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 2.2])
    for i, (mode, label) in enumerate([("full", "Full (28x28)"), ("border_only", "Border only\n(outer 4px)"), ("center_only", "Center only\n(inner 20x20)")]):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(apply_spatial_mask_np(sample_img, mode), interpolation="nearest")
        ax.set_title(label, fontsize=9.5, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    ax_bar = fig.add_subplot(gs[0, 3])
    modes_plot = ["border_only", "center_only"] + (["full_input"] if "full_input" in results else [])
    x = np.arange(len(modes_plot))
    w = 0.34
    accs = [results[m]["acc"] for m in modes_plot]
    f1s = [results[m]["macro_f1"] for m in modes_plot]
    ax_bar.bar(x - w / 2, accs, w, label="Accuracy", color="#2563EB", alpha=0.9)
    ax_bar.bar(x + w / 2, f1s, w, label="macro-F1", color="#059669", alpha=0.9)
    ax_bar.axhline(0.669, color="#DC2626", linestyle="--", linewidth=1.2, label="Majority acc (0.669)")
    for xi, a, f1 in zip(x, accs, f1s):
        ax_bar.text(xi - w / 2, a + 0.015, f"{a:.3f}", ha="center", fontsize=8)
        ax_bar.text(xi + w / 2, f1 + 0.015, f"{f1:.3f}", ha="center", fontsize=8)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([m.replace("_", "\n") for m in modes_plot], fontsize=9)
    ax_bar.set_ylim(0, 1.06)
    ax_bar.set_title("CNN Input Mask Probe (Seed 0)", fontsize=10, fontweight="bold")
    ax_bar.grid(axis="y", alpha=0.3, linestyle="--")
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(fontsize=7.8, loc="upper center", ncol=2, frameon=True)

    fig.tight_layout()
    os.makedirs(fig_dir, exist_ok=True)
    fig.savefig(os.path.join(fig_dir, "ablation3_mask_probe.png"), bbox_inches="tight")
    plt.close(fig)


def run_ablation3_mask_probe(
    data_path: str,
    runs_dir: str,
    fig_dir: str,
    epochs: int = 40,
    num_workers: int = 4,
) -> Dict[str, Any]:
    """Ablation 3: CNN trained & tested on border_only (outer 4px) and center_only (inner 20x20)."""
    results = {}
    for mode in ("border_only", "center_only"):
        out_dir = os.path.join(runs_dir, f"ablation3_cnn_{mode}_s0")
        res = train_one_run(
            model_name="cnn",
            seed=0,
            data_path=data_path,
            out_dir=out_dir,
            epochs=epochs,
            num_workers=num_workers,
            mask_mode=mode,
        )
        results[mode] = {
            "acc": round(float(res["acc"]), 4),
            "bacc": round(float(res["bacc"]), 4),
            "macro_f1": round(float(res["macro_f1"]), 4),
            "auc_ovr": round(float(res["auc_ovr"]), 4),
            "auc_mel": round(float(res["auc_mel"]), 4),
        }

    # Load full CNN s0 if available for comparison
    full_path = os.path.join(runs_dir, "cnn_s0", "test_metrics.json")
    if os.path.exists(full_path):
        with open(full_path, "r", encoding="utf-8") as f:
            full_res = json.load(f)
        results["full_input"] = {
            "acc": round(float(full_res["acc"]), 4),
            "bacc": round(float(full_res["bacc"]), 4),
            "macro_f1": round(float(full_res["macro_f1"]), 4),
            "auc_ovr": round(float(full_res["auc_ovr"]), 4),
            "auc_mel": round(float(full_res["auc_mel"]), 4),
        }

    _plot_ablation3_mask_probe(results, data_path, fig_dir)

    with open(os.path.join(runs_dir, "ablation3_mask_probe.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


def parse_args():
    ap = argparse.ArgumentParser(description="Run Assignment 5 ablations (§4.2 widened MLP + §4.8)")
    ap.add_argument("--which", choices=["all", "widened_mlp", "ablation1", "ablation2", "ablation3"], default="all")
    ap.add_argument("--data", default="../assignment5-data/dermamnist_28.npz")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--fig-dir", default="figures")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--replot-only", action="store_true", help="Re-generate ablation1/3 figures from saved JSONs without retraining")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.replot_only:
        if args.which in ("all", "ablation1"):
            with open(os.path.join(args.runs_dir, "ablation1_data_curve.json"), "r", encoding="utf-8") as f:
                _plot_ablation1_data_curve(json.load(f), args.fig_dir)
        if args.which in ("all", "ablation3"):
            with open(os.path.join(args.runs_dir, "ablation3_mask_probe.json"), "r", encoding="utf-8") as f:
                _plot_ablation3_mask_probe(json.load(f), args.data, args.fig_dir)
        return
    if args.which in ("all", "widened_mlp"):
        run_widened_mlp(args.data, args.runs_dir, epochs=args.epochs, num_workers=args.num_workers)
    if args.which in ("all", "ablation1"):
        run_ablation1_data_curve(args.data, args.runs_dir, args.fig_dir, epochs=args.epochs, num_workers=args.num_workers)
    if args.which in ("all", "ablation2"):
        run_ablation2_pos_embed(
            args.data, args.runs_dir, args.fig_dir,
            vit_full_ckpt=os.path.join(args.runs_dir, "vit_s0", "best.pt"),
            epochs=args.epochs, num_workers=args.num_workers,
        )
    if args.which in ("all", "ablation3"):
        run_ablation3_mask_probe(args.data, args.runs_dir, args.fig_dir, epochs=args.epochs, num_workers=args.num_workers)


if __name__ == "__main__":
    main()
