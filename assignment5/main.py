#!/usr/bin/env python3
"""Unified entry point for Assignment 5.

Supports:
    python main.py --stage all     # Full reproduction: EDA + 3x3 main runs + widened MLP + infer + explain + 3 ablations + all figures/tables
    python main.py --stage infer   # Re-run inference, calibration, selective prediction, attribution, and regenerate figures/tables from saved checkpoints
    python main.py --stage eda     # Run data exploration figures & statistics only (no PyTorch required)
"""

import argparse
import csv
import json
import os
from typing import Any

import numpy as np
from data import CLASSES, run_eda


def plot_training_curves(runs_dir: str, fig_dir: str, seeds=(0, 1, 2)) -> None:
    """Plot train loss and val macro-F1 curves (mean +/- std across seeds) for MLP, CNN, ViT."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"mlp": "#6366F1", "cnn": "#2563EB", "vit": "#059669"}
    labels = {"mlp": "MLP", "cnn": "CNN", "vit": "ViT"}
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=180)

    for m in ("mlp", "cnn", "vit"):
        losses, f1s = [], []
        epochs_axis = None
        for s in seeds:
            p = os.path.join(runs_dir, f"{m}_s{s}", "log.csv")
            if not os.path.exists(p):
                continue
            with open(p, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            epochs_axis = [int(r["epoch"]) for r in rows]
            losses.append([float(r["train_loss"]) for r in rows])
            f1s.append([float(r["val_macro_f1"]) for r in rows])
        if not losses:
            continue
        loss_arr = np.array(losses)
        f1_arr = np.array(f1s)
        for ax, arr in zip(axes, (loss_arr, f1_arr)):
            mean = arr.mean(axis=0)
            std = arr.std(axis=0)
            ax.plot(epochs_axis, mean, color=colors[m], linewidth=2.0, label=labels[m])
            ax.fill_between(epochs_axis, mean - std, mean + std, color=colors[m], alpha=0.15)

    axes[0].set_title("Training Loss (Mean +/- Std over 3 Seeds)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss (LS=0.1)")
    axes[1].set_title("Validation macro-F1 (Mean +/- Std over 3 Seeds)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation macro-F1")
    for ax in axes:
        ax.grid(alpha=0.3, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "main_training_curves.png"), bbox_inches="tight")
    plt.close(fig)


def plot_confusion_and_recall(main_results: dict[str, list[dict[str, Any]]], fig_dir: str) -> None:
    """Plot seed-0 confusion matrices and 3-seed mean per-class recall bar chart."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = [m for m in ("mlp", "cnn", "vit") if main_results.get(m)]
    fig, axes = plt.subplots(1, len(models), figsize=(4.5 * len(models), 4.2), dpi=180)
    if len(models) == 1:
        axes = [axes]

    for ax, m in zip(axes, models):
        cm = np.array(main_results[m][0]["confusion"], dtype=np.float64)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                val = int(cm[i, j])
                color = "white" if cm_norm[i, j] > 0.5 else "#111827"
                ax.text(j, i, str(val), ha="center", va="center", fontsize=7.5, color=color)
        ax.set_xticks(range(len(CLASSES)))
        ax.set_yticks(range(len(CLASSES)))
        ax.set_xticklabels(CLASSES, rotation=35, ha="right", fontsize=8.5)
        ax.set_yticklabels(CLASSES, fontsize=8.5)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{m.upper()} Confusion Matrix (Seed 0)", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "main_confusion_matrices.png"), bbox_inches="tight")
    plt.close(fig)

    # Per-class recall grouped bar chart (3-seed mean)
    fig, ax = plt.subplots(figsize=(9.0, 4.4), dpi=180)
    x = np.arange(len(CLASSES))
    w = 0.25
    colors = {"mlp": "#6366F1", "cnn": "#2563EB", "vit": "#059669"}
    for offset, m in zip([-w, 0.0, w], models):
        rec = np.mean([r["per_class_recall"] for r in main_results[m]], axis=0)
        ax.bar(x + offset, rec, width=w, color=colors[m], alpha=0.9, label=m.upper())
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES, fontsize=9.5)
    ax.set_ylabel("Recall (3-Seed Mean)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Per-Class Recall Comparison Across Architectures (Test Split)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "main_per_class_recall.png"), bbox_inches="tight")
    plt.close(fig)


def write_summary_tables(
    main_results: dict[str, list[dict[str, Any]]],
    baseline_scores_path: str,
    out_md: str,
) -> None:
    """Export Markdown tables for §2.5 verification and §4 main experiment summary."""
    ref = {}
    if os.path.exists(baseline_scores_path):
        with open(baseline_scores_path, "r", encoding="utf-8") as f:
            ref = json.load(f)

    lines = ["# Auto-Generated Experiment Summary Tables\n"]

    # Table 1: Reproduction verification (§2.5 + 2026-12-27 official erratum: |Δmacro-F1| <= 0.03, |Δacc| <= 0.015)
    lines.append("## 1. Reproduction Verification Against `baseline_scores.json` (§2.5, Erratum 2026-12-27)\n")
    for m in ("mlp", "cnn", "vit"):
        if m not in main_results or not main_results[m]:
            continue
        lines.append(f"### {m.upper()}\n")
        lines.append("| Seed | Yours (macro-F1) | Ref (macro-F1) | Δmacro-F1 | Yours (acc) | Ref (acc) | Δacc | Pass (|ΔF1|≤0.03, |Δacc|≤0.015) |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|:---:|")
        for r in main_results[m]:
            s = str(r["seed"])
            r_ref = ref.get(m, {}).get("seeds", {}).get(s, {})
            ref_f1 = r_ref.get("macro_f1", float("nan"))
            ref_acc = r_ref.get("acc", float("nan"))
            df1 = r["macro_f1"] - ref_f1
            dacc = r["acc"] - ref_acc
            ok = "PASS" if (abs(df1) <= 0.03 and abs(dacc) <= 0.015) else "FAIL"
            lines.append(
                f"| {s} | {r['macro_f1']:.4f} | {ref_f1:.4f} | {df1:+.4f} | "
                f"{r['acc']:.4f} | {ref_acc:.4f} | {dacc:+.4f} | {ok} |"
            )
        lines.append("")

    # Table 2: Main 3-seed summary (§3.3)
    lines.append("## 2. Main Test-Set Results (Mean ± Std over Seeds 0/1/2)\n")
    lines.append("| Model | Params | accuracy | balanced acc | macro-F1 | AUC (OvR) | AUC (mel) | ECE |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for m in ("mlp", "cnn", "vit"):
        runs = main_results.get(m, [])
        if not runs:
            continue
        params_m = runs[0]["params"] / 1e6
        def ms(k, _runs=runs):
            vals = [r[k] for r in _runs]
            return f"{np.mean(vals):.3f} ± {np.std(vals):.3f}"
        lines.append(
            f"| {m.upper()} | {params_m:.3f}M | {ms('acc')} | {ms('bacc')} | {ms('macro_f1')} | "
            f"{ms('auc_ovr')} | {ms('auc_mel')} | {ms('ece')} |"
        )
    lines.append("| Majority Baseline (`nv`) | — | 0.669 | 0.143 | 0.115 | 0.500 | 0.500 | — |\n")

    # Table 3: Per-class recall (3-seed mean +/- std using true recall_score)
    lines.append("## 3. Per-Class Recall (3-Seed Mean ± Std, `recall_score`)\n")
    lines.append("| Model | akiec | bcc | bkl | df | **mel** | nv | vasc |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for m in ("mlp", "cnn", "vit"):
        runs = main_results.get(m, [])
        if not runs:
            continue
        rec_mat = np.array([r["per_class_recall"] for r in runs], dtype=np.float64)
        means = rec_mat.mean(axis=0)
        stds = rec_mat.std(axis=0)
        cells = []
        for idx, (mu, sd) in enumerate(zip(means, stds)):
            val = f"{mu:.3f} ± {sd:.3f}"
            cells.append(f"**{val}**" if idx == 4 else val)
        lines.append(f"| {m.upper()} | " + " | ".join(cells) + " |")
    lines.append(
        "\n> Note: Computed using true `sklearn.metrics.recall_score(..., average=None, labels=list(range(7)))`; "
        "its 7-class mean equals `balanced accuracy` (confirmed by 2026-12-27 erratum clarifying that `baselines.py` line 214 called `f1_score`).\n"
    )

    # Table 4: Per-class F1 (3-seed mean +/- std using f1_score, matching §2.4 renamed table)
    if any(runs and "per_class_f1" in runs[0] for runs in main_results.values()):
        lines.append("## 4. Per-Class F1 (3-Seed Mean ± Std, `f1_score`, Matching Renamed §2.4 Reference Table)\n")
        lines.append("| Model | akiec | bcc | bkl | df | **mel** | nv | vasc |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for m in ("mlp", "cnn", "vit"):
            runs = main_results.get(m, [])
            if not runs or "per_class_f1" not in runs[0]:
                continue
            f1_mat = np.array([r["per_class_f1"] for r in runs], dtype=np.float64)
            means = f1_mat.mean(axis=0)
            stds = f1_mat.std(axis=0)
            cells = []
            for idx, (mu, sd) in enumerate(zip(means, stds)):
                val = f"{mu:.3f} ± {sd:.3f}"
                cells.append(f"**{val}**" if idx == 4 else val)
            lines.append(f"| {m.upper()} | " + " | ".join(cells) + " |")
        lines.append("\n> Note: Its 7-class mean equals `macro-F1`, directly comparable to `baseline_scores.json` (`per_class_recall_mean`, renamed to Per-Class F1 per 2026-12-27 erratum).\n")

    os.makedirs(os.path.dirname(out_md) or ".", exist_ok=True)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def run_stage_all(args) -> None:
    from ablations import (
        run_ablation1_data_curve,
        run_ablation2_pos_embed,
        run_ablation3_mask_probe,
        run_widened_mlp,
    )
    from explain import run_explain
    from infer import plot_calibration_and_selective, run_inference
    from train import train_one_run

    run_eda(args.data, args.fig_dir)

    # 1. Main 3 models x 3 seeds
    main_results: dict[str, list[dict[str, Any]]] = {}
    for m in ("mlp", "cnn", "vit"):
        main_results[m] = []
        for s in (0, 1, 2):
            res = train_one_run(
                model_name=m,
                seed=s,
                data_path=args.data,
                out_dir=os.path.join(args.runs_dir, f"{m}_s{s}"),
                epochs=args.epochs,
                num_workers=args.num_workers,
            )
            main_results[m].append(res)

    plot_training_curves(args.runs_dir, args.fig_dir)
    plot_confusion_and_recall(main_results, args.fig_dir)
    write_summary_tables(main_results, args.baseline_scores, os.path.join(args.runs_dir, "summary_tables.md"))

    # 2. Part D: Inference, determinism verification, calibration, selective prediction
    infer_s0 = {}
    for m in ("mlp", "cnn", "vit"):
        ckpt = os.path.join(args.runs_dir, f"{m}_s0", "best.pt")
        out_csv = os.path.join(args.preds_dir, f"{m}_s0.csv")
        infer_s0[m] = run_inference(
            ckpt_path=ckpt,
            data_path=args.data,
            split="test",
            out_csv=out_csv,
            verify_determinism=True,
            fit_temp_val=True,
        )
    plot_calibration_and_selective(infer_s0, args.fig_dir)

    # 3. Part E: Grad-CAM & Attention Rollout + 12 triple figures
    run_explain(
        cnn_ckpt=os.path.join(args.runs_dir, "cnn_s0", "best.pt"),
        vit_ckpt=os.path.join(args.runs_dir, "vit_s0", "best.pt"),
        data_path=args.data,
        fig_dir=args.fig_dir,
    )

    # 4. Widened MLP + 3 mandatory ablations
    run_widened_mlp(args.data, args.runs_dir, epochs=args.epochs, num_workers=args.num_workers)
    run_ablation1_data_curve(args.data, args.runs_dir, args.fig_dir, epochs=args.epochs, num_workers=args.num_workers)
    run_ablation2_pos_embed(
        args.data, args.runs_dir, args.fig_dir,
        vit_full_ckpt=os.path.join(args.runs_dir, "vit_s0", "best.pt"),
        epochs=args.epochs, num_workers=args.num_workers,
    )
    run_ablation3_mask_probe(args.data, args.runs_dir, args.fig_dir, epochs=args.epochs, num_workers=args.num_workers)


def run_stage_infer(args) -> None:
    from explain import run_explain
    from infer import plot_calibration_and_selective, run_inference

    run_eda(args.data, args.fig_dir)

    main_results: dict[str, list[dict[str, Any]]] = {}
    infer_s0 = {}
    for m in ("mlp", "cnn", "vit"):
        main_results[m] = []
        for s in (0, 1, 2):
            ckpt = os.path.join(args.runs_dir, f"{m}_s{s}", "best.pt")
            if not os.path.exists(ckpt):
                raise FileNotFoundError(f"Checkpoint not found for --stage infer: {ckpt}")
            out_csv = os.path.join(args.preds_dir, f"{m}_s{s}.csv")
            res = run_inference(
                ckpt_path=ckpt,
                data_path=args.data,
                split="test",
                out_csv=out_csv,
                verify_determinism=(s == 0),
                fit_temp_val=(s == 0),
            )
            main_results[m].append(res)
            if s == 0:
                infer_s0[m] = res

    plot_training_curves(args.runs_dir, args.fig_dir)
    plot_confusion_and_recall(main_results, args.fig_dir)
    plot_calibration_and_selective(infer_s0, args.fig_dir)
    write_summary_tables(main_results, args.baseline_scores, os.path.join(args.runs_dir, "summary_tables.md"))

    run_explain(
        cnn_ckpt=os.path.join(args.runs_dir, "cnn_s0", "best.pt"),
        vit_ckpt=os.path.join(args.runs_dir, "vit_s0", "best.pt"),
        data_path=args.data,
        fig_dir=args.fig_dir,
    )


def parse_args():
    ap = argparse.ArgumentParser(description="BME1322 Assignment 5 unified runner")
    ap.add_argument("--stage", choices=["all", "infer", "eda"], required=True)
    ap.add_argument("--data", default="../assignment5-data/dermamnist_28.npz")
    ap.add_argument("--baseline-scores", default="../assignment5-data/baseline_scores.json")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--preds-dir", default="preds")
    ap.add_argument("--fig-dir", default="figures")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--num-workers", type=int, default=4)
    return ap.parse_args()


def main():
    args = parse_args()
    if args.stage == "eda":
        run_eda(args.data, args.fig_dir)
    elif args.stage == "infer":
        run_stage_infer(args)
    elif args.stage == "all":
        run_stage_all(args)


if __name__ == "__main__":
    main()
