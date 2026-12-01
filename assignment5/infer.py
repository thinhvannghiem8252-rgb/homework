#!/usr/bin/env python3
"""Part D: Standalone deterministic inference, calibration (temperature scaling), and selective prediction.

IMPORTANT: Does NOT import train.py or any training globals. Reconstructs the model,
normalization statistics, and class ordering strictly from the saved checkpoint (best.pt).
"""

import argparse
import csv
import hashlib
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader

from data import build_dataset, load_arrays
from models import build_model


def load_model_from_checkpoint(ckpt_path: str, device: torch.device):
    """Reconstruct model and metadata purely from best.pt."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(ckpt["model_name"], ckpt.get("model_kwargs", {})).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict_logits(
    model: torch.nn.Module,
    images: np.ndarray,
    labels: np.ndarray,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    device: torch.device,
    batch_size: int = 256,
    num_workers: int = 0,
    mask_mode: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Run eval() + no_grad() inference and return (logits, labels, throughput_img_per_sec)."""
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    model.eval()
    ds = build_dataset(images, labels, train=False, mean=tuple(mean), std=tuple(std), mask_mode=mask_mode)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    logits_list, y_list = [], []
    t0 = time.perf_counter()
    for x, y in loader:
        out = model(x.to(device))
        logits_list.append(out.float().cpu())
        y_list.append(y)
    elapsed = max(time.perf_counter() - t0, 1e-9)

    logits = torch.cat(logits_list, dim=0).numpy()
    ys = torch.cat(y_list, dim=0).numpy()
    throughput = float(len(ys) / elapsed)
    return logits, ys, throughput


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(temperature, 1e-6)
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=1, keepdims=True)


def compute_ece_and_bins(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> Tuple[float, List[Dict[str, float]]]:
    """Return ECE and per-bin accuracy/confidence/count for reliability diagrams."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    bins_info = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            bin_acc = float(acc[mask].mean())
            bin_conf = float(conf[mask].mean())
            ece += (cnt / len(y)) * abs(bin_acc - bin_conf)
        else:
            bin_acc = float("nan")
            bin_conf = float("nan")
        bins_info.append({
            "bin_lo": lo,
            "bin_hi": hi,
            "bin_center": 0.5 * (lo + hi),
            "count": cnt,
            "acc": bin_acc,
            "conf": bin_conf,
        })
    return float(ece), bins_info


def fit_temperature(val_logits: np.ndarray, val_y: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on the VALIDATION split by minimizing NLL."""
    def nll(T: float) -> float:
        probs = softmax_np(val_logits, temperature=T)
        p_true = np.clip(probs[np.arange(len(val_y)), val_y], 1e-12, 1.0)
        return float(-np.log(p_true).mean())

    res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def compute_risk_coverage(probs: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """Compute risk-coverage curve by sorting samples descending by max confidence."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    errors = (pred != y).astype(np.float64)

    order = np.argsort(-conf, kind="mergesort")
    sorted_err = errors[order]
    n = len(y)
    cum_err = np.cumsum(sorted_err)
    k = np.arange(1, n + 1)
    coverages = k / n
    risks = cum_err / k

    # Largest coverage where error rate stays <= 0.10 (ignoring tiny-k noise with k >= 20)
    valid = np.where((k >= 20) & (risks <= 0.10))[0]
    cov_at_10pct = float(coverages[valid[-1]]) if len(valid) > 0 else 0.0

    # Risk at 80% coverage (for Discussion Q3)
    idx_80 = min(n - 1, max(0, int(round(0.80 * n)) - 1))
    risk_at_80cov = float(risks[idx_80])

    # Downsample curve to 100 evenly spaced points for JSON storage
    sample_idx = np.unique(np.linspace(19, n - 1, 100).astype(int))
    return {
        "coverage_at_10pct_error": round(cov_at_10pct, 4),
        "error_at_80pct_coverage": round(risk_at_80cov, 4),
        "coverages": coverages[sample_idx].tolist(),
        "risks": risks[sample_idx].tolist(),
    }


def compute_metrics_dict(probs: np.ndarray, y: np.ndarray, classes: List[str]) -> Dict[str, Any]:
    """Compute full metrics dictionary matching §2.4 & §3.3."""
    pred = probs.argmax(axis=1)
    labels = list(range(len(classes)))
    ece_val, bins_info = compute_ece_and_bins(probs, y, n_bins=15)

    y_mel = (y == 4).astype(int)
    p_mel = probs[:, 4]
    mel_thresholds = {}
    for th in (0.2, 0.3, 0.5):
        pred_pos = (p_mel >= th).astype(int)
        tp = int(((pred_pos == 1) & (y_mel == 1)).sum())
        fn = int(((pred_pos == 0) & (y_mel == 1)).sum())
        tn = int(((pred_pos == 0) & (y_mel == 0)).sum())
        fp = int(((pred_pos == 1) & (y_mel == 0)).sum())
        mel_thresholds[f"{th:.2f}"] = {
            "sensitivity": round(tp / max(tp + fn, 1), 4),
            "specificity": round(tn / max(tn + fp, 1), 4),
            "tp": tp, "fn": fn, "tn": tn, "fp": fp,
        }

    return {
        "acc": float((pred == y).mean()),
        "bacc": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
        "per_class_recall": recall_score(y, pred, average=None, labels=labels, zero_division=0).tolist(),
        "per_class_f1": f1_score(y, pred, average=None, labels=labels, zero_division=0).tolist(),
        "auc_ovr": float(roc_auc_score(y, probs, multi_class="ovr", average="macro")),
        "auc_mel": float(roc_auc_score(y_mel, p_mel)),
        "ece": ece_val,
        "reliability_bins": bins_info,
        "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
        "mel_binary": {"auc_mel": float(roc_auc_score(y_mel, p_mel)), "thresholds": mel_thresholds},
        "selective_prediction": compute_risk_coverage(probs, y),
    }


def write_predictions_csv(out_csv: str, probs: np.ndarray, classes: List[str]) -> str:
    """Write predictions CSV with the exact contract columns and return its MD5 checksum."""
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    # Contract validation: row sum == 1 within 1e-5
    row_sum_err = float(np.max(np.abs(probs.sum(axis=1) - 1.0)))
    if row_sum_err >= 1e-5:
        raise AssertionError(f"Probability row sum error {row_sum_err:.2e} >= 1e-5")

    header = ["index"] + [f"prob_{c}" for c in classes] + ["pred", "confidence"]
    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(len(probs)):
            row = [i] + [f"{probs[i, c]:.6f}" for c in range(len(classes))] + [int(preds[i]), f"{confs[i]:.6f}"]
            writer.writerow(row)

    h = hashlib.md5()
    with open(out_csv, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def run_inference(
    ckpt_path: str,
    data_path: str,
    split: str,
    out_csv: str,
    metrics_out: Optional[str] = None,
    batch_size: int = 256,
    verify_determinism: bool = False,
    fit_temp_val: bool = True,
) -> Dict[str, Any]:
    """Execute Part D inference contract for one checkpoint."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model_from_checkpoint(ckpt_path, device)
    classes = ckpt["classes"]
    mean = tuple(ckpt["mean"])
    std = tuple(ckpt["std"])
    mask_mode = ckpt.get("mask_mode", None)

    arrays = load_arrays(data_path)
    logits, y, throughput = predict_logits(
        model, arrays[f"{split}_x"], arrays[f"{split}_y"], mean, std, device,
        batch_size=batch_size, mask_mode=mask_mode,
    )
    probs = softmax_np(logits, temperature=1.0)
    md5_first = write_predictions_csv(out_csv, probs, classes)

    metrics = compute_metrics_dict(probs, y, classes)
    metrics.update({
        "ckpt": ckpt_path,
        "model": ckpt["model_name"],
        "seed": ckpt["seed"],
        "split": split,
        "params": ckpt["params"],
        "throughput_img_per_sec": round(throughput, 2),
        "device": str(device),
        "csv_md5": md5_first,
    })

    if fit_temp_val:
        val_logits, val_y, _ = predict_logits(
            model, arrays["val_x"], arrays["val_y"], mean, std, device,
            batch_size=batch_size, mask_mode=mask_mode,
        )
        temp = fit_temperature(val_logits, val_y)
        cal_probs = softmax_np(logits, temperature=temp)
        cal_ece, cal_bins = compute_ece_and_bins(cal_probs, y, n_bins=15)
        metrics["temperature_scaling"] = {
            "temperature": round(temp, 4),
            "ece_before": round(metrics["ece"], 4),
            "ece_after": round(cal_ece, 4),
            "ece_improvement": round(metrics["ece"] - cal_ece, 4),
            "calibrated_bins": cal_bins,
        }

    if verify_determinism:
        # Check 1: batch size invariance (batch_size=32 vs batch_size=256, max diff < 1e-6)
        logits_bs32, _, _ = predict_logits(
            model, arrays[f"{split}_x"], arrays[f"{split}_y"], mean, std, device,
            batch_size=32, mask_mode=mask_mode,
        )
        probs_bs32 = softmax_np(logits_bs32, temperature=1.0)
        max_bs_diff = float(np.max(np.abs(probs - probs_bs32)))

        # Check 2: repeat run exact MD5 match
        tmp_csv = out_csv + ".repeat_check"
        logits_rep, _, _ = predict_logits(
            model, arrays[f"{split}_x"], arrays[f"{split}_y"], mean, std, device,
            batch_size=batch_size, mask_mode=mask_mode,
        )
        md5_second = write_predictions_csv(tmp_csv, softmax_np(logits_rep, 1.0), classes)
        os.remove(tmp_csv)

        metrics["determinism_check"] = {
            "batch_size_max_abs_diff": max_bs_diff,
            "batch_size_invariant": bool(max_bs_diff < 1e-6),
            "md5_run1": md5_first,
            "md5_run2": md5_second,
            "md5_identical": bool(md5_first == md5_second),
        }

    if metrics_out is None:
        metrics_out = os.path.splitext(out_csv)[0] + "_metrics.json"
    os.makedirs(os.path.dirname(metrics_out) or ".", exist_ok=True)
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(
        f"[infer] {ckpt['model_name']} s{ckpt['seed']} ({split}): acc={metrics['acc']:.4f} "
        f"macro_f1={metrics['macro_f1']:.4f} ece={metrics['ece']:.4f} "
        f"throughput={throughput:.1f} img/s md5={md5_first[:10]}",
        flush=True,
    )
    return metrics


def plot_calibration_and_selective(
    model_metrics: Dict[str, Dict[str, Any]], fig_dir: str
) -> None:
    """Plot 15-bin reliability diagrams (before & after TS) and risk-coverage curves."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(fig_dir, exist_ok=True)
    order = [m for m in ("mlp", "cnn", "vit") if m in model_metrics]
    colors = {"mlp": "#6366F1", "cnn": "#2563EB", "vit": "#059669"}
    labels = {"mlp": "MLP", "cnn": "CNN", "vit": "ViT"}

    # Reliability diagram: 2 rows (before TS, after TS) x len(order) cols
    fig, axes = plt.subplots(2, len(order), figsize=(4.4 * len(order), 7.6), dpi=180, sharex=True, sharey=True)
    if len(order) == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for col, m in enumerate(order):
        info = model_metrics[m]
        ts = info.get("temperature_scaling", {})
        for row, (title_suffix, bins, ece_val) in enumerate([
            (f"Before TS (ECE={info['ece']:.4f})", info["reliability_bins"], info["ece"]),
            (
                f"After TS T={ts.get('temperature', 1.0):.2f} (ECE={ts.get('ece_after', info['ece']):.4f})",
                ts.get("calibrated_bins", info["reliability_bins"]),
                ts.get("ece_after", info["ece"]),
            ),
        ]):
            ax = axes[row, col]
            ax.plot([0, 1], [0, 1], "k--", linewidth=1.1, label="Perfect calibration")
            centers = [b["bin_center"] for b in bins if b["count"] > 0]
            accs = [b["acc"] for b in bins if b["count"] > 0]
            confs = [b["conf"] for b in bins if b["count"] > 0]
            ax.bar(centers, accs, width=1.0 / 15.0 * 0.85, color=colors[m], alpha=0.65, edgecolor="#1F2937", label="Bin accuracy")
            ax.plot(confs, accs, "o-", color="#DC2626", markersize=3.5, linewidth=1.2, label="Gap")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.3, linestyle="--")
            ax.set_title(f"{labels[m]} — {title_suffix}", fontsize=9.5, fontweight="bold")
            if row == 1:
                ax.set_xlabel("Predicted Confidence", fontsize=9.5)
            if col == 0:
                ax.set_ylabel("Empirical Accuracy", fontsize=9.5)
            if row == 0 and col == 0:
                ax.legend(loc="upper left", fontsize=8, frameon=True)

    fig.suptitle("Reliability Diagrams (15 Equal-Width Bins, Seed 0 Test Split)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(os.path.join(fig_dir, "calibration_reliability.png"), bbox_inches="tight")
    plt.close(fig)

    # Risk-coverage curve
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=180)
    for m in order:
        sp = model_metrics[m]["selective_prediction"]
        cov_10 = sp["coverage_at_10pct_error"]
        ax.plot(
            sp["coverages"],
            sp["risks"],
            linewidth=2.0,
            color=colors[m],
            label=f"{labels[m]} (cov@10% err = {cov_10*100:.1f}%, err@80% cov = {sp['error_at_80pct_coverage']*100:.1f}%)",
        )
    ax.axhline(0.10, color="#DC2626", linestyle="--", linewidth=1.2, label="10% error threshold")
    ax.axvline(0.80, color="#6B7280", linestyle=":", linewidth=1.1, label="80% coverage")
    ax.set_xlabel("Coverage (fraction of predicted samples)", fontsize=10)
    ax.set_ylabel("Selective Risk (error rate)", fontsize=10)
    ax.set_title("Risk-Coverage Curves on DermaMNIST Test Split (Seed 0)", fontsize=11.5, fontweight="bold")
    ax.set_xlim(0.05, 1.01)
    ax.set_ylim(0.0, 0.30)
    ax.grid(alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "selective_risk_coverage.png"), bbox_inches="tight")
    plt.close(fig)


def parse_args():
    ap = argparse.ArgumentParser(description="Standalone inference for Assignment 5 (Part D)")
    ap.add_argument("--ckpt", required=True, help="Path to best.pt checkpoint")
    ap.add_argument("--split", choices=["train", "val", "test"], default="test")
    ap.add_argument("--out", required=True, help="Output CSV path")
    ap.add_argument("--metrics-out", default=None, help="Output metrics JSON path")
    ap.add_argument("--data", default="../assignment5-data/dermamnist_28.npz")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--verify-determinism", action="store_true")
    ap.add_argument("--no-temp-scaling", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    run_inference(
        ckpt_path=args.ckpt,
        data_path=args.data,
        split=args.split,
        out_csv=args.out,
        metrics_out=args.metrics_out,
        batch_size=args.batch_size,
        verify_determinism=args.verify_determinism,
        fit_temp_val=not args.no_temp_scaling,
    )


if __name__ == "__main__":
    main()
