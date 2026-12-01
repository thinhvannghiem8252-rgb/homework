#!/usr/bin/env python3
"""Training pipeline for Assignment 5 (Parts A/B/C) strictly aligned with the reference protocol."""

import argparse
import copy
import csv
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score, roc_auc_score

from data import CLASSES, MEAN, STD, load_arrays, make_loaders
from models import build_model, count_parameters


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds with deterministic cuDNN."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) with 15 equal-width bins."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == 0:
            mask = (conf >= edges[i]) & (conf <= edges[i + 1])
        else:
            mask = (conf > edges[i]) & (conf <= edges[i + 1])
        if mask.sum() > 0:
            ece += mask.mean() * abs(acc[mask].mean() - conf[mask].mean())
    return float(ece)


def compute_mel_binary_metrics(probs: np.ndarray, y: np.ndarray, thresholds=(0.2, 0.3, 0.5)) -> Dict[str, Any]:
    """Derived binary task (§3.2): melanoma (class 4) vs rest using continuous mel probability."""
    y_bin = (y == 4).astype(int)
    p_mel = probs[:, 4]
    auc_mel = float(roc_auc_score(y_bin, p_mel))
    by_thresh = {}
    for th in thresholds:
        pred_pos = (p_mel >= th).astype(int)
        tp = int(((pred_pos == 1) & (y_bin == 1)).sum())
        fn = int(((pred_pos == 0) & (y_bin == 1)).sum())
        tn = int(((pred_pos == 0) & (y_bin == 0)).sum())
        fp = int(((pred_pos == 1) & (y_bin == 0)).sum())
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        by_thresh[f"{th:.2f}"] = {
            "sensitivity": round(float(sens), 4),
            "specificity": round(float(spec), 4),
            "tp": tp,
            "fn": fn,
            "tn": tn,
            "fp": fp,
        }
    return {"auc_mel": auc_mel, "thresholds": by_thresh}


def compute_all_metrics(probs: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """Compute all 6 mandatory metrics (§3.3) plus confusion matrix and mel binary analysis."""
    pred = probs.argmax(axis=1)
    labels = list(range(len(CLASSES)))
    return {
        "acc": float((pred == y).mean()),
        "bacc": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
        "per_class_recall": recall_score(y, pred, average=None, labels=labels, zero_division=0).tolist(),
        "per_class_f1": f1_score(y, pred, average=None, labels=labels, zero_division=0).tolist(),
        "auc_ovr": float(roc_auc_score(y, probs, multi_class="ovr", average="macro")),
        "auc_mel": float(roc_auc_score((y == 4).astype(int), probs[:, 4])),
        "ece": compute_ece(probs, y, n_bins=15),
        "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
        "mel_binary": compute_mel_binary_metrics(probs, y),
    }


@torch.no_grad()
def evaluate_probs(model: nn.Module, loader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    """Run deterministic inference in eval() mode and return softmax probabilities and ground-truth labels."""
    model.eval()
    probs_list, y_list = [], []
    for x, y in loader:
        logits = model(x.to(device))
        probs_list.append(F.softmax(logits.float(), dim=1).cpu())
        y_list.append(y)
    return torch.cat(probs_list, dim=0).numpy(), torch.cat(y_list, dim=0).numpy()


def get_peak_memory_mb(device: torch.device) -> float:
    """Return peak GPU memory (CUDA) or peak process RSS (CPU) in MB."""
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        h_proc = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(h_proc, ctypes.byref(counters), counters.cb):
            return float(counters.PeakWorkingSetSize / (1024 ** 2))
        return 0.0
    import resource
    # ru_maxrss is in KB on Linux, bytes on macOS
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss / (1024 ** 2))
    return float(rss / 1024.0)


def train_one_run(
    model_name: str,
    seed: int,
    data_path: str,
    out_dir: str,
    epochs: int = 40,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 0.05,
    label_smoothing: float = 0.1,
    warmup_epochs: int = 3,
    num_workers: int = 4,
    model_kwargs: Optional[Dict[str, Any]] = None,
    subset_frac: float = 1.0,
    mask_mode: Optional[str] = None,
    device_str: Optional[str] = None,
) -> Dict[str, Any]:
    """Train a single model/seed run, saving best.pt, log.csv, and test_metrics.json."""
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device(device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    set_seed(seed)
    arrays = load_arrays(data_path)
    pin_memory = device.type == "cuda"
    train_loader, val_loader, test_loader = make_loaders(
        arrays=arrays,
        batch_size=batch_size,
        eval_batch_size=256,
        num_workers=num_workers,
        subset_frac=subset_frac,
        subset_seed=seed,
        mask_mode=mask_mode,
        pin_memory=pin_memory,
    )

    kwargs = dict(model_kwargs or {})
    model = build_model(model_name, kwargs).to(device)
    n_params = count_parameters(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = len(train_loader) * epochs
    warmup_steps = len(train_loader) * warmup_epochs

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_f1 = -1.0
    best_epoch = -1
    best_state = None

    log_path = os.path.join(out_dir, "log.csv")
    log_rows = []
    t_start = time.time()

    print(
        f"[train] model={model_name} kwargs={kwargs} params={n_params/1e6:.3f}M "
        f"seed={seed} subset={subset_frac} mask={mask_mode} device={device}",
        flush=True,
    )

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        running_loss = 0.0
        n_seen = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=pin_memory)
            y = y.to(device, non_blocking=pin_memory)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.item()) * y.size(0)
            n_seen += y.size(0)

        train_loss = running_loss / max(n_seen, 1)
        val_probs, val_y = evaluate_probs(model, val_loader, device)
        val_pred = val_probs.argmax(axis=1)
        val_acc = float((val_pred == val_y).mean())
        val_macro_f1 = float(f1_score(val_y, val_pred, average="macro", labels=list(range(len(CLASSES))), zero_division=0))
        current_lr = float(optimizer.param_groups[0]["lr"])
        ep_secs = time.time() - ep_t0

        log_rows.append({
            "epoch": ep,
            "train_loss": round(train_loss, 6),
            "val_acc": round(val_acc, 6),
            "val_macro_f1": round(val_macro_f1, 6),
            "lr": round(current_lr, 8),
            "seconds": round(ep_secs, 3),
        })

        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())

        print(
            f"  epoch {ep:02d}/{epochs}  loss={train_loss:.4f}  val_acc={val_acc:.4f}  "
            f"val_macro_f1={val_macro_f1:.4f}  lr={current_lr:.2e}  ({ep_secs:.1f}s)",
            flush=True,
        )

    total_seconds = time.time() - t_start
    peak_mem_mb = get_peak_memory_mb(device)

    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["epoch", "train_loss", "val_acc", "val_macro_f1", "lr", "seconds"]
        )
        writer.writeheader()
        writer.writerows(log_rows)

    ckpt_path = os.path.join(out_dir, "best.pt")
    checkpoint = {
        "state_dict": best_state,
        "model_name": model_name,
        "model_kwargs": kwargs,
        "classes": list(CLASSES),
        "mean": list(MEAN),
        "std": list(STD),
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_macro_f1": float(best_val_f1),
        "params": n_params,
        "subset_frac": subset_frac,
        "mask_mode": mask_mode,
        "protocol": {
            "optimizer": "AdamW",
            "lr": lr,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
            "epochs": epochs,
            "label_smoothing": label_smoothing,
            "warmup_epochs": warmup_epochs,
            "num_workers": num_workers,
        },
    }
    torch.save(checkpoint, ckpt_path)

    model.load_state_dict(best_state)
    test_probs, test_y = evaluate_probs(model, test_loader, device)
    res = compute_all_metrics(test_probs, test_y)
    res.update({
        "model": model_name,
        "model_kwargs": kwargs,
        "seed": seed,
        "params": n_params,
        "best_epoch": best_epoch,
        "best_val_macro_f1": float(best_val_f1),
        "avg_epoch_seconds": round(total_seconds / max(epochs, 1), 3),
        "total_seconds": round(total_seconds, 2),
        "peak_memory_mb": round(peak_mem_mb, 2),
        "device": str(device),
        "subset_frac": subset_frac,
        "mask_mode": mask_mode,
        "ckpt_path": ckpt_path,
    })

    metrics_path = os.path.join(out_dir, "test_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print(
        f"[done] {model_name} s{seed}: acc={res['acc']:.4f} bacc={res['bacc']:.4f} "
        f"macro_f1={res['macro_f1']:.4f} auc_ovr={res['auc_ovr']:.4f} "
        f"auc_mel={res['auc_mel']:.4f} ece={res['ece']:.4f} time={total_seconds:.1f}s",
        flush=True,
    )
    return res


def parse_args():
    ap = argparse.ArgumentParser(description="Train MLP/CNN/ViT on DermaMNIST (28x28)")
    ap.add_argument("--model", choices=["mlp", "cnn", "vit"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--warmup-epochs", type=int, default=3)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=256, help="MLP hidden width (256 or 512)")
    ap.add_argument("--disable-pos-embed", action="store_true", help="Zero & freeze ViT pos_embed")
    ap.add_argument("--subset-frac", type=float, default=1.0, help="Nested train subset fraction")
    ap.add_argument("--mask-mode", choices=["full", "border_only", "center_only"], default="full")
    ap.add_argument("--data", default="../assignment5-data/dermamnist_28.npz")
    ap.add_argument("--out-dir", default=None)
    return ap.parse_args()


def main():
    args = parse_args()
    model_kwargs: Dict[str, Any] = {}
    if args.model == "mlp":
        model_kwargs["hidden"] = args.hidden
    elif args.model == "vit" and args.disable_pos_embed:
        model_kwargs["disable_pos_embed"] = True

    out_dir = args.out_dir or os.path.join("runs", f"{args.model}_s{args.seed}")
    mask_mode = None if args.mask_mode == "full" else args.mask_mode
    train_one_run(
        model_name=args.model,
        seed=args.seed,
        data_path=args.data,
        out_dir=out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        warmup_epochs=args.warmup_epochs,
        num_workers=args.num_workers,
        model_kwargs=model_kwargs,
        subset_frac=args.subset_frac,
        mask_mode=mask_mode,
    )


if __name__ == "__main__":
    main()
