"""
IS-RNA-Scout v5.1 Phase 1 轻量化模型训练与验证脚本（scripts/train_v5_phase1_models.py）：
1) 在 val_30 (320 条跨门蛋白) 上拟合 ESM-2 TemperatureScaler T*，计算 NLL/ECE 校准前后指标，保存至 models/esm2_temp_scaler.json；
2) 在零泄露 Layer 2 真实边界集（data/v5_train/real_boundary_loci.jsonl）上带 ±200 bp 随机裁切抖动训练
   BoundaryDilatedCNN1D (extra_embed_dim=0 可插拔 Evo-PIN 接口)，保存至 models/cnn1d_boundary_best.pt；
3) 并行预计算 128x128 ViennaRNA BPPM 并缓存，训练 BPPMNet2D (in_channels=1 可插拔 Minerva 接口)，
   保存至 models/cnn2d_bppm_best.pt，并验证 val 3-class Macro-F1 与 Grad-CAM 输出。
全程严格零触碰 Layer 3 (50) 与 Layer 3b (30)！
"""
from __future__ import annotations

import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from Bio.Seq import Seq
from peft import PeftModel
from sklearn.metrics import classification_report, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.models.bayesian_calibrator import TemperatureScaler, softmax_np
from src.models.cnn1d_boundary import BoundaryDilatedCNN1D, encode_dna_onehot
from src.models.cnn2d_bppm import BPPMNet2D, FOLD_CLASSES, compute_bppm_matrix

os.environ["HF_HUB_OFFLINE"] = "1"
ESM2_BASE = "facebook/esm2_t33_650M_UR50D"
LABEL_MAP = {"OTHER_OR_NEG": 0, "IS110": 1, "IS1111": 2}


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs = (preds == labels).astype(np.float64)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        mask = (confs > bins[i]) & (confs <= bins[i + 1]) if i > 0 else (confs >= bins[i]) & (confs <= bins[i + 1])
        if mask.any():
            ece += (mask.sum() / len(labels)) * abs(accs[mask].mean() - confs[mask].mean())
    return float(ece)


def fit_esm2_temperature_scaler() -> dict[str, Any]:
    """Step A：在 Layer 1 val_30 上拟合 ESM-2 650M LoRA 温度校准器 T*。"""
    t0 = time.perf_counter()
    df_val = pd.read_csv("data/splits/val_30.csv")
    adapter_dir = "models/esm2_650m_lora_best"
    tok = AutoTokenizer.from_pretrained(adapter_dir, local_files_only=True)
    base = AutoModelForSequenceClassification.from_pretrained(
        ESM2_BASE, num_labels=3, torch_dtype=torch.bfloat16, local_files_only=True
    )
    model = PeftModel.from_pretrained(base, adapter_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    seqs = df_val["sequence"].astype(str).tolist()
    labels = np.array([LABEL_MAP[str(x)] for x in df_val["label"]], dtype=np.int64)
    all_logits = []
    for i in range(0, len(seqs), 16):
        chunk = seqs[i : i + 16]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
        with torch.no_grad():
            logits = model(**enc).logits.float().cpu().numpy()
        all_logits.append(logits)
    logits_np = np.concatenate(all_logits, axis=0)
    del model, base
    torch.cuda.empty_cache()

    scaler = TemperatureScaler()
    fit_info = scaler.fit(logits_np, labels, grid=(0.5, 5.0, 181))
    probs_before = softmax_np(logits_np, temperature=1.0)
    probs_after = softmax_np(logits_np, temperature=scaler.temperature)
    ece_before = compute_ece(probs_before, labels)
    ece_after = compute_ece(probs_after, labels)
    macro_f1 = float(f1_score(labels, probs_after.argmax(axis=1), average="macro"))

    out_payload = {
        "temperature": fit_info["temperature"],
        "n_val_30": len(labels),
        "nll_before": fit_info["nll_before"],
        "nll_after": fit_info["nll_after"],
        "ece_before": round(ece_before, 4),
        "ece_after": round(ece_after, 4),
        "val_30_macro_f1": round(macro_f1, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    Path("models/esm2_temp_scaler.json").write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[TEMP SCALER]", json.dumps(out_payload, ensure_ascii=False))
    return out_payload


def make_oriented_crop(rec: dict[str, Any], win_len: int = 1200, jitter_bp: int = 200, rng: random.Random | None = None) -> tuple[str, int, int]:
    """
    提取按 RNA 5'->3' 方向对齐的 1200 bp 基因组窗口（带 ±jitter_bp 随机裁切抖动），
    防止 1D CNN 背诵固定 ORF 偏移量。返回 (oriented_seq, rel_start, rel_end)。
    """
    seq = rec["seq"].upper()
    n = len(seq)
    rs, re_pos = int(rec["rna_start"]), int(rec["rna_end"])
    rna_len = re_pos - rs
    center = (rs + re_pos) // 2
    shift = rng.randint(-jitter_bp, jitter_bp) if rng is not None and jitter_bp > 0 else 0
    crop_s = max(0, min(n - win_len, center - win_len // 2 + shift))
    crop_e = min(n, crop_s + win_len)
    if crop_e - crop_s < win_len:
        crop_s = max(0, crop_e - win_len)
    sub = seq[crop_s:crop_e]
    rel_s = rs - crop_s
    rel_e = re_pos - crop_s
    if rec["strand"] == "-":
        sub = str(Seq(sub).reverse_complement())
        L = len(sub)
        rel_s, rel_e = L - rel_e, L - rel_s
    return sub, rel_s, rel_e


def train_cnn1d_boundary() -> dict[str, Any]:
    """Step B：训练带 ±200 bp 随机裁切抖动的 1D 空洞残差边界 CNN（保留 extra_embed_dim 接口）。"""
    t0 = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)
    rng = random.Random(42)

    rows = [json.loads(l) for l in open("data/v5_train/real_boundary_loci.jsonl", encoding="utf-8") if l.strip()]
    # 严防伪边界监督：1D 边界 CNN 仅使用真实精确边界位点（排除固定窗长补充位点）
    rows = [r for r in rows if r.get("exact_target_boundary", True)]
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    print(f"[CNN1D] Real-boundary loci: train={len(train_rows)}, val={len(val_rows)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BoundaryDilatedCNN1D(in_channels=4, hidden=64, dilations=(1, 2, 4, 8, 16), extra_embed_dim=0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    epochs = 50
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    pos_weight = torch.tensor([25.0, 2.5, 25.0], device=device).view(1, 3, 1)

    L = 1200
    best_val_iou = -1.0
    best_metrics: dict[str, Any] = {}
    out_pt = Path("models/cnn1d_boundary_best.pt")

    def build_xy_batch(batch_rows: list[dict], jitter: int) -> tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        for r in batch_rows:
            sub, rs, re_pos = make_oriented_crop(r, win_len=L, jitter_bp=jitter, rng=rng)
            if not (10 <= rs < re_pos <= len(sub) - 10):
                sub, rs, re_pos = make_oriented_crop(r, win_len=L, jitter_bp=0, rng=None)
            x = encode_dna_onehot(sub, target_len=L)
            y = np.zeros((3, L), dtype=np.float32)
            # 高斯软标签（±4 bp）提升单碱基边界收敛稳定性
            for d in range(-4, 5):
                w = float(np.exp(-(d * d) / (2 * 2.0 * 2.0)))
                if 0 <= rs + d < L:
                    y[0, rs + d] = max(y[0, rs + d], w)
                if 0 <= re_pos + d < L:
                    y[2, re_pos + d] = max(y[2, re_pos + d], w)
            y[1, max(0, rs) : min(L, re_pos)] = 1.0
            xs.append(x)
            ys.append(y)
        return torch.from_numpy(np.stack(xs)).to(device), torch.from_numpy(np.stack(ys)).to(device)

    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(train_rows)
        tot_loss = 0.0
        for i in range(0, len(train_rows), 24):
            xb, yb = build_xy_batch(train_rows[i : i + 24], jitter=200)
            opt.zero_grad()
            logits = model(xb)
            loss = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.item()) * len(xb)
        sched.step()

        if ep % 5 == 0 or ep == epochs:
            model.eval()
            ious, e5s, e3s = [], [], []
            for vr in val_rows:
                sub, rs, re_pos = make_oriented_crop(vr, win_len=L, jitter_bp=0, rng=None)
                wins = model.extract_top_k_windows(sub, flank_genomic_start=0, min_len=100, max_len=450, top_k=1, device=device)
                if wins:
                    ps, pe = wins[0]["rna_start"], wins[0]["rna_end"]
                    inter = max(0, min(pe, re_pos) - max(ps, rs))
                    union = max(1, max(pe, re_pos) - min(ps, rs))
                    ious.append(inter / union)
                    e5s.append(abs(ps - rs))
                    e3s.append(abs(pe - re_pos))
                else:
                    ious.append(0.0)
            mean_iou = float(np.mean(ious)) if ious else 0.0
            med_iou = float(np.median(ious)) if ious else 0.0
            print(f"[CNN1D] Ep {ep:02d}/{epochs} loss={tot_loss/len(train_rows):.4f} | val_mean_iou={mean_iou:.4f} val_med_iou={med_iou:.4f} mae5={np.mean(e5s) if e5s else -1:.1f} mae3={np.mean(e3s) if e3s else -1:.1f}")
            if mean_iou > best_val_iou:
                best_val_iou = mean_iou
                out_pt.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), out_pt)
                best_metrics = {
                    "best_epoch": ep,
                    "n_train": len(train_rows),
                    "n_val": len(val_rows),
                    "val_mean_iou": round(mean_iou, 4),
                    "val_median_iou": round(med_iou, 4),
                    "val_iou_ge_0_8_rate": round(sum(x >= 0.8 for x in ious) / max(1, len(ious)), 4),
                    "val_mae_5p_bp": round(float(np.mean(e5s)), 2) if e5s else None,
                    "val_mae_3p_bp": round(float(np.mean(e3s)), 2) if e3s else None,
                    "val_median_ae_5p_bp": round(float(np.median(e5s)), 2) if e5s else None,
                    "val_median_ae_3p_bp": round(float(np.median(e3s)), 2) if e3s else None,
                    "params": int(sum(p.numel() for p in model.parameters())),
                    "extra_embed_dim": 0,
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                }

    print("[CNN1D BEST]", json.dumps(best_metrics, ensure_ascii=False))
    return best_metrics


def _bppm_worker(seq: str) -> np.ndarray:
    return compute_bppm_matrix(seq, size=128)


def train_cnn2d_bppm() -> dict[str, Any]:
    """Step C：并行预计算 128x128 BPPM 缓存并训练 2D BPPM CNN（保留 in_channels=1 Minerva 接口）+ Grad-CAM 验证。"""
    t0 = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)

    rows = [json.loads(l) for l in open("data/v5_train/cnn2d_bppm_dataset.jsonl", encoding="utf-8") if l.strip()]
    cache_npz = Path("data/v5_train/cnn2d_bppm_cache.npz")
    if cache_npz.exists():
        loaded = np.load(cache_npz)
        X_all = loaded["X"]
        if len(X_all) != len(rows):
            cache_npz.unlink()
    if not cache_npz.exists():
        print(f"[CNN2D] Precomputing {len(rows)} ViennaRNA 128x128 BPPMs with 8 workers...")
        seqs = [r["rna_seq"] for r in rows]
        with ProcessPoolExecutor(max_workers=8) as ex:
            mats = list(ex.map(_bppm_worker, seqs, chunksize=8))
        X_all = np.stack(mats, axis=0).astype(np.float32)  # (N, 128, 128)
        np.savez_compressed(cache_npz, X=X_all)
        print(f"[CNN2D] Cached BPPMs -> {cache_npz} in {time.perf_counter() - t0:.1f}s")

    Y_all = np.array([int(r["fold_label"]) for r in rows], dtype=np.int64)
    # 按类别做稳健 80/20 分层切分（避免单类 val 样本过少仅 3 例）并平衡 FAKE_HAIRPIN 负样本上限（防 5:1 偏置）
    rng_np = np.random.default_rng(42)
    tr_idx, va_idx = [], []
    for cls_id in (0, 1, 2):
        c_indices = np.where(Y_all == cls_id)[0]
        rng_np.shuffle(c_indices)
        if cls_id == 0 and len(c_indices) > 150:
            c_indices = c_indices[:150]
        n_va = max(8, int(round(len(c_indices) * 0.22)))
        va_idx.extend(c_indices[:n_va].tolist())
        tr_idx.extend(c_indices[n_va:].tolist())
    tr_idx = np.array(tr_idx, dtype=np.int64)
    va_idx = np.array(va_idx, dtype=np.int64)

    X_tr, Y_tr = X_all[tr_idx][:, None, :, :], Y_all[tr_idx]
    X_va, Y_va = X_all[va_idx][:, None, :, :], Y_all[va_idx]
    print(f"[CNN2D] Balanced train={len(X_tr)} {np.bincount(Y_tr, minlength=3).tolist()} | val={len(X_va)} {np.bincount(Y_va, minlength=3).tolist()}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BPPMNet2D(num_classes=3, in_channels=1).to(device)
    counts = np.maximum(np.bincount(Y_tr, minlength=3), 1)
    weights = torch.tensor(counts.sum() / (3.0 * counts), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=2e-3)
    epochs = 50
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    X_tr_t, Y_tr_t = torch.from_numpy(X_tr).to(device), torch.from_numpy(Y_tr).to(device)
    X_va_t = torch.from_numpy(X_va).to(device)

    best_f1 = -1.0
    best_report: dict[str, Any] = {}
    out_pt = Path("models/cnn2d_bppm_best.pt")

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(X_tr_t), device=device)
        tot = 0.0
        for i in range(0, len(X_tr_t), 24):
            idx = perm[i : i + 24]
            xb = X_tr_t[idx]
            if ep < epochs - 5:
                noise = torch.randn_like(xb) * 0.02
                xb = torch.clamp(xb + 0.5 * (noise + noise.transpose(-1, -2)), 0.0, 1.0)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), Y_tr_t[idx], weight=weights, label_smoothing=0.06)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(idx)
        sched.step()

        model.eval()
        with torch.no_grad():
            va_preds = model(X_va_t).argmax(dim=-1).cpu().numpy()
        mf1 = float(f1_score(Y_va, va_preds, average="macro"))
        if ep % 10 == 0 or ep == epochs:
            print(f"[CNN2D] Ep {ep:02d}/{epochs} loss={tot/len(X_tr_t):.4f} | val_macro_f1={mf1:.4f}")
        if mf1 > best_f1:
            best_f1 = mf1
            out_pt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), out_pt)
            rep = classification_report(Y_va, va_preds, target_names=list(FOLD_CLASSES), output_dict=True, zero_division=0)
            best_report = {
                "best_epoch": ep,
                "n_train": int(len(X_tr)),
                "n_val": int(len(X_va)),
                "val_macro_f1": round(mf1, 4),
                "val_accuracy": round(float((va_preds == Y_va).mean()), 4),
                "per_class_f1": {k: round(float(rep[k]["f1-score"]), 4) for k in FOLD_CLASSES},
                "params": int(sum(p.numel() for p in model.parameters())),
                "in_channels": 1,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }

    # 验证最优模型 Grad-CAM 输出并保存示例矩阵供绘图
    model.load_state_dict(torch.load(out_pt, map_location=device))
    gradcam_samples = {}
    for target_cls, cname in [(1, "IS110_FOLD"), (2, "IS1111_FOLD")]:
        cands = [int(idx) for idx in va_idx if Y_all[idx] == target_cls]
        if cands:
            idx0 = cands[0]
            cam, probs = model.compute_gradcam(X_all[idx0], target_class=target_cls, device=device)
            gradcam_samples[cname] = {
                "sample_id": rows[idx0]["sample_id"],
                "cam_shape": list(cam.shape),
                "cam_max": round(float(cam.max()), 4),
                "cam_mean": round(float(cam.mean()), 4),
                "probs": probs,
            }
            np.savez_compressed(f"data/v5_train/gradcam_example_{cname.lower()}.npz", bppm=X_all[idx0], cam=cam)

    best_report["gradcam_verified"] = gradcam_samples
    print("[CNN2D BEST]", json.dumps(best_report, ensure_ascii=False))
    return best_report


def main():
    report = {
        "temperature_scaler": fit_esm2_temperature_scaler(),
        "cnn1d_boundary": train_cnn1d_boundary(),
        "cnn2d_bppm": train_cnn2d_bppm(),
    }
    Path("logs/v5_phase1_training_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== PHASE 1 TRAINING COMPLETE -> logs/v5_phase1_training_report.json ===")


if __name__ == "__main__":
    main()
