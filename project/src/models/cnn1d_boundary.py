"""
IS-RNA-Scout v5.0 — 1D 空洞残差卷积网络（1D Dilated ResNet-CNN, SpliceAI 风格）
核心职责：
当 minimap2 无近缘空位命中且缺乏高置信 0-1 mm 亚末端 IR（尤其是经典 IS110）时，
对转座酶上下游 DNA 序列（4x1200 One-Hot）逐碱基预测 [5'边界, ncRNA内部, 3'边界] 概率曲线，
并为 LE / RE 各输出 Top-2 候选窗口供 DeepSeek-7B 主动编排与 PPO 精修。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3, "U": 3}


def encode_dna_onehot(seq: str, target_len: int = 1200) -> np.ndarray:
    """将 DNA 序列编码为 (4, target_len) float32 One-Hot 张量（不足补 0，超长截断）。"""
    arr = np.zeros((4, target_len), dtype=np.float32)
    s = seq.upper()[:target_len]
    for i, ch in enumerate(s):
        idx = BASE_TO_IDX.get(ch)
        if idx is not None:
            arr[idx, i] = 1.0
    return arr


class DilatedResBlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 7, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        return F.gelu(x + h)


class BoundaryDilatedCNN1D(nn.Module):
    """轻量多尺度空洞残差 1D CNN：输入 (B, 4, L) -> 输出 (B, 3, L) logits [5'_bound, interior, 3'_bound]。"""

    def __init__(
        self,
        in_channels: int = 4,
        hidden: int = 64,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16),
        extra_embed_dim: int = 0,
    ):
        super().__init__()
        self.extra_embed_dim = extra_embed_dim
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, hidden, kernel_size=9, padding=4),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
        )
        # v5.1 可插拔基因组语言模型特征适配器（如 Evo 2 / Evo-PIN 逐碱基嵌入，默认 0 保持轻量）
        self.glm_proj = nn.Conv1d(extra_embed_dim, hidden, kernel_size=1) if extra_embed_dim > 0 else None
        self.blocks = nn.ModuleList([DilatedResBlock1D(hidden, kernel_size=7, dilation=d) for d in dilations])
        self.head = nn.Conv1d(hidden, 3, kernel_size=1)

    def forward(self, x: torch.Tensor, glm_embeds: torch.Tensor | None = None) -> torch.Tensor:
        h = self.stem(x)
        if self.glm_proj is not None and glm_embeds is not None:
            h = h + self.glm_proj(glm_embeds)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)

    @torch.no_grad()
    def extract_top_k_windows(
        self,
        flank_seq: str,
        flank_genomic_start: int,
        min_len: int = 120,
        max_len: int = 430,
        top_k: int = 2,
        device: str = "cpu",
    ) -> list[dict[str, Any]]:
        """从逐碱基 5'/3' 概率峰值中解码 Top-K 物理合法候选窗口。"""
        self.eval()
        L = len(flank_seq)
        if L < min_len:
            return []
        x = torch.from_numpy(encode_dna_onehot(flank_seq, target_len=L)).unsqueeze(0).to(device)
        probs = torch.sigmoid(self.forward(x))[0].cpu().numpy()  # (3, L)
        p5, p_in, p3 = probs[0], probs[1], probs[2]

        # 取 5' 与 3' 各自前 8 个峰值组合打分
        cand_starts = np.argsort(p5)[-8:][::-1]
        cand_ends = np.argsort(p3)[-8:][::-1]
        scored: list[dict[str, Any]] = []
        for s in cand_starts:
            for e in cand_ends:
                wlen = int(e - s)
                if min_len <= wlen <= max_len:
                    score = float(0.4 * p5[s] + 0.4 * p3[e] + 0.2 * np.mean(p_in[s:e]))
                    scored.append({
                        "rna_start": int(flank_genomic_start + s),
                        "rna_end": int(flank_genomic_start + e),
                        "rna_len": wlen,
                        "cnn1d_score": round(score, 4),
                        "source": "cnn1d_dilated",
                    })
        scored.sort(key=lambda d: d["cnn1d_score"], reverse=True)
        # 简单 NMS 去重（中心偏移 < 30 bp 视为同窗口）
        kept: list[dict[str, Any]] = []
        for c in scored:
            if all(abs(c["rna_start"] - k["rna_start"]) + abs(c["rna_end"] - k["rna_end"]) >= 40 for k in kept):
                kept.append(c)
            if len(kept) >= top_k:
                break
        return kept


def main():
    parser = argparse.ArgumentParser(description="Train/Verify IS-RNA-Scout v5.0 1D Dilated Boundary CNN")
    parser.add_argument("--train_jsonl", type=str, default="", help="Layer 2 零泄露训练 JSONL（含 flank_seq, rel_start, rel_end）")
    parser.add_argument("--out_pt", type=str, default="models/cnn1d_boundary_best.pt")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BoundaryDilatedCNN1D().to(device)
    if not args.train_jsonl or not Path(args.train_jsonl).exists():
        print("[INFO] 未提供 --train_jsonl，执行架构前向自检...")
        dummy = torch.randn(2, 4, 1200, device=device)
        out = model(dummy)
        print(f"[OK] BoundaryDilatedCNN1D output shape={tuple(out.shape)}, params={sum(p.numel() for p in model.parameters()):,}")
        return

    records = [json.loads(line) for line in open(args.train_jsonl, encoding="utf-8") if line.strip()]
    X, Y = [], []
    for r in records:
        seq = r["flank_seq"]
        rs, re_ = int(r["rel_start"]), int(r["rel_end"])
        L = 1200
        if not (0 <= rs < re_ <= L):
            continue
        x = encode_dna_onehot(seq, target_len=L)
        y = np.zeros((3, L), dtype=np.float32)
        y[0, max(0, rs - 3):min(L, rs + 4)] = 1.0
        y[1, rs:re_] = 1.0
        y[2, max(0, re_ - 3):min(L, re_ + 4)] = 1.0
        X.append(x)
        Y.append(y)

    X_t = torch.from_numpy(np.stack(X)).to(device)
    Y_t = torch.from_numpy(np.stack(Y)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    pos_weight = torch.tensor([25.0, 3.0, 25.0], device=device).view(1, 3, 1)

    model.train()
    for ep in range(1, args.epochs + 1):
        perm = torch.randperm(len(X_t), device=device)
        total_loss = 0.0
        for i in range(0, len(X_t), 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            logits = model(X_t[idx])
            loss = F.binary_cross_entropy_with_logits(logits, Y_t[idx], pos_weight=pos_weight)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * len(idx)
        if ep % 5 == 0 or ep == args.epochs:
            print(f"[CNN1D] Epoch {ep:02d}/{args.epochs} loss={total_loss / len(X_t):.4f}")

    Path(args.out_pt).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out_pt)
    print(f"[SAVED] {args.out_pt}")


if __name__ == "__main__":
    main()
