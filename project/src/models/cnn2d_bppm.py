"""
IS-RNA-Scout v5.0 — 2D BPPM 碱基配对概率矩阵卷积判别器 + Grad-CAM 可解释性模块
核心职责：
1) 调用 ViennaRNA (RNA.fold_compound.bpp 或 RNAfold -p) 提取 LxL 碱基配对概率矩阵（BPPM）并缩放至 128x128；
2) 使用轻量 2D CNN 判别 IS110_FOLD / IS1111_FOLD / FAKE_HAIRPIN，替代宽松的 R4 启发式阈值；
3) 内置 Grad-CAM，直接可视化 2D CNN 聚焦在 Bridge/seekRNA 双内环的注意力热力图。
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FOLD_CLASSES = ("FAKE_HAIRPIN", "IS110_FOLD", "IS1111_FOLD")


def compute_bppm_matrix(rna_seq: str, size: int = 128) -> np.ndarray:
    """提取 RNA 的 LxL 碱基配对概率矩阵并缩放为 (size, size) float32 矩阵。"""
    seq = rna_seq.upper().replace("T", "U")
    L = len(seq)
    mat = np.zeros((L, L), dtype=np.float32)

    # 优先走 ViennaRNA Python 绑定（毫秒级，无磁盘 I/O）
    try:
        import RNA  # type: ignore

        fc = RNA.fold_compound(seq)
        fc.pf()
        bpp = fc.bpp()
        for i in range(1, L + 1):
            for j in range(i + 1, L + 1):
                p = float(bpp[i][j])
                if p > 1e-4:
                    mat[i - 1, j - 1] = p
                    mat[j - 1, i - 1] = p
    except Exception:
        # 回退至 RNAfold -p CLI 解析 *_dp.ps
        try:
            with tempfile.TemporaryDirectory() as td:
                subprocess.run(
                    ["RNAfold", "-p", "--noPS"],
                    input=f">q\n{seq}\n",
                    text=True,
                    cwd=td,
                    capture_output=True,
                    check=True,
                    timeout=20,
                )
                dp_files = list(Path(td).glob("*_dp.ps"))
                if dp_files:
                    ubox_re = re.compile(r"^(\d+)\s+(\d+)\s+([0-9.eE+-]+)\s+ubox$")
                    for line in dp_files[0].read_text(encoding="utf-8", errors="ignore").splitlines():
                        m = ubox_re.match(line.strip())
                        if m:
                            i, j, sqrt_p = int(m.group(1)) - 1, int(m.group(2)) - 1, float(m.group(3))
                            if 0 <= i < L and 0 <= j < L:
                                p = sqrt_p * sqrt_p
                                mat[i, j] = p
                                mat[j, i] = p
        except Exception:
            pass

    t = torch.from_numpy(mat).unsqueeze(0).unsqueeze(0)
    resized = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[0, 0].numpy()
    return resized.astype(np.float32)


class BPPMNet2D(nn.Module):
    """轻量 4 层 2D 卷积网络，支持直接提取最后卷积层特征与梯度用于 Grad-CAM。"""

    def __init__(self, num_classes: int = 3, in_channels: int = 1):
        """in_channels=1 为纯 ViennaRNA BPPM；in_channels=2 支持融合 Minerva 免比对共变接触图。"""
        super().__init__()
        self.in_channels = in_channels
        self.conv1 = nn.Sequential(nn.Conv2d(in_channels, 16, 3, padding=1), nn.BatchNorm2d(16), nn.GELU(), nn.MaxPool2d(2))
        self.conv2 = nn.Sequential(nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(), nn.MaxPool2d(2))
        self.conv3 = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(), nn.MaxPool2d(2))
        self.conv4 = nn.Sequential(nn.Conv2d(64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.GELU())
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(96, num_classes)
        self._last_feat: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.conv2(h)
        h = self.conv3(h)
        h = self.conv4(h)
        self._last_feat = h
        if h.requires_grad:
            h.retain_grad()
        g = self.pool(h).flatten(1)
        return self.fc(g)

    def predict_probs(self, bppm_128: np.ndarray, device: str = "cpu") -> dict[str, float]:
        self.eval()
        with torch.no_grad():
            x = torch.from_numpy(bppm_128).unsqueeze(0).unsqueeze(0).to(device)
            probs = torch.softmax(self.forward(x), dim=-1)[0].cpu().numpy()
        return {k: round(float(probs[i]), 4) for i, k in enumerate(FOLD_CLASSES)}

    def compute_gradcam(self, bppm_128: np.ndarray, target_class: int | None = None, device: str = "cpu") -> tuple[np.ndarray, dict[str, float]]:
        """生成与 128x128 BPPM 对齐的 Grad-CAM 注意力热力图（值域 [0, 1]）。"""
        self.eval()
        x = torch.from_numpy(bppm_128).unsqueeze(0).unsqueeze(0).to(device)
        x.requires_grad_(True)
        logits = self.forward(x)
        probs = torch.softmax(logits, dim=-1)[0].detach().cpu().numpy()
        cls_idx = int(np.argmax(probs)) if target_class is None else int(target_class)

        self.zero_grad()
        logits[0, cls_idx].backward()
        assert self._last_feat is not None and self._last_feat.grad is not None
        weights = self._last_feat.grad.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = F.relu((weights * self._last_feat).sum(dim=1, keepdim=True))  # (1, 1, H, W)
        cam = F.interpolate(cam, size=bppm_128.shape, mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()
        if cam.max() > 1e-8:
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        return cam.astype(np.float32), {k: round(float(probs[i]), 4) for i, k in enumerate(FOLD_CLASSES)}


def main():
    parser = argparse.ArgumentParser(description="Train/Inspect IS-RNA-Scout v5.0 2D BPPM CNN")
    parser.add_argument("--train_jsonl", type=str, default="", help="含 rna_seq 与 fold_label (0=FAKE,1=IS110,2=IS1111)")
    parser.add_argument("--out_pt", type=str, default="models/cnn2d_bppm_best.pt")
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BPPMNet2D().to(device)
    if not args.train_jsonl or not Path(args.train_jsonl).exists():
        dummy = np.random.rand(128, 128).astype(np.float32)
        cam, probs = model.compute_gradcam(dummy, device=device)
        print(f"[OK] BPPMNet2D Grad-CAM shape={cam.shape}, probs={probs}, params={sum(p.numel() for p in model.parameters()):,}")
        return

    rows = [json.loads(l) for l in open(args.train_jsonl, encoding="utf-8") if l.strip()]
    X = np.stack([compute_bppm_matrix(r["rna_seq"], size=128) for r in rows])[:, None, :, :]
    Y = np.array([int(r["fold_label"]) for r in rows], dtype=np.int64)

    X_t, Y_t = torch.from_numpy(X).to(device), torch.from_numpy(Y).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    model.train()
    for ep in range(1, args.epochs + 1):
        perm = torch.randperm(len(X_t), device=device)
        tot = 0.0
        for i in range(0, len(X_t), 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            loss = F.cross_entropy(model(X_t[idx]), Y_t[idx])
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(idx)
        if ep % 5 == 0 or ep == args.epochs:
            print(f"[CNN2D] Epoch {ep:02d}/{args.epochs} loss={tot / len(X_t):.4f}")

    Path(args.out_pt).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out_pt)
    print(f"[SAVED] {args.out_pt}")


if __name__ == "__main__":
    main()
