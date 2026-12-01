#!/usr/bin/env python3
"""Data loading, deterministic preprocessing, masking, nested subsets, and EDA for DermaMNIST (28x28)."""

import json
import os
from typing import Dict, Optional, Tuple

import numpy as np

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_NAMES_EN = [
    "Actinic keratoses",
    "Basal cell carcinoma",
    "Benign keratosis",
    "Dermatofibroma",
    "Melanoma",
    "Melanocytic nevus",
    "Vascular lesion",
]
CLASS_NAMES_ZH = [
    "光化性角化病",
    "基底细胞癌",
    "良性角化病",
    "皮肤纤维瘤",
    "黑色素瘤",
    "黑色素细胞痣",
    "血管性病变",
]

# Official training-split-only channel statistics (0-1 scale, 7007 train images)
MEAN = (0.7631, 0.5381, 0.5614)
STD = (0.1366, 0.1543, 0.1692)


def load_arrays(path: str) -> Dict[str, np.ndarray]:
    """Load official DermaMNIST train/val/test splits without re-splitting."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset file not found: {path}")
    d = np.load(path)
    out = {}
    for split in ("train", "val", "test"):
        out[f"{split}_x"] = d[f"{split}_images"].astype(np.uint8)
        out[f"{split}_y"] = d[f"{split}_labels"].ravel().astype(np.int64)
    return out


def get_nested_subset_indices(n_samples: int, fraction: float, seed: int = 0) -> np.ndarray:
    """Return deterministic nested subset indices (10% ⊂ 25% ⊂ 50% ⊂ 100%)."""
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_samples)
    k = max(1, int(round(n_samples * fraction)))
    return np.sort(perm[:k])


def apply_spatial_mask_np(img: np.ndarray, mask_mode: Optional[str]) -> np.ndarray:
    """Apply spatial mask to a (H, W, C) image array for visualization."""
    if mask_mode is None or mask_mode == "full":
        return img.copy()
    masked = np.zeros_like(img)
    if mask_mode == "border_only":
        masked = img.copy()
        masked[4:24, 4:24, :] = 0
    elif mask_mode == "center_only":
        masked[4:24, 4:24, :] = img[4:24, 4:24, :]
    else:
        raise ValueError(f"Unknown mask_mode: {mask_mode}")
    return masked


def run_eda(data_path: str, fig_dir: str) -> Dict:
    """Run data exploration and generate class distribution and sample grid figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(fig_dir, exist_ok=True)
    arrays = load_arrays(data_path)

    stats = {"splits": {}, "classes": CLASSES}
    counts_by_split = {}
    for split in ("train", "val", "test"):
        x = arrays[f"{split}_x"]
        y = arrays[f"{split}_y"]
        counts = np.bincount(y, minlength=len(CLASSES))
        counts_by_split[split] = counts
        xf = x.astype(np.float64) / 255.0
        stats["splits"][split] = {
            "n": int(len(y)),
            "counts": {c: int(cnt) for c, cnt in zip(CLASSES, counts)},
            "pct": {c: round(100.0 * float(cnt) / len(y), 2) for c, cnt in zip(CLASSES, counts)},
            "mean": [round(float(v), 4) for v in xf.mean(axis=(0, 1, 2))],
            "std": [round(float(v), 4) for v in xf.std(axis=(0, 1, 2))],
        }

    # Check dark border/corner vignette artifact prevalence on train set
    tr_f = arrays["train_x"].astype(np.float32) / 255.0
    corners = np.stack([
        tr_f[:, :3, :3, :].mean(axis=(1, 2, 3)),
        tr_f[:, :3, -3:, :].mean(axis=(1, 2, 3)),
        tr_f[:, -3:, :3, :].mean(axis=(1, 2, 3)),
        tr_f[:, -3:, -3:, :].mean(axis=(1, 2, 3)),
    ], axis=1)
    stats["train_dark_corner_pct"] = round(float((corners.min(axis=1) < 0.25).mean() * 100.0), 2)

    # Figure 1: Class distribution across splits
    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=180)
    idx = np.arange(len(CLASSES))
    width = 0.26
    colors = ["#2563EB", "#10B981", "#F59E0B"]
    for offset, split, color in zip([-width, 0.0, width], ("train", "val", "test"), colors):
        cnts = counts_by_split[split]
        bars = ax.bar(idx + offset, cnts, width=width, label=f"{split} (N={cnts.sum()})", color=color, alpha=0.9)
        for bar, val in zip(bars, cnts):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 45,
                str(val),
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=0,
            )

    ax.set_xticks(idx)
    ax.set_xticklabels([f"{i}: {c}" for i, c in enumerate(CLASSES)], fontsize=9.5)
    ax.set_ylabel("Number of Images", fontsize=10)
    ax.set_title("DermaMNIST (28x28) Class Distribution Across Official Splits", fontsize=11.5, fontweight="bold")
    ax.set_ylim(0, max(counts_by_split["train"]) * 1.13)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=9.5)
    fig.tight_layout()
    dist_path = os.path.join(fig_dir, "eda_class_dist.png")
    fig.savefig(dist_path, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: 3 sample images per class (from training split, deterministic first 3)
    fig, axes = plt.subplots(len(CLASSES), 3, figsize=(5.4, 9.8), dpi=180)
    for cls_idx, cls_name in enumerate(CLASSES):
        sample_indices = np.where(arrays["train_y"] == cls_idx)[0][:3]
        for col, s_idx in enumerate(sample_indices):
            ax = axes[cls_idx, col]
            ax.imshow(arrays["train_x"][s_idx], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(
                    f"{cls_idx}: {cls_name}\n(n={counts_by_split['train'][cls_idx]})",
                    fontsize=9,
                    rotation=0,
                    labelpad=42,
                    va="center",
                    fontweight="bold",
                )
            if cls_idx == 0:
                ax.set_title(f"Sample {col + 1}", fontsize=9.5, fontweight="bold")
            ax.set_xlabel(f"idx={s_idx}", fontsize=7.5, color="#4B5563")
    fig.suptitle("DermaMNIST Training Samples (3 per Class, 28x28 RGB)", fontsize=11.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0.06, 0.0, 1.0, 0.985])
    samples_path = os.path.join(fig_dir, "eda_samples.png")
    fig.savefig(samples_path, bbox_inches="tight")
    plt.close(fig)

    stats_path = os.path.join(fig_dir, "eda_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    return stats


# --------------------------------------------------------------------------- PyTorch Dataset & Loaders

def _require_torch():
    try:
        import torch
        from torch.utils.data import DataLoader, Dataset
        from torchvision import transforms
        from PIL import Image
        return torch, DataLoader, Dataset, transforms, Image
    except ImportError as exc:
        raise ImportError(
            "PyTorch, torchvision, and Pillow are required for training/inference. "
            "Install via: pip install -r requirements.txt"
        ) from exc


def apply_spatial_mask_tensor(x, mask_mode: Optional[str]):
    """Zero out center 20x20 ('border_only') or outer 4px border ('center_only') on (C, H, W) tensor."""
    if mask_mode is None or mask_mode == "full":
        return x
    if mask_mode == "border_only":
        out = x.clone()
        out[:, 4:24, 4:24] = 0.0
        return out
    if mask_mode == "center_only":
        out = x.new_zeros(x.shape)
        out[:, 4:24, 4:24] = x[:, 4:24, 4:24]
        return out
    raise ValueError(f"Unknown mask_mode: {mask_mode}")


try:
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:
    _TorchDataset = object


class DermaDataset(_TorchDataset):
    """Picklable PyTorch Dataset matching the exact reference augmentation and normalization pipeline."""

    def __init__(
        self,
        imgs: np.ndarray,
        lbls: np.ndarray,
        train: bool = False,
        mean: Tuple[float, float, float] = MEAN,
        std: Tuple[float, float, float] = STD,
        mask_mode: Optional[str] = None,
    ):
        _, _, _, transforms, _ = _require_torch()
        self.images = imgs
        self.labels = lbls
        self.mask_mode = mask_mode
        if train:
            self.tf = transforms.Compose([
                transforms.RandomResizedCrop(28, scale=(0.7, 1.0), antialias=True),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(0.1, 0.1, 0.1, 0.02),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        from PIL import Image

        x = self.tf(Image.fromarray(self.images[i]))
        x = apply_spatial_mask_tensor(x, self.mask_mode)
        return x, int(self.labels[i])


def build_dataset(
    images: np.ndarray,
    labels: np.ndarray,
    train: bool = False,
    mean: Tuple[float, float, float] = MEAN,
    std: Tuple[float, float, float] = STD,
    mask_mode: Optional[str] = None,
):
    """Create a PyTorch Dataset matching the exact reference augmentation and normalization pipeline."""
    _require_torch()
    return DermaDataset(images, labels, train=train, mean=mean, std=std, mask_mode=mask_mode)


def make_loaders(
    arrays: Dict[str, np.ndarray],
    batch_size: int = 128,
    eval_batch_size: int = 256,
    num_workers: int = 4,
    subset_frac: float = 1.0,
    subset_seed: int = 0,
    mask_mode: Optional[str] = None,
    pin_memory: bool = True,
    mean: Tuple[float, float, float] = MEAN,
    std: Tuple[float, float, float] = STD,
):
    """Build train, val, and test DataLoaders matching the reference protocol (num_workers=4, drop_last=True)."""
    _, DataLoader, _, _, _ = _require_torch()

    tr_x, tr_y = arrays["train_x"], arrays["train_y"]
    if subset_frac < 1.0:
        idx = get_nested_subset_indices(len(tr_y), subset_frac, seed=subset_seed)
        tr_x, tr_y = tr_x[idx], tr_y[idx]

    effective_batch = min(batch_size, len(tr_y))
    drop_last = len(tr_y) >= batch_size

    train_ds = build_dataset(tr_x, tr_y, train=True, mean=mean, std=std, mask_mode=mask_mode)
    val_ds = build_dataset(arrays["val_x"], arrays["val_y"], train=False, mean=mean, std=std, mask_mode=mask_mode)
    test_ds = build_dataset(arrays["test_x"], arrays["test_y"], train=False, mean=mean, std=std, mask_mode=mask_mode)

    train_loader = DataLoader(
        train_ds,
        batch_size=effective_batch,
        shuffle=True,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader
