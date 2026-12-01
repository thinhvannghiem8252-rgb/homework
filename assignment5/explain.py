#!/usr/bin/env python3
"""Part E: Self-implemented Grad-CAM (CNN) and Attention Rollout (ViT) with mandatory self-checks.

No external attribution libraries (pytorch-grad-cam, captum, timm) are used.
All heatmaps use the same normalization rule: per-image min-max scaling to [0, 1].
"""

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from data import CLASSES, load_arrays
from infer import load_model_from_checkpoint, predict_logits, softmax_np


def minmax_normalize(arr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Per-image min-max normalization to [0, 1]."""
    lo = float(arr.min())
    hi = float(arr.max())
    if hi - lo < eps:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32)


def upsample_7x7_to_28x28(grid_7x7: np.ndarray) -> np.ndarray:
    """Bilinearly upsample a 7x7 attribution grid to 28x28 and min-max normalize to [0, 1]."""
    t = torch.from_numpy(grid_7x7).float().unsqueeze(0).unsqueeze(0)
    up = F.interpolate(t, size=(28, 28), mode="bilinear", align_corners=False)[0, 0].numpy()
    return minmax_normalize(up)


class GradCAM:
    """Self-implemented Grad-CAM using register_forward_hook and tensor.register_hook (§4.7a)."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module, inputs, output):
        self.activations = output
        if output.requires_grad:
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad):
        self.gradients = grad

    def remove(self):
        if self._fwd_handle is not None:
            self._fwd_handle.remove()
            self._fwd_handle = None

    def compute(self, x: torch.Tensor, target_class: Optional[int] = None) -> Dict[str, Any]:
        """Compute 7x7 Grad-CAM map and 28x28 bilinearly upsampled map for a single (1, 3, 28, 28) tensor."""
        self.model.eval()
        self.activations = None
        self.gradients = None

        x_in = x.clone().detach().requires_grad_(True)
        logits = self.model(x_in)
        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())

        self.model.zero_grad(set_to_none=True)
        score = logits[0, target_class]  # Pre-softmax logit y^c
        score.backward()

        assert self.activations is not None, "Forward hook did not capture activations."
        assert self.gradients is not None, "Tensor hook did not capture gradients."

        A = self.activations[0].detach()   # (K, 7, 7)
        G = self.gradients[0].detach()     # (K, 7, 7)
        assert A.shape[-2:] == (7, 7), f"Expected 7x7 feature map, got {tuple(A.shape)}"

        # alpha_k = (1 / 49) * sum_{i,j} d(y^c)/d(A^k_{ij})
        alpha = G.mean(dim=(1, 2))  # (K,)
        raw_linear = torch.sum(alpha[:, None, None] * A, dim=0)  # sum_k alpha_k A^k (pre-ReLU)
        cam_7x7 = F.relu(raw_linear)                             # L^c = ReLU(sum_k alpha_k A^k)

        raw_np = raw_linear.cpu().numpy().astype(np.float32)
        cam_7x7_np = cam_7x7.cpu().numpy().astype(np.float32)
        cam_28x28_np = upsample_7x7_to_28x28(cam_7x7_np)

        probs = F.softmax(logits.detach().float(), dim=1)[0].cpu().numpy()
        return {
            "target_class": int(target_class),
            "probs": probs,
            "raw_pre_relu_7x7": raw_np,
            "cam_7x7": cam_7x7_np,
            "cam_7x7_norm": minmax_normalize(cam_7x7_np),
            "cam_28x28": cam_28x28_np,
        }


def run_gradcam_self_checks(cnn_model: torch.nn.Module, sample_tensor: torch.Tensor, device: torch.device) -> Dict[str, Any]:
    """Run the two mandatory Grad-CAM self-checks from §4.7(a)."""
    gcam = GradCAM(cnn_model, cnn_model.target_layer)
    try:
        # Check 1: Element-wise relationship between sum_k alpha_k A^k (pre-ReLU) and L^c
        out_real = gcam.compute(sample_tensor.to(device))
        raw = out_real["raw_pre_relu_7x7"]
        lc = out_real["cam_7x7"]
        expected_lc = np.maximum(raw, 0.0)
        max_elem_err = float(np.max(np.abs(lc - expected_lc)))
        frac_positive = float((raw > 0).mean())
        frac_clipped = float((raw < 0).mean())

        # Check 2: All-zero input image -> L^c should have no directional lesion structure
        zero_in = torch.zeros((1, 3, 28, 28), dtype=torch.float32, device=device)
        out_zero = gcam.compute(zero_in)
        zero_cam = out_zero["cam_7x7"]
        zero_std = float(np.std(zero_cam))
        zero_max = float(np.max(zero_cam))
        zero_min = float(np.min(zero_cam))
        sym_h = float(np.max(np.abs(zero_cam - np.flip(zero_cam, axis=1))))
        sym_v = float(np.max(np.abs(zero_cam - np.flip(zero_cam, axis=0))))
        mirror_symmetry_max_err = max(sym_h, sym_v)
        std_ratio_vs_real = float(zero_std / max(float(np.std(lc)), 1e-8))
        no_directional_structure_passed = bool(mirror_symmetry_max_err < 1e-4 and zero_std < 0.02)
    finally:
        gcam.remove()

    return {
        "check1_pre_relu_vs_relu": {
            "max_abs_error": max_elem_err,
            "passed": bool(max_elem_err < 1e-6),
            "fraction_positive_cells": round(frac_positive, 4),
            "fraction_negative_clipped_cells": round(frac_clipped, 4),
            "raw_min": round(float(raw.min()), 6),
            "raw_max": round(float(raw.max()), 6),
        },
        "check2_zero_input": {
            "cam_7x7_min": round(zero_min, 6),
            "cam_7x7_max": round(zero_max, 6),
            "cam_7x7_std": round(zero_std, 6),
            "is_constant_or_zero": bool(zero_std < 1e-4),
            "mirror_symmetry_max_err": round(mirror_symmetry_max_err, 8),
            "std_ratio_vs_real": round(std_ratio_vs_real, 6),
            "no_directional_structure_passed": no_directional_structure_passed,
            "note": "Small symmetric border variance comes from 6x Conv(padding=1) + BatchNorm2d bias.",
        },
    }


@torch.no_grad()
def compute_attention_rollout(vit_model: torch.nn.Module, x: torch.Tensor) -> Dict[str, Any]:
    """Self-implemented Attention Rollout (Abnar & Zuidema, 2020) for SmallViT (§4.7b).

    A_hat^(l) = 0.5 * A_avg^(l) + 0.5 * I
    Rollout = A_hat^(L) @ A_hat^(L-1) @ ... @ A_hat^(1)
    Takes Rollout[0, 1:] reshaped to 7x7, bilinearly upsampled to 28x28.
    """
    vit_model.eval()
    logits, attns = vit_model(x, return_attention=True)
    # Each element in attns has shape (1, heads, 50, 50)
    num_tokens = attns[0].shape[-1]
    eye = torch.eye(num_tokens, device=x.device, dtype=torch.float32)

    rollout = eye.clone()
    for attn_l in attns:
        a_avg = attn_l[0].float().mean(dim=0)  # Average across 4 heads -> (50, 50)
        a_hat = 0.5 * a_avg + 0.5 * eye
        # Re-normalize rows to sum to 1 for numerical stability
        a_hat = a_hat / a_hat.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        rollout = a_hat @ rollout

    cls_to_patches = rollout[0, 1:].cpu().numpy().astype(np.float32)  # (49,)
    grid_7x7 = cls_to_patches.reshape(7, 7)
    probs = F.softmax(logits.detach().float(), dim=1)[0].cpu().numpy()

    # Spatial entropy (useful for pos_embed ablation analysis)
    p = cls_to_patches / max(float(cls_to_patches.sum()), 1e-12)
    entropy = float(-(p * np.log(np.clip(p, 1e-12, 1.0))).sum())

    return {
        "probs": probs,
        "rollout_7x7": grid_7x7,
        "rollout_7x7_norm": minmax_normalize(grid_7x7),
        "rollout_28x28": upsample_7x7_to_28x28(grid_7x7),
        "spatial_entropy": round(entropy, 4),
    }


def select_six_cases(probs: np.ndarray, y: np.ndarray) -> List[Dict[str, Any]]:
    """Select 6 test indices covering the 3 mandatory regimes (2 per regime)."""
    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    correct = np.where(preds == y)[0]
    wrong = np.where(preds != y)[0]

    # 1. Correct & high confidence: prefer diverse classes (including mel/bcc if available)
    corr_high_order = correct[np.argsort(-confs[correct])]
    high_chosen = []
    seen_cls = set()
    for idx in corr_high_order:
        if int(y[idx]) not in seen_cls:
            high_chosen.append(int(idx))
            seen_cls.add(int(y[idx]))
        if len(high_chosen) == 2:
            break
    while len(high_chosen) < 2 and len(corr_high_order) > len(high_chosen):
        cand = int(corr_high_order[len(high_chosen)])
        if cand not in high_chosen:
            high_chosen.append(cand)

    # 2. Correct & low confidence
    corr_low_order = correct[np.argsort(confs[correct])]
    low_chosen = [int(i) for i in corr_low_order[:2]]

    # 3. Incorrect (prioritize melanoma misses, then highest-confidence errors)
    wrong_mel = [int(i) for i in wrong if int(y[i]) == 4]
    wrong_mel.sort(key=lambda i: -float(confs[i]))
    wrong_other = [int(i) for i in wrong if int(y[i]) != 4]
    wrong_other.sort(key=lambda i: -float(confs[i]))
    err_chosen = (wrong_mel[:1] + wrong_other[:1]) if wrong_mel else wrong_other[:2]
    if len(err_chosen) < 2:
        err_chosen = [int(i) for i in wrong[np.argsort(-confs[wrong])][:2]]

    cases = []
    for regime, indices in [
        ("correct_high_conf", high_chosen),
        ("correct_low_conf", low_chosen),
        ("incorrect", err_chosen),
    ]:
        for idx in indices:
            cases.append({
                "index": idx,
                "regime": regime,
                "true_label": int(y[idx]),
                "true_class": CLASSES[int(y[idx])],
                "pred_label": int(preds[idx]),
                "pred_class": CLASSES[int(preds[idx])],
                "confidence": round(float(confs[idx]), 4),
            })
    return cases


def save_triple_figure(
    img_rgb: np.ndarray,
    heatmap_28: np.ndarray,
    out_path: str,
    title: str,
    method_name: str,
) -> None:
    """Save a 3-panel figure: original image, heatmap (with colorbar), and 0.4-alpha overlay."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2), dpi=180)
    axes[0].imshow(img_rgb, interpolation="nearest")
    axes[0].set_title("Original (28x28)", fontsize=9.5, fontweight="bold")
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    im = axes[1].imshow(heatmap_28, cmap="jet", vmin=0.0, vmax=1.0, interpolation="nearest")
    axes[1].set_title(f"{method_name}\n(per-image min-max [0, 1])", fontsize=9.5, fontweight="bold")
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.set_label("Normalized Attribution", fontsize=8)

    axes[2].imshow(img_rgb, interpolation="nearest")
    axes[2].imshow(heatmap_28, cmap="jet", vmin=0.0, vmax=1.0, alpha=0.4, interpolation="nearest")
    axes[2].set_title("Overlay (alpha = 0.4)", fontsize=9.5, fontweight="bold")
    axes[2].set_xticks([])
    axes[2].set_yticks([])

    fig.suptitle(title, fontsize=10.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def normalize_image_tensor(img_uint8: np.ndarray, mean: Tuple[float, float, float], std: Tuple[float, float, float]) -> torch.Tensor:
    arr = img_uint8.astype(np.float32) / 255.0
    arr = (arr - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    return torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)


def run_explain(
    cnn_ckpt: str,
    vit_ckpt: str,
    data_path: str,
    fig_dir: str,
    summary_out: Optional[str] = None,
) -> Dict[str, Any]:
    """Run full Part E attribution pipeline: self-checks, 12 triple figures, and CNN vs ViT grid."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(fig_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arrays = load_arrays(data_path)
    test_x, test_y = arrays["test_x"], arrays["test_y"]

    cnn_model, cnn_meta = load_model_from_checkpoint(cnn_ckpt, device)
    vit_model, vit_meta = load_model_from_checkpoint(vit_ckpt, device)

    cnn_logits, _, _ = predict_logits(
        cnn_model, test_x, test_y, tuple(cnn_meta["mean"]), tuple(cnn_meta["std"]), device
    )
    vit_logits, _, _ = predict_logits(
        vit_model, test_x, test_y, tuple(vit_meta["mean"]), tuple(vit_meta["std"]), device
    )
    cnn_probs = softmax_np(cnn_logits)
    vit_probs = softmax_np(vit_logits)

    # 1. Grad-CAM self-checks on first test image
    sample0 = normalize_image_tensor(test_x[0], tuple(cnn_meta["mean"]), tuple(cnn_meta["std"]))
    self_checks = run_gradcam_self_checks(cnn_model, sample0, device)

    # 2. Select 6 CNN cases and 6 ViT cases (total 12 triple figures)
    cnn_cases = select_six_cases(cnn_probs, test_y)
    vit_cases = select_six_cases(vit_probs, test_y)

    gcam = GradCAM(cnn_model, cnn_model.target_layer)
    try:
        for i, case in enumerate(cnn_cases, start=1):
            idx = case["index"]
            x_t = normalize_image_tensor(test_x[idx], tuple(cnn_meta["mean"]), tuple(cnn_meta["std"])).to(device)
            res = gcam.compute(x_t, target_class=case["pred_label"])
            out_file = os.path.join(fig_dir, f"explain_cnn_{i:02d}_{case['regime']}.png")
            title = (
                f"CNN Grad-CAM #{i} [{case['regime']}] | test idx={idx} | "
                f"true={case['true_class']}, pred={case['pred_class']} (conf={case['confidence']:.3f})"
            )
            save_triple_figure(test_x[idx], res["cam_28x28"], out_file, title, "CNN Grad-CAM")
            case["figure"] = os.path.basename(out_file)
            case["center_mass_ratio"] = round(float(res["cam_28x28"][4:24, 4:24].mean() / max(res["cam_28x28"].mean(), 1e-8)), 4)

        for i, case in enumerate(vit_cases, start=1):
            idx = case["index"]
            x_t = normalize_image_tensor(test_x[idx], tuple(vit_meta["mean"]), tuple(vit_meta["std"])).to(device)
            res = compute_attention_rollout(vit_model, x_t)
            out_file = os.path.join(fig_dir, f"explain_vit_{i:02d}_{case['regime']}.png")
            title = (
                f"ViT Rollout #{i} [{case['regime']}] | test idx={idx} | "
                f"true={case['true_class']}, pred={case['pred_class']} (conf={case['confidence']:.3f})"
            )
            save_triple_figure(test_x[idx], res["rollout_28x28"], out_file, title, "ViT Attention Rollout")
            case["figure"] = os.path.basename(out_file)
            case["spatial_entropy"] = res["spatial_entropy"]
            case["center_mass_ratio"] = round(float(res["rollout_28x28"][4:24, 4:24].mean() / max(res["rollout_28x28"].mean(), 1e-8)), 4)

        # 3. Direct 7x7 cell-by-cell comparison on shared test images (mel, bcc, nv + 1 error)
        shared_indices = []
        for cls_id in (4, 1, 5):  # mel, bcc, nv
            matches = np.where(test_y == cls_id)[0]
            if len(matches) > 0:
                shared_indices.append(int(matches[0]))
        if cnn_cases[-1]["index"] not in shared_indices:
            shared_indices.append(cnn_cases[-1]["index"])

        fig, axes = plt.subplots(len(shared_indices), 5, figsize=(11.5, 2.5 * len(shared_indices)), dpi=180)
        shared_corrs = []
        for row, idx in enumerate(shared_indices):
            x_cnn = normalize_image_tensor(test_x[idx], tuple(cnn_meta["mean"]), tuple(cnn_meta["std"])).to(device)
            x_vit = normalize_image_tensor(test_x[idx], tuple(vit_meta["mean"]), tuple(vit_meta["std"])).to(device)
            c_res = gcam.compute(x_cnn)
            v_res = compute_attention_rollout(vit_model, x_vit)

            c7 = c_res["cam_7x7_norm"].ravel()
            v7 = v_res["rollout_7x7_norm"].ravel()
            corr = float(np.corrcoef(c7, v7)[0, 1]) if (np.std(c7) > 1e-8 and np.std(v7) > 1e-8) else 0.0
            shared_corrs.append({"index": idx, "true_class": CLASSES[int(test_y[idx])], "pearson_7x7": round(corr, 4)})

            axes[row, 0].imshow(test_x[idx], interpolation="nearest")
            axes[row, 0].set_ylabel(f"idx={idx}\ntrue={CLASSES[int(test_y[idx])]}\nr={corr:.2f}", fontsize=8.5, fontweight="bold")

            axes[row, 1].imshow(test_x[idx], interpolation="nearest")
            axes[row, 1].imshow(c_res["cam_28x28"], cmap="jet", vmin=0, vmax=1, alpha=0.4)

            axes[row, 2].imshow(c_res["cam_7x7_norm"], cmap="jet", vmin=0, vmax=1, interpolation="nearest")

            axes[row, 3].imshow(test_x[idx], interpolation="nearest")
            axes[row, 3].imshow(v_res["rollout_28x28"], cmap="jet", vmin=0, vmax=1, alpha=0.4)

            im_last = axes[row, 4].imshow(v_res["rollout_7x7_norm"], cmap="jet", vmin=0, vmax=1, interpolation="nearest")

            for col in range(5):
                axes[row, col].set_xticks([])
                axes[row, col].set_yticks([])

        col_titles = ["Input 28x28", "CNN Grad-CAM\n(overlay)", "CNN Grad-CAM\n(7x7 grid)", "ViT Rollout\n(overlay)", "ViT Rollout\n(7x7 grid)"]
        for col, t in enumerate(col_titles):
            axes[0, col].set_title(t, fontsize=9.5, fontweight="bold")
        fig.suptitle("CNN Grad-CAM vs. ViT Attention Rollout (Per-Image Min-Max [0, 1])", fontsize=11.5, fontweight="bold", y=0.995)
        fig.tight_layout(rect=[0, 0, 0.94, 0.97])
        cbar_ax = fig.add_axes([0.95, 0.12, 0.015, 0.76])
        fig.colorbar(im_last, cax=cbar_ax, label="Normalized Attribution [0, 1]")
        fig.savefig(os.path.join(fig_dir, "explain_cnn_vs_vit_grid.png"), bbox_inches="tight")
        plt.close(fig)
    finally:
        gcam.remove()

    summary = {
        "normalization": "per-image min-max to [0, 1]",
        "gradcam_self_checks": self_checks,
        "cnn_cases": cnn_cases,
        "vit_cases": vit_cases,
        "shared_7x7_correlations": shared_corrs,
    }
    if summary_out is None:
        summary_out = os.path.join(fig_dir, "explain_summary.json")
    with open(summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[explain] Generated 12 triple figures + CNN-vs-ViT grid in {fig_dir}", flush=True)
    return summary


def parse_args():
    ap = argparse.ArgumentParser(description="Part E: Grad-CAM & Attention Rollout attribution")
    ap.add_argument("--cnn-ckpt", default="runs/cnn_s0/best.pt")
    ap.add_argument("--vit-ckpt", default="runs/vit_s0/best.pt")
    ap.add_argument("--data", default="../assignment5-data/dermamnist_28.npz")
    ap.add_argument("--fig-dir", default="figures")
    ap.add_argument("--summary-out", default=None)
    return ap.parse_args()


def main():
    args = parse_args()
    run_explain(args.cnn_ckpt, args.vit_ckpt, args.data, args.fig_dir, args.summary_out)


if __name__ == "__main__":
    main()
