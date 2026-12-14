"""
IS-RNA-Scout v5.1 论文级 300 DPI PNG + PDF 图表生成脚本（scripts/plot_v5_figures.py）：
1) fig1_v5_esm2_and_cnn2d_gradcam.{png,pdf} : ESM-2 val_30 混淆矩阵 + 温度校准 ECE 改善 + 2D BPPM CNN 真实 IS110/IS1111 Grad-CAM 热力图；
2) fig2_v5_training_dynamics.{png,pdf}      : SFT + GRPO Dry-Run (±1 SD) + DPO/On-Policy RLVR 动态曲线 + PPO 精修增益；
3) fig3_v5_benchmark_layer3_and_3b.{png,pdf}: Layer 3 (50) 与 Layer 3b (30 前瞻盲测) 6 组系统对比（含 95% Bootstrap CI）+ symlog 边界误差分布（无图例遮挡）；
4) fig4_v5_ablations_tpn_dualbrain.{png,pdf}: No-LLM vs Local 7B vs Dual-Brain 拆解 + API 调用率/成本收益 + TPN 编辑潜力分级统计。
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "figure.dpi": 300,
})

FIG_DIR = Path("figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def save_fig(fig: plt.Figure, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] Saved {FIG_DIR / stem}.png & .pdf")


def load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def plot_fig1_esm2_and_gradcam():
    rep = json.loads(Path("logs/esm2_val_report.json").read_text(encoding="utf-8"))
    ts = json.loads(Path("models/esm2_temp_scaler.json").read_text(encoding="utf-8"))
    cm = np.array(rep["confusion_matrix"], dtype=float)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    labels = ["OTHER_OR_NEG", "IS110", "IS1111"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), gridspec_kw={"width_ratios": [1.15, 1.0, 1.0]})

    # (a) ESM-2 val_30 混淆矩阵 + 温度校准信息
    im0 = axes[0].imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            color = "white" if cm_norm[i, j] > 0.55 else "#1a1a1a"
            axes[0].text(j, i, f"{int(cm[i,j])}\n({cm_norm[i,j]*100:.1f}%)", ha="center", va="center", color=color, fontsize=9)
    axes[0].set_xticks(range(3)); axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_yticks(range(3)); axes[0].set_yticklabels(labels, fontsize=8.5, rotation=90, va="center")
    axes[0].set_xlabel("Predicted Class"); axes[0].set_ylabel("True Class")
    axes[0].set_title(f"(a) ESM-2 val_30 (Macro-F1={ts['val_30_macro_f1']:.4f})\nTemp T*={ts['temperature']:.2f}, ECE {ts['ece_before']:.4f}->{ts['ece_after']:.4f}")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    # (b) & (c) 2D BPPM CNN Grad-CAM 热力图（真实 IS110 Bridge RNA & IS1111 seekRNA）
    for ax, fname, title in [
        (axes[1], "data/v5_train/gradcam_example_is110_fold.npz", "(b) 2D BPPM CNN Grad-CAM: IS110 Bridge RNA"),
        (axes[2], "data/v5_train/gradcam_example_is1111_fold.npz", "(c) 2D BPPM CNN Grad-CAM: IS1111 seekRNA"),
    ]:
        p = Path(fname)
        if p.exists():
            d = np.load(p)
            bppm, cam = d["bppm"], d["cam"]
            ax.imshow(bppm, cmap="Greys", vmin=0, vmax=max(0.3, float(bppm.max())), origin="lower")
            im = ax.imshow(cam, cmap="inferno", alpha=0.58, vmin=0, vmax=1, origin="lower")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Grad-CAM Attention")
        else:
            ax.text(0.5, 0.5, "Grad-CAM N/A", ha="center", va="center")
        ax.set_title(title, fontsize=10.2)
        ax.set_xlabel("Normalized nt position (0-128)")
        ax.set_ylabel("Normalized nt position (0-128)")

    fig.tight_layout()
    save_fig(fig, "fig1_v5_esm2_and_cnn2d_gradcam")


def plot_fig2_training_dynamics():
    sft = [r for r in load_jsonl(Path("logs/sft_metrics.jsonl")) if "loss" in r and "step" in r]
    grpo = [r for r in load_jsonl(Path("logs/grpo_dryrun_metrics.jsonl")) if "reward" in r and "step" in r]
    dpo_2 = [r for r in load_jsonl(Path("logs/dpo_metrics.jsonl")) if "logps/chosen" in r and "step" in r]
    dpo_1 = [r for r in load_jsonl(Path("logs/dpo_e1_metrics.jsonl")) if "logps/chosen" in r and "step" in r]
    v5_dpo = [r for r in load_jsonl(Path("logs/v5_onpolicy_dpo_metrics.jsonl")) if "logps/chosen" in r and "step" in r]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))

    # (a) Stage 3a SFT
    ax1 = axes[0]
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    l1 = ax1.plot([r["step"] for r in sft], [r["loss"] for r in sft], "o-", color="#4C78A8", lw=2.0, label="SFT Loss")
    l2 = ax1_r.plot([r["step"] for r in sft], [r.get("mean_token_accuracy", 0) * 100 for r in sft], "s--", color="#F58518", lw=2.0, label="Token Acc (%)")
    ax1.set_title("(a) Aligned 1-Epoch SFT")
    ax1.set_xlabel("Step"); ax1.set_ylabel("Loss", color="#4C78A8"); ax1_r.set_ylabel("Token Acc (%)", color="#F58518")
    ax1.set_ylim(0, 1.65); ax1_r.set_ylim(60, 102)
    ax1.grid(alpha=0.25)
    ax1.legend(l1 + l2, [x.get_label() for x in l1 + l2], loc="center right", fontsize=8.0)

    # (b) GRPO Dry-Run with true +/- 1 SD band (fixed from +/-0.5 SD!)
    ax2 = axes[1]
    gs = [r["step"] for r in grpo]
    gr = [r["reward"] for r in grpo]
    gstd = [r.get("reward_std", 0.0) for r in grpo]
    ax2.plot(gs, gr, "o-", color="#54A24B", lw=2.0, label="Mean Reward (len=384, G=4)")
    ax2.fill_between(gs, np.array(gr) - np.array(gstd), np.array(gr) + np.array(gstd), color="#54A24B", alpha=0.18, label="±1.0 SD")
    ax2.axvline(10.3, color="#E45756", ls="--", lw=1.6)
    ax2.annotate("15.8 GiB OOM / QLoRA stop-loss\n-> On-Policy SFT-Anchored DPO", xy=(10.3, 0.4), xytext=(3.0, 2.2),
                 arrowprops=dict(arrowstyle="->", color="#E45756", lw=1.3), fontsize=7.8, color="#B22222",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#FFF0F0", ec="#E45756", lw=0.9))
    ax2.set_title("(b) GRPO Dry-Run (±1 SD) & 16 GB Stop-Loss")
    ax2.set_xlabel("Step"); ax2.set_ylabel("Composite Verifier Reward")
    ax2.set_ylim(-5.5, 4.2)
    ax2.legend(loc="lower right", fontsize=8.0)
    ax2.grid(alpha=0.25)

    # (c) DPO & v5.1 On-Policy SFT-Anchored DPO
    ax3 = axes[2]
    ax3_r = ax3.twinx()
    ax3_r.spines["top"].set_visible(False)
    lines3 = []
    if dpo_2:
        lines3 += ax3.plot([r["step"] for r in dpo_2], [r["logps/chosen"] for r in dpo_2], "o-", color="#4C78A8", lw=1.7, label="v4 DPO 2ep logp(chosen)")
        lines3 += ax3_r.plot([r["step"] for r in dpo_2], [r["rewards/margins"] for r in dpo_2], "o--", color="#F58518", lw=1.5, label="v4 DPO 2ep margin")
    if dpo_1:
        lines3 += ax3.plot([r["step"] for r in dpo_1], [r["logps/chosen"] for r in dpo_1], "s-", color="#2CA02C", lw=1.8, label="v4 Gentle 1ep logp(chosen)")
    if v5_dpo:
        lines3 += ax3.plot([r["step"] for r in v5_dpo], [r["logps/chosen"] for r in v5_dpo], "^-", color="#9467BD", lw=2.0, label="v5.1 On-Policy DPO logp")
        lines3 += ax3_r.plot([r["step"] for r in v5_dpo], [r["rewards/margins"] for r in v5_dpo], "^--", color="#D62728", lw=1.8, label="v5.1 On-Policy margin")
    lines3.append(ax3.axhline(-117.4, color="#7F7F7F", ls=":", lw=1.2, label="Unanchored collapse (-117.4)"))
    ax3.set_title("(c) SFT-Anchored & v5.1 On-Policy DPO")
    ax3.set_xlabel("Step"); ax3.set_ylabel("logp(chosen)", color="#4C78A8"); ax3_r.set_ylabel("Reward Margin", color="#D62728")
    ax3.grid(alpha=0.25)
    ax3.legend(lines3, [x.get_label() for x in lines3], loc="lower right", fontsize=6.8, frameon=True)

    fig.tight_layout()
    save_fig(fig, "fig2_v5_training_dynamics")


def plot_fig3_benchmark(summary: dict):
    sys_order = [
        ("v4_0_baseline", "v4.0\nBaseline"),
        ("v4_5_no_llm", "v4.5\nNo-LLM"),
        ("v4_5_local_7b", "v4.5\nLocal 7B"),
        ("v4_5_dual_brain", "v4.5\nDual-Brain"),
        ("v5_1_local_7b", "v5.1\nLocal 7B"),
        ("v5_1_dual_brain", "v5.1\nDual-Brain"),
    ]
    l3 = summary["layer3_50_iterative"]
    l3b = summary["layer3b_30_prospective_blind"]

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0), gridspec_kw={"width_ratios": [1.15, 1.15, 1.0]})

    # (a) Layer 3 (50) & (b) Layer 3b (30) Macro-F1 + Mean IoU with 95% Bootstrap CI
    for ax, ds_map, title in [
        (axes[0], l3, "(a) Layer 3 (n=50, Iterative Benchmark)"),
        (axes[1], l3b, "(b) Layer 3b (n=30, Strict Prospective Blind)"),
    ]:
        x = np.arange(len(sys_order))
        w = 0.25
        f1s = [ds_map[k]["macro_f1_3class"] for k, _ in sys_order]
        f1_lo = [max(0.0, ds_map[k]["macro_f1_3class"] - ds_map[k]["macro_f1_ci95"][0]) for k, _ in sys_order]
        f1_hi = [max(0.0, ds_map[k]["macro_f1_ci95"][1] - ds_map[k]["macro_f1_3class"]) for k, _ in sys_order]
        ious = [ds_map[k]["mean_iou"] for k, _ in sys_order]
        iou_lo = [max(0.0, ds_map[k]["mean_iou"] - ds_map[k]["mean_iou_ci95"][0]) for k, _ in sys_order]
        iou_hi = [max(0.0, ds_map[k]["mean_iou_ci95"][1] - ds_map[k]["mean_iou"]) for k, _ in sys_order]
        pols = [ds_map[k]["polarity_accuracy_30pos"] for k, _ in sys_order]

        b1 = ax.bar(x - w, f1s, width=w, yerr=[f1_lo, f1_hi], capsize=2.5, color="#4C78A8", label="Macro-F1 (95% CI)")
        b2 = ax.bar(x, pols, width=w, color="#72B7B2", label="LE/RE Polarity Acc")
        b3 = ax.bar(x + w, ious, width=w, yerr=[iou_lo, iou_hi], capsize=2.5, color="#F58518", label="Mean IoU (95% CI)")
        for bars, err_top in [(b1, f1_hi), (b2, [0.0] * len(pols)), (b3, iou_hi)]:
            for idx_b, bar in enumerate(bars):
                h = bar.get_height()
                y_txt = h + err_top[idx_b] + 0.02
                ax.text(bar.get_x() + bar.get_width() / 2, y_txt, f"{h:.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
        ax.set_xticks(x); ax.set_xticklabels([lbl for _, lbl in sys_order], fontsize=7.8)
        ax.set_ylim(0, 1.38); ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_ylabel("Score")
        ax.set_title(title)
        ax.legend(loc="upper center", ncol=3, fontsize=7.0, frameon=True)
        ax.grid(axis="y", alpha=0.25)

    # (c) Symlog 5' & 3' boundary error distribution on Layer 3 (50) — cleanly separates 0-100 bp from 1000+ bp outliers!
    ax3 = axes[2]
    e5_all, e3_all = [], []
    for k, _ in sys_order:
        rows = l3[k]["per_locus_positive_boundary"]
        e5_all.append([r["err_5p_bp"] for r in rows if r["err_5p_bp"] is not None] or [0])
        e3_all.append([r["err_3p_bp"] for r in rows if r["err_3p_bp"] is not None] or [0])
    pos5 = np.arange(len(sys_order)) * 2.2 - 0.35
    pos3 = np.arange(len(sys_order)) * 2.2 + 0.35
    bp5 = ax3.boxplot(e5_all, positions=pos5, widths=0.55, patch_artist=True, showfliers=False)
    bp3 = ax3.boxplot(e3_all, positions=pos3, widths=0.55, patch_artist=True, showfliers=False)
    for b in bp5["boxes"]: b.set_facecolor("#4C78A8"); b.set_alpha(0.65)
    for b in bp3["boxes"]: b.set_facecolor("#F58518"); b.set_alpha(0.65)
    rng = np.random.default_rng(42)
    for i in range(len(sys_order)):
        ax3.scatter(pos5[i] + rng.uniform(-0.14, 0.14, len(e5_all[i])), e5_all[i], color="#1f4e79", s=11, alpha=0.7, zorder=3)
        ax3.scatter(pos3[i] + rng.uniform(-0.14, 0.14, len(e3_all[i])), e3_all[i], color="#b35900", s=11, alpha=0.7, zorder=3)
    ax3.plot([], [], color="#4C78A8", lw=5, alpha=0.65, label="5' |Error| (bp)")
    ax3.plot([], [], color="#F58518", lw=5, alpha=0.65, label="3' |Error| (bp)")
    ax3.set_yscale("symlog", linthresh=50)
    ax3.set_ylim(-5, 6500)
    ax3.set_xticks(np.arange(len(sys_order)) * 2.2)
    ax3.set_xticklabels([lbl for _, lbl in sys_order], fontsize=7.4)
    ax3.set_ylabel("Absolute Boundary Error (bp, symlog)")
    ax3.set_title("(c) 5' & 3' Boundary Error (symlog, L3 n=30)")
    ax3.legend(loc="upper right", fontsize=7.5, frameon=True)
    ax3.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    save_fig(fig, "fig3_v5_benchmark_layer3_and_3b")


def plot_fig4_ablations_tpn_dualbrain(summary: dict):
    l3 = summary["layer3_50_iterative"]
    l3b = summary["layer3b_30_prospective_blind"]
    p1 = json.loads(Path("logs/v5_phase1_training_report.json").read_text(encoding="utf-8"))
    ppo_rep = json.loads(Path("logs/v5_ppo_train_report.json").read_text(encoding="utf-8")) if Path("logs/v5_ppo_train_report.json").exists() else {}

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # (a) DeepSeek Core Value: No-LLM vs Local 7B vs Dual-Brain (Layer 3 & Layer 3b)
    ax1 = axes[0]
    cats = ["v4.5 No-LLM", "v4.5 Local 7B", "v5.1 Local 7B", "v5.1 Dual-Brain"]
    keys = ["v4_5_no_llm", "v4_5_local_7b", "v5_1_local_7b", "v5_1_dual_brain"]
    x = np.arange(len(cats))
    v_l3 = [l3[k]["macro_f1_3class"] for k in keys]
    v_l3b = [l3b[k]["macro_f1_3class"] for k in keys]
    ax1.bar(x - 0.18, v_l3, width=0.35, color="#2171B5", label="Layer 3 (n=50)")
    ax1.bar(x + 0.18, v_l3b, width=0.35, color="#6BAED6", label="Layer 3b Blind (n=30)")
    for i in range(len(cats)):
        ax1.text(x[i] - 0.18, v_l3[i] + 0.015, f"{v_l3[i]:.2f}", ha="center", fontsize=7.6)
        ax1.text(x[i] + 0.18, v_l3b[i] + 0.015, f"{v_l3b[i]:.2f}", ha="center", fontsize=7.6)
    ax1.set_xticks(x); ax1.set_xticklabels(cats, fontsize=8.0, rotation=12)
    ax1.set_ylim(0, 1.18)
    ax1.set_ylabel("3-Class Macro-F1")
    ax1.set_title("(a) DeepSeek Value & Dual-Brain Gain")
    ax1.legend(loc="lower right", fontsize=7.6)
    ax1.grid(axis="y", alpha=0.25)

    # (b) Dual-Brain Cloud API Call Ratio vs Macro-F1 / Valid JSON
    ax2 = axes[1]
    db_names = ["v4.5\nDual-Brain\n(L3)", "v5.1\nDual-Brain\n(L3)", "v4.5\nDual-Brain\n(L3b)", "v5.1\nDual-Brain\n(L3b)"]
    api_ratios = [
        l3["v4_5_dual_brain"]["cloud_api_call_ratio"] * 100,
        l3["v5_1_dual_brain"]["cloud_api_call_ratio"] * 100,
        l3b["v4_5_dual_brain"]["cloud_api_call_ratio"] * 100,
        l3b["v5_1_dual_brain"]["cloud_api_call_ratio"] * 100,
    ]
    local_ratios = [100.0 - r for r in api_ratios]
    xb = np.arange(len(db_names))
    ax2.bar(xb, local_ratios, width=0.52, color="#74C476", label="Local 7B Only (%)")
    ax2.bar(xb, api_ratios, bottom=local_ratios, width=0.52, color="#E6550D", label="Cloud deepseek-pro Escalated (%)")
    for i in range(len(db_names)):
        ax2.text(xb[i], local_ratios[i] / 2, f"{local_ratios[i]:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        if api_ratios[i] >= 5:
            ax2.text(xb[i], local_ratios[i] + api_ratios[i] / 2, f"{api_ratios[i]:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.2)
    ax2.set_xticks(xb); ax2.set_xticklabels(db_names, fontsize=8.0)
    ax2.set_ylim(0, 118); ax2.set_ylabel("Routing Share (%)")
    ax2.set_title("(b) Dual-Brain Cost-Efficiency Routing")
    ax2.legend(loc="upper center", ncol=2, fontsize=7.2)
    ax2.grid(axis="y", alpha=0.25)

    # (c) TPN Edit Potential Tier Distribution (Combined L3 + L3b Positives, n=50)
    ax3 = axes[2]
    tiers_l3 = l3["v5_1_dual_brain"].get("tpn_tier_counts") or {}
    tiers_l3b = l3b["v5_1_dual_brain"].get("tpn_tier_counts") or {}
    tier_order = ["HIGH_TPN_EDITING_CANDIDATE", "HIGH_DONOR_MATCH_NO_EMPTY_SITE", "STANDARD_BRIDGE_MATCH", "STANDARD_DONOR_MATCH_NO_EMPTY_SITE", "HALF_MATCH_EXPANDED_CANDIDATE", "WEAK", "UNKNOWN"]
    present = set(tiers_l3.keys()) | set(tiers_l3b.keys())
    all_keys = [k for k in tier_order if k in present] + sorted(present - set(tier_order))
    short_map = {
        "HIGH_TPN_EDITING_CANDIDATE": "High TPN\n(>=28)",
        "HIGH_DONOR_MATCH_NO_EMPTY_SITE": "High Donor\n(>=11 bp)",
        "STANDARD_BRIDGE_MATCH": "Std Match",
        "STANDARD_DONOR_MATCH_NO_EMPTY_SITE": "Std Donor\n(9-10 bp)",
        "HALF_MATCH_EXPANDED_CANDIDATE": "Half-Match\n(7-8 bp)",
        "WEAK": "Weak\n(<7 bp)",
        "UNKNOWN": "Unknown",
    }
    xc = np.arange(len(all_keys))
    c_l3 = [tiers_l3.get(k, 0) for k in all_keys]
    c_l3b = [tiers_l3b.get(k, 0) for k in all_keys]
    ax3.bar(xc - 0.18, c_l3, width=0.35, color="#54A24B", label="Layer 3 Pos (n=30)")
    ax3.bar(xc + 0.18, c_l3b, width=0.35, color="#9EDAE5", label="Layer 3b Pos (n=20)")
    for i in range(len(all_keys)):
        ax3.text(xc[i] - 0.18, c_l3[i] + 0.3, str(c_l3[i]), ha="center", fontsize=7.8)
        ax3.text(xc[i] + 0.18, c_l3b[i] + 0.3, str(c_l3b[i]), ha="center", fontsize=7.8)
    ax3.set_xticks(xc); ax3.set_xticklabels([short_map.get(k, k) for k in all_keys], fontsize=7.6)
    ax3.set_ylabel("Positive Locus Count")
    ax3.set_title("(c) TPN Mechanistic Tier Distribution")
    ax3.legend(loc="upper right", fontsize=7.5)
    ax3.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    save_fig(fig, "fig4_v5_ablations_tpn_dualbrain")


def main():
    summary = json.loads(Path("results/v5_benchmark_summary.json").read_text(encoding="utf-8"))
    plot_fig1_esm2_and_gradcam()
    plot_fig2_training_dynamics()
    plot_fig3_benchmark(summary)
    plot_fig4_ablations_tpn_dualbrain(summary)
    print("[DONE] All 4 v5.1 300 DPI PNG + PDF figures generated.")


if __name__ == "__main__":
    main()
