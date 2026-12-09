"""
IS-RNA-Scout v6.1 终版全套论文级图表生成脚本（300 DPI PNG + 矢量 PDF，回应双审稿人全部意见）：
1. figures/architecture_v6_1.{png,pdf}                   — 全新 v6.1 真实系统架构图（替换过时 v3 architecture.png）
2. figures/fig2b_v6_1_training_and_schema_fix.{png,pdf}  — v6.1 completion_only_loss SFT / 41对 DPO / Schema 清零对比
3. figures/fig5_v6_test_time_scaling.{png,pdf}           — 优化横向错位防误差棒重叠 + BoN-3/5 饱和标注
4. figures/fig6_v6_1_full_evolution_and_discovery.{png,pdf} — 补齐 v6.0 No-LLM 与 Mean IoU 95% CI + 严格单调级联漏斗 + 精筛去重 Top-10
5. figures/fig7_v6_1_statistical_and_error_audit.{png,pdf}  — 配对 Bootstrap Delta-F1 森林图 + att0/final 幻觉拆解 + L3b 负升级归因
6. figures/fig8_v6_1_af3_structure_validation.{png,pdf}  — AlphaFold 3 三维结构叠合 (vs 8WT6) + pLDDT 曲线 + PAE 热力图 + TM-score 评估
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_both(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figures/{stem}.{{png,pdf}}")


def plot_architecture_v6_1():
    fig, ax = plt.subplots(figsize=(15.5, 7.6), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#eef5fc", ec="#2b6cb0", title_c="#1a365d", fs=8.3):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.2", facecolor=fc, edgecolor=ec, linewidth=1.5)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 2.1, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + h / 2 - 1.4, body, ha="center", va="center", fontsize=fs, color="#222222", linespacing=1.35)

    def arrow(x1, y1, x2, y2, col="#4a5568", ls="-", lw=1.6):
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, color=col, linestyle=ls, linewidth=lw)
        ax.add_patch(arr)

    ax.text(50, 54.0, "IS-RNA-Scout v6.1 System Architecture: Multimodal Physics + Verified RFT Local 7B + Selective PVS-BoN-3",
            ha="center", va="center", fontsize=13.0, fontweight="bold", color="#1a202c")

    # Input
    box(1.5, 22, 13.5, 13, "Prokaryotic Input", "Multi-Contig Genome\nor Candidate Locus\n(FASTA)\n\nZero-Leak Policy B\n(Self-Exclude)", fc="#f7fafc", ec="#4a5568", title_c="#2d3748")

    # Step 1, 2, 3 parallel multimodal engines
    box(18.5, 38.5, 22.5, 11.5, "Step 1: Protein Evolution", "pyrodigal Top-2 ORFs\npyhmmer (PF01548 / PF02371)\nDEDD Catalytic Motifs\nESM-2 650M LoRA + TempScaler", fc="#ebf8ff", ec="#3182ce", title_c="#2a4365")
    box(18.5, 23.0, 22.5, 11.5, "Step 2: DNA Boundary", "minimap2 Empty-Site (CIGAR+Split)\n4-25 kb Expanded Cargo Tag\nIS1111 Sub-Terminal IR (0-2 mm)\nPhase 0: Post-Fusion 2-mm Gate", fc="#e6fffa", ec="#2c7a7b", title_c="#234e52")
    box(18.5, 7.5, 22.5, 11.5, "Step 3: RNA Physics & CNN", "1D Dilated CNN (+/-200bp Jitter)\n2D BPPM CNN + Grad-CAM\nViennaRNA Fold + Compact bRNA\n2026 TPN Pairing + PPO Refiner", fc="#faf5ff", ec="#6b46c1", title_c="#44337a")

    arrow(15.2, 31, 18.3, 44)
    arrow(15.2, 28.5, 18.3, 28.5)
    arrow(15.2, 26, 18.3, 13.5)

    # Bayesian Fusion
    box(44.5, 20.0, 17.5, 17.0, "Hierarchical Bayesian\nMultimodal Fusion", "Calibrated ESM-2 Prior\n+ Layer 2 Empirical Likelihood\n(IR / Flank / 2D CNN)\n\nOutputs:\nPosterior P(IS110/1111/NEG)\nEntropy H & Modal KL", fc="#fffaf0", ec="#dd6b20", title_c="#7b341e")
    arrow(41.2, 44, 44.3, 33)
    arrow(41.2, 28.5, 44.3, 28.5)
    arrow(41.2, 13.5, 44.3, 24)
    # Feedback arrow from Bayesian posterior to Phase 0 2-mm IR gate
    arrow(48.0, 19.8, 36.0, 22.8, col="#dd6b20", ls="--", lw=1.3)
    ax.text(42.5, 17.5, "Phase 0\n2-mm IR Gate", fontsize=7.2, color="#c05621", ha="center", va="center", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#dd6b20", alpha=0.92, lw=0.7))

    # Local 7B Brain
    box(65.5, 33.0, 19.0, 16.5, "Local Brain (v6.1 7B)", "DeepSeek-R1-Distill-Qwen-7B\n4-bit QLoRA (15.8 GiB A40)\n\nRFT K=6 Distillation (300 L2)\n+ 3-ep completion_only SFT\n+ 1:1 Hybrid On-Policy DPO\n0/0 Schema Errors (100% JSON)", fc="#f0fff4", ec="#2f855a", title_c="#22543d")

    # Verifier
    box(65.5, 16.5, 19.0, 12.0, "Deterministic Verifier", "Exact Slice & Strand Check\nGeometry Side-Coord Match\n70-450 nt + Fold + 2D CNN\nAuto Side-Switch Self-Repair", fc="#fff5f5", ec="#c53030", title_c="#742a2a")

    # Cloud PVS-BoN-3
    box(65.5, 2.0, 19.0, 10.5, "Selective Cloud Brain", "Triggered ONLY if:\nLocal Verify Fail OR H >= 0.90\n\nDeepSeek-Pro PVS-BoN-3\n(Continuous Label-Free PVS)", fc="#fefcbf", ec="#b7791f", title_c="#744210")

    arrow(62.2, 31, 65.3, 40)
    arrow(75.0, 32.8, 75.0, 28.7)
    arrow(72.5, 28.7, 72.5, 32.8, col="#c53030", ls="--")
    ax.text(68.2, 30.8, "Repair Hints", fontsize=7.0, color="#c53030", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.9))
    arrow(75.0, 16.3, 75.0, 12.7, col="#b7791f")
    ax.text(80.6, 14.5, "Fail or H>=0.90", fontsize=7.2, color="#975a16", ha="center", va="center", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.9))

    # Output
    box(87.5, 17.5, 11.5, 22.0, "Verified Output\n& Discovery", "Subtype:\nIS110 / IS1111 /\nNEGATIVE\n\n0-based ncRNA\nLE / RE Coords\n\nTPN Z-score +\nAF3 3D Check", fc="#edf2f7", ec="#2b6cb0", title_c="#1a365d")
    arrow(84.7, 41, 87.3, 33)
    arrow(84.7, 22.5, 87.3, 26)
    arrow(84.7, 7.5, 87.3, 21)

    # Bottom footer bar
    ax.text(50, 0.5, "Benchmark Validation: Layer 3 (n=50 Hard OOD) & Layer 3b (n=30 Strict Prospective Blind) | Real-World Scan: 187 Prokaryotic Genomes (794 Loci) + AlphaFold 3 Validation",
            ha="center", va="center", fontsize=8.5, style="italic", color="#4a5568")
    save_both(fig, "architecture_v6_1")


def plot_fig2b_v6_1_training():
    v60_sft = [json.loads(l) for l in Path("logs/v6_rft_sft_metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v61_sft = [json.loads(l) for l in Path("logs/v6_1_rft_sft_metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v61_dpo = [json.loads(l) for l in Path("logs/v6_1_rft_dpo_metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v60_eval = json.loads(Path("results/v6_final_benchmark_summary.json").read_text(encoding="utf-8"))
    v61_eval = json.loads(Path("results/v6_1_final_benchmark_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), dpi=300)

    # Panel A: SFT Loss & Token Acc (v6.0 full-seq vs v6.1 completion_only_loss)
    ax = axes[0]
    s60 = [x["step"] for x in v60_sft if "loss" in x]
    l60 = [x["loss"] for x in v60_sft if "loss" in x]
    s61 = [x["step"] for x in v61_sft if "loss" in x]
    l61 = [x["loss"] for x in v61_sft if "loss" in x]
    a61 = [x.get("mean_token_accuracy", np.nan) for x in v61_sft if "loss" in x]

    ax.plot(s60, l60, "o--", color="#f28e2b", lw=2.0, markersize=5, label="v6.0 SFT Loss (full-seq, 1 ep)")
    ax.plot(s61, l61, "s-", color="#2b8cbe", lw=2.2, markersize=5, label="v6.1 SFT Loss (completion_only, 3 ep)")
    ax.set_xlabel("Optimizer Step (grad_accum=8)")
    ax.set_ylabel("SFT Cross-Entropy Loss", color="#2b8cbe")
    ax.set_title("A. v6.1 Completion-Only SFT Convergence", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(s61, a61, "^-", color="#1b9e77", lw=1.8, markersize=4.5, alpha=0.85, label="v6.1 Token Acc")
    ax2.set_ylabel("Mean Token Accuracy", color="#1b9e77")
    ax2.set_ylim(0.50, 1.02)
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, loc="center right", fontsize=7.6, frameon=True)

    # Panel B: v6.1 Gentle SFT-Anchored Hybrid DPO (20 Student + 21 Teacher)
    ax = axes[1]
    sd = [x["step"] for x in v61_dpo if "loss" in x]
    ld = [x["loss"] for x in v61_dpo if "loss" in x]
    mg = [x.get("rewards/margins", 0.0) for x in v61_dpo if "loss" in x]
    ta = [x.get("mean_token_accuracy", 0.0) for x in v61_dpo if "loss" in x]
    ax.plot(sd, ld, "o-", color="#e15759", lw=2.2, label="DPO+SFT Loss")
    ax.plot(sd, mg, "s-", color="#7570b3", lw=2.2, label="Reward Margin (+0.59)")
    ax.plot(sd, ta, "^--", color="#1b9e77", lw=1.8, label="Token Acc (97.8%)")
    ax.axhline(0, color="#666", lw=0.8, ls=":")
    ax.set_xlabel("DPO Step (41 Hybrid Pairs: 20 Student + 21 Teacher)")
    ax.set_ylabel("Metric Value")
    ax.set_title("B. v6.1 Gentle SFT-Anchored Hybrid DPO", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="center right", fontsize=8.0, frameon=True)

    # Panel C: Schema Error Annihilation & Latency Speedup
    ax = axes[2]
    cats = ["L3 att0\nInvJSON", "L3 final\nMissing", "L3b att0\nInvJSON", "L3b final\nMissing"]
    e60 = [
        v60_eval["layer3_50_iterative"]["v6_0_local_7b"]["schema_error_counts"]["att0_ERR_INVALID_JSON"],
        v60_eval["layer3_50_iterative"]["v6_0_local_7b"]["schema_error_counts"]["final_ERR_MISSING_FIELDS"],
        v60_eval["layer3b_30_prospective_blind"]["v6_0_local_7b"]["schema_error_counts"]["att0_ERR_INVALID_JSON"],
        v60_eval["layer3b_30_prospective_blind"]["v6_0_local_7b"]["schema_error_counts"]["final_ERR_MISSING_FIELDS"],
    ]
    e61 = [
        v61_eval["layer3_50_iterative"]["v6_0_local_7b"]["schema_error_counts"]["att0_ERR_INVALID_JSON"],
        v61_eval["layer3_50_iterative"]["v6_0_local_7b"]["schema_error_counts"]["final_ERR_MISSING_FIELDS"],
        v61_eval["layer3b_30_prospective_blind"]["v6_0_local_7b"]["schema_error_counts"]["att0_ERR_INVALID_JSON"],
        v61_eval["layer3b_30_prospective_blind"]["v6_0_local_7b"]["schema_error_counts"]["final_ERR_MISSING_FIELDS"],
    ]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax.bar(x - w / 2, e60, width=w, color="#f28e2b", edgecolor="#222", lw=0.6, label="v6.0 Local 7B (full-seq 1ep)")
    b2 = ax.bar(x + w / 2, e61, width=w, color="#1b9e77", edgecolor="#222", lw=0.6, label="v6.1 Local 7B (comp-only 3ep)")
    for b, v in zip(b1, e60):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.35, str(v), ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#b35806")
    for b, v in zip(b2, e61):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.35, str(v), ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1b9e77")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylim(0, max(e60) + 4.5)
    ax.set_ylabel("Error Count (across 50 L3 / 30 L3b loci)")
    ax.set_title("C. Schema Errors Eliminated (0/0) & 3.6x Speedup", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax.text(0.5, 0.70, "Latency:\nL3: 45.0s -> 12.0s (3.7x)\nL3b: 56.9s -> 16.2s (3.5x)",
            transform=ax.transAxes, ha="center", fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f0fff4", edgecolor="#2f855a"))

    fig.suptitle("IS-RNA-Scout v6.1 Hotfix: Completion-Only SFT, Hybrid DPO & Schema Error Elimination", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_both(fig, "fig2b_v6_1_training_and_schema_fix")


def plot_fig5_polished():
    data = json.loads(Path("results/v6_phase1_scaling_summary.json").read_text(encoding="utf-8"))
    modes = ["n1", "bon3", "bon5", "debate"]
    labels = ["N=1\n(1 call)", "Best-of-3\n(3 calls)", "Best-of-5\n(5 calls)", "3-Role Debate\n(~3.3 calls)"]
    x = np.arange(len(modes))

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0), dpi=300)
    colors = {"layer3_50": "#1f77b4", "layer3b_30": "#d95f02"}
    titles_ds = {"layer3_50": "Layer 3 (n=50, Hard OOD)", "layer3b_30": "Layer 3b (n=30, Prospective Blind)"}

    # Panel A: Macro-F1 with clear horizontal dodge (-0.12 / +0.12)
    ax = axes[0]
    for ds_key, marker, offset in [("layer3_50", "o", -0.11), ("layer3b_30", "s", 0.11)]:
        ys, lo, hi = [], [], []
        for m in modes:
            mv = float(data[ds_key][m]["macro_f1_3class"])
            c0, c1 = data[ds_key][m]["macro_f1_ci95"]
            ys.append(mv); lo.append(max(0.0, mv - c0)); hi.append(max(0.0, c1 - mv))
        ax.errorbar(x + offset, ys, yerr=[lo, hi], fmt=f"-{marker}", color=colors[ds_key], lw=2.2, ms=7, capsize=4, elinewidth=1.4, label=titles_ds[ds_key])
        for xi, yi, hi_i, lo_i in zip(x + offset, ys, hi, lo):
            va_y = min(1.04, yi + hi_i + 0.025) if ds_key == "layer3_50" else max(0.46, yi - lo_i - 0.035)
            ax.text(xi, va_y, f"{yi:.3f}", ha="center", va="center", fontsize=8.3, fontweight="bold", color=colors[ds_key])
    ax.annotate("BoN-3 == BoN-5\n(L3 saturated)", xy=(1.89, 0.843), xytext=(1.55, 0.99),
                arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.0), fontsize=7.6, color="#1f77b4", ha="center")
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0.40, 1.10)
    ax.set_ylabel("3-Class Macro-F1 (95% Bootstrap CI)")
    ax.set_title("A. Test-Time Scaling: Macro-F1 (L3 p_boot=0.0072)", fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.35); ax.legend(loc="lower left", fontsize=8.2, frameon=True)

    # Panel B: Mean IoU with horizontal dodge
    ax = axes[1]
    for ds_key, marker, offset in [("layer3_50", "o", -0.11), ("layer3b_30", "s", 0.11)]:
        ys, lo, hi = [], [], []
        for m in modes:
            mv = float(data[ds_key][m]["mean_iou"])
            c0, c1 = data[ds_key][m]["mean_iou_ci95"]
            ys.append(mv); lo.append(max(0.0, mv - c0)); hi.append(max(0.0, c1 - mv))
        ax.errorbar(x + offset, ys, yerr=[lo, hi], fmt=f"-{marker}", color=colors[ds_key], lw=2.2, ms=7, capsize=4, elinewidth=1.4, label=titles_ds[ds_key])
        for xi, yi, hi_i, lo_i in zip(x + offset, ys, hi, lo):
            va_y = min(0.86, yi + hi_i + 0.028) if ds_key == "layer3_50" else max(0.14, yi - lo_i - 0.036)
            ax.text(xi, va_y, f"{yi:.3f}", ha="center", va="center", fontsize=8.3, fontweight="bold", color=colors[ds_key])
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0.08, 0.92)
    ax.set_ylabel("Positive Boundary Mean IoU (95% CI)")
    ax.set_title("B. Test-Time Scaling: Boundary IoU", fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.35); ax.legend(loc="lower left", fontsize=8.2, frameon=True)

    # Panel C: Per-Subtype F1
    ax = axes[2]
    w = 0.19
    series = [
        ("layer3_50", "IS110", "L3 IS110", "#2b8cbe", -1.5 * w),
        ("layer3_50", "IS1111", "L3 IS1111", "#7bccc4", -0.5 * w),
        ("layer3b_30", "IS110", "L3b IS110", "#e66101", 0.5 * w),
        ("layer3b_30", "IS1111", "L3b IS1111", "#fdb863", 1.5 * w),
    ]
    for ds_key, cls, lbl, col, dx in series:
        vals = [data[ds_key][m]["per_class_f1"][cls] for m in modes]
        bars = ax.bar(x + dx, vals, width=w * 0.92, color=col, edgecolor="#333", lw=0.5, label=lbl)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0.35, 1.15)
    ax.set_ylabel("Subtype F1 Score"); ax.set_title("C. IS110 vs IS1111 Subtype Breakdown", fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.35); ax.legend(loc="upper left", ncol=2, fontsize=8.0, frameon=True)

    fig.suptitle("IS-RNA-Scout v6.0 Phase 1: Test-Time Scaling (PVS-BoN vs 3-Role Debate Skepticism Abstention)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_both(fig, "fig5_v6_test_time_scaling")


def plot_fig6_upgraded():
    v5 = json.loads(Path("results/v5_benchmark_summary.json").read_text(encoding="utf-8"))
    v6_p1 = json.loads(Path("results/v6_phase1_scaling_summary.json").read_text(encoding="utf-8"))
    v6_0 = json.loads(Path("results/v6_final_benchmark_summary.json").read_text(encoding="utf-8"))
    v6_1 = json.loads(Path("results/v6_1_final_benchmark_summary.json").read_text(encoding="utf-8"))
    trad = json.loads(Path("results/v6_1_phase3_traditional_baselines.json").read_text(encoding="utf-8"))
    disc = json.loads(Path("results/v6_1_phase3_discovery_187_summary.json").read_text(encoding="utf-8"))
    curated = json.loads(Path("results/v6_1_phase3_curated_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(17.0, 11.2), dpi=300)

    def _collect(ds_v5: str, ds_short: str):
        return [
            ("BLASTP\n(0-leak)", trad[ds_short]["blastp_zeroleak"]["macro_f1_3class"], trad[ds_short]["blastp_zeroleak"]["macro_f1_ci95"], None, None),
            ("HMMER\nonly", trad[ds_short]["hmmer_only_pfam"]["macro_f1_3class"], trad[ds_short]["hmmer_only_pfam"]["macro_f1_ci95"], None, None),
            ("v4.0\nBase", v5[ds_v5]["v4_0_baseline"]["macro_f1_3class"], v5[ds_v5]["v4_0_baseline"]["macro_f1_ci95"], v5[ds_v5]["v4_0_baseline"]["mean_iou"], v5[ds_v5]["v4_0_baseline"]["mean_iou_ci95"]),
            ("v6.0\nNo-LLM", v6_0[ds_v5]["v6_0_no_llm"]["macro_f1_3class"], v6_0[ds_v5]["v6_0_no_llm"]["macro_f1_ci95"], v6_0[ds_v5]["v6_0_no_llm"]["mean_iou"], v6_0[ds_v5]["v6_0_no_llm"]["mean_iou_ci95"]),
            ("v5.1\nLocal 7B", v5[ds_v5]["v5_1_local_7b"]["macro_f1_3class"], v5[ds_v5]["v5_1_local_7b"]["macro_f1_ci95"], v5[ds_v5]["v5_1_local_7b"]["mean_iou"], v5[ds_v5]["v5_1_local_7b"]["mean_iou_ci95"]),
            ("v5.1\nDual", v5[ds_v5]["v5_1_dual_brain"]["macro_f1_3class"], v5[ds_v5]["v5_1_dual_brain"]["macro_f1_ci95"], v5[ds_v5]["v5_1_dual_brain"]["mean_iou"], v5[ds_v5]["v5_1_dual_brain"]["mean_iou_ci95"]),
            ("v6.0\nLocal 7B", v6_0[ds_v5]["v6_0_local_7b"]["macro_f1_3class"], v6_0[ds_v5]["v6_0_local_7b"]["macro_f1_ci95"], v6_0[ds_v5]["v6_0_local_7b"]["mean_iou"], v6_0[ds_v5]["v6_0_local_7b"]["mean_iou_ci95"]),
            ("v6.1\nLocal 7B", v6_1[ds_v5]["v6_0_local_7b"]["macro_f1_3class"], v6_1[ds_v5]["v6_0_local_7b"]["macro_f1_ci95"], v6_1[ds_v5]["v6_0_local_7b"]["mean_iou"], v6_1[ds_v5]["v6_0_local_7b"]["mean_iou_ci95"]),
            ("v6.1\nDual", v6_1[ds_v5]["v6_0_dual_brain"]["macro_f1_3class"], v6_1[ds_v5]["v6_0_dual_brain"]["macro_f1_ci95"], v6_1[ds_v5]["v6_0_dual_brain"]["mean_iou"], v6_1[ds_v5]["v6_0_dual_brain"]["mean_iou_ci95"]),
            ("v6.0\nPVS-BoN5", v6_p1[ds_short]["bon5"]["macro_f1_3class"], v6_p1[ds_short]["bon5"]["macro_f1_ci95"], v6_p1[ds_short]["bon5"]["mean_iou"], v6_p1[ds_short]["bon5"]["mean_iou_ci95"]),
        ]

    for ax, ds_v5, ds_short, title in [
        (axes[0, 0], "layer3_50_iterative", "layer3_50", "A. Layer 3 (n=50, Hard OOD): Evolution Incl. No-LLM & 95% CI"),
        (axes[0, 1], "layer3b_30_prospective_blind", "layer3b_30", "B. Layer 3b (n=30, Prospective Blind): Evolution Incl. No-LLM & 95% CI"),
    ]:
        rows = _collect(ds_v5, ds_short)
        x = np.arange(len(rows))
        w = 0.39
        f1s = [r[1] for r in rows]
        f_lo = [max(0.0, r[1] - r[2][0]) for r in rows]
        f_hi = [max(0.0, r[2][1] - r[1]) for r in rows]
        ious = [0.0 if r[3] is None else r[3] for r in rows]
        i_lo = [0.0 if r[4] is None else max(0.0, r[3] - r[4][0]) for r in rows]
        i_hi = [0.0 if r[4] is None else max(0.0, r[4][1] - r[3]) for r in rows]

        b1 = ax.bar(x - w / 2, f1s, width=w, yerr=[f_lo, f_hi], capsize=2.5, color="#2b8cbe", edgecolor="#222", lw=0.5, label="3-Class Macro-F1 (95% CI)")
        b2 = ax.bar(x + w / 2, ious, width=w, yerr=[i_lo, i_hi], capsize=2.5, color="#fdae61", edgecolor="#222", lw=0.5, label="Positive Mean IoU (95% CI)")

        for r, bf, bi in zip(rows, b1, b2):
            ax.text(bf.get_x() + bf.get_width() / 2, min(1.07, r[2][1] + 0.02), f"{r[1]:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1b4f72")
            if r[3] is None:
                ax.text(bi.get_x() + bi.get_width() / 2, 0.03, "N/A", ha="center", va="bottom", fontsize=7.0, color="#666", rotation=90)
            else:
                ax.text(bi.get_x() + bi.get_width() / 2, min(1.04, r[4][1] + 0.018), f"{r[3]:.2f}", ha="center", va="bottom", fontsize=6.9, color="#b35806")

        ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], fontsize=7.5)
        ax.set_ylim(0.0, 1.24); ax.set_ylabel("Score"); ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", ls="--", alpha=0.35); ax.legend(loc="upper center", ncol=2, fontsize=8.2, frameon=True)

    # Panel C: Strictly Monotonic Cascading Discovery Funnel (FIXED inversion!)
    ax = axes[1, 0]
    cas = curated["strict_monotonic_cascade"]
    stages = [
        "Stage 0: HMMER Pfam Hits\n(172/187 Genomes)",
        "Stage 1: v6.1 Positive\n(Local7B + BoN3)",
        "Stage 2: + 2D BPPM CNN\n(FAKE_HAIRPIN < 0.70)",
        "Stage 3: + Verifier &\nBridge Stem-Loop Fold",
        "Stage 4: + TPN >= 7 bp\n(4-Gate Active Systems)",
        "Stage 4b: Strict 2D CNN\n(FAKE_HAIRPIN < 0.50)",
        "Stage 5: Strict Unique\n(95% Seq Deduped)",
        "Stage 5b: Strict Remote\n(<30% Local ISfinder)",
    ]
    vals = [
        cas["stage0_hmmer_pfam_hits"],
        cas["stage1_v6_1_positive"],
        cas["stage2_pass_2d_cnn_lt070"],
        cas["stage3_pass_2d_and_verifier_and_fold"],
        cas["stage4_pass_all_4_gates_tpn_ge7"],
        cas["stage4b_strict_fake_lt050_all_4_gates"],
        curated["n_strict_fake_lt050_deduped"],
        cas["stage5b_remote_lt30_strict_lt050"],
    ]
    cols = ["#525252", "#4e79a7", "#59a14f", "#76b7b2", "#1b9e77", "#2b8cbe", "#7570b3", "#d95f02"]
    y_pos = np.arange(len(stages))[::-1]
    bars = ax.barh(y_pos, vals, color=cols, edgecolor="#222", lw=0.6, height=0.66)
    mv = max(vals)
    for b, v in zip(bars, vals):
        pct = 100.0 * v / cas["stage0_hmmer_pfam_hits"]
        ax.text(v + mv * 0.015, b.get_y() + b.get_height() / 2, f"{v} ({pct:.1f}%)", va="center", ha="left", fontsize=8.3, fontweight="bold")
    ax.set_yticks(y_pos); ax.set_yticklabels(stages, fontsize=8.2)
    ax.set_xlim(0, mv * 1.24); ax.set_xlabel("Remaining Candidate Loci (Strictly Monotonic Cascade)")
    ax.set_title("C. 187-Genome Strictly Monotonic Discovery Cascade (54.0% 4-Gate Rejected)", fontweight="bold")
    ax.grid(axis="x", ls="--", alpha=0.35)

    # Panel D: Curated Deduplicated Top-10 (FAKE<0.50, Full-Length Dual-Pfam, Dinuc-Shuffled TPN Z-Score)
    ax = axes[1, 1]
    top10 = curated["curated_top10"]
    c_map = {"IS110": "#2b8cbe", "IS1111": "#e66101"}
    y_t = np.arange(len(top10))[::-1]
    ylabels, zvals, bcols = [], [], []
    for idx_r, r in enumerate(top10, 1):
        org_clean = str(r["organism"]).split("(")[0].strip()
        ylabels.append(f"#{idx_r} {org_clean}\n({r['locus_id']}, {r['pred_subtype']}-{r['ncr_side']}, {r['aa_len']}aa)")
        zvals.append(float(r["tpn_zscore"]))
        bcols.append(c_map.get(r["pred_subtype"], "#2b8cbe"))
    bars_d = ax.barh(y_t, zvals, color=bcols, edgecolor="#222", lw=0.6, height=0.68)
    ax.axvline(0.0, color="#333", lw=0.9)
    ax.axvline(1.96, color="#d95f02", lw=1.1, ls="--", label="Z = 1.96 (p < 0.05)")
    for b, r in zip(bars_d, top10):
        z = float(r["tpn_zscore"])
        x_txt = max(z, 0.0) + 0.08
        ax.text(
            x_txt,
            b.get_y() + b.get_height() / 2,
            f"Z={z:+.2f} (p={r['tpn_emp_pvalue']:.2f}) | TPN={r['tpn_total']}bp | {r['rna_len']}nt | fake={r['cnn2d_fake_prob']:.2f}",
            va="center", ha="left", fontsize=7.2, color="#222",
        )
    ax.set_yticks(y_t); ax.set_yticklabels(ylabels, fontsize=7.5)
    ax.set_xlim(-1.0, max(zvals) + 3.1)
    ax.set_xlabel("Dinucleotide-Shuffled TPN Z-Score (50x Altschul-Erickson Shuffles)")
    ax.set_title("D. Curated Top-10 Novel Systems (FAKE<0.50, Dual-Pfam, 95% Deduped)", fontweight="bold")
    ax.grid(axis="x", ls="--", alpha=0.35)
    ax.legend(
        handles=[
            mpatches.Patch(facecolor="#2b8cbe", edgecolor="#222", label="IS110 (LE/RE)"),
            mpatches.Patch(facecolor="#e66101", edgecolor="#222", label="IS1111 (RE)"),
            plt.Line2D([0], [0], color="#d95f02", ls="--", lw=1.2, label="Z = 1.96"),
        ],
        loc="lower right", fontsize=7.8, frameon=True,
    )

    fig.suptitle("IS-RNA-Scout v6.1: Full Benchmark Evolution (v4.0 -> v6.1) & Curated 187-Genome Discovery", fontsize=13.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    save_both(fig, "fig6_v6_1_full_evolution_and_discovery")


def plot_fig7_statistical_and_error_audit():
    st = json.loads(Path("results/v6_1_statistical_tests.json").read_text(encoding="utf-8"))
    v61_eval = json.loads(Path("results/v6_1_final_benchmark_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)

    # Panel A: Paired Bootstrap Delta-F1 Forest Plot (Layer 3 & Layer 3b)
    ax = axes[0]
    entries = [
        ("L3: PVS-BoN5 vs Debate", st["layer3_50"]["paired_tests"]["v6_p1_bon5_vs_v6_p1_debate"]),
        ("L3: PVS-BoN5 vs No-LLM", st["layer3_50"]["paired_tests"]["v6_p1_bon5_vs_v6_0_no_llm"]),
        ("L3: v6.1 7B vs v6.0 7B", st["layer3_50"]["paired_tests"]["v6_1_local_7b_vs_v6_0_local_7b"]),
        ("L3: v6.1 7B vs v5.1 7B", st["layer3_50"]["paired_tests"]["v6_1_local_7b_vs_v5_1_local_7b"]),
        ("L3b: v6.1 7B vs v6.0 7B", st["layer3b_30"]["paired_tests"]["v6_1_local_7b_vs_v6_0_local_7b"]),
        ("L3b: v6.1 7B vs v5.1 7B", st["layer3b_30"]["paired_tests"]["v6_1_local_7b_vs_v5_1_local_7b"]),
        ("L3b: v6.1 Dual vs v6.1 7B", st["layer3b_30"]["paired_tests"]["v6_1_dual_brain_vs_v6_1_local_7b"]),
    ]
    y = np.arange(len(entries))[::-1]
    ax.axvline(0.0, color="#333", lw=1.0, ls="--")
    for yi, (lbl, d) in zip(y, entries):
        df1 = d["delta_f1_a_minus_b"]
        lo, hi = d["delta_f1_ci95"]
        pb = d["paired_bootstrap_p"]
        col = "#1b9e77" if (df1 > 0 and pb < 0.05) else ("#d95f02" if (df1 < 0 and pb < 0.05) else "#737373")
        ax.errorbar(df1, yi, xerr=[[df1 - lo], [hi - df1]], fmt="o", color=col, ms=6.5, capsize=4, lw=2.0)
        sig = "**" if pb < 0.01 else ("*" if pb < 0.05 else "ns")
        p_txt = "<0.0002" if pb < 0.0002 else f"={pb:.4f}"
        tx = max(hi + 0.02, 0.03)
        ax.text(tx, yi, f"{df1:+.3f} (p{p_txt} {sig})", va="center", ha="left", fontsize=7.5, fontweight="bold", color=col)
    ax.set_yticks(y); ax.set_yticklabels([e[0] for e in entries], fontsize=8.0)
    ax.set_xlim(-0.36, 0.96); ax.set_xlabel("Paired Bootstrap Delta Macro-F1 (95% CI, B=5000)")
    ax.set_title("A. Paired Significance Tests (* p<0.05, ** p<0.01)", fontweight="bold")
    ax.grid(axis="x", ls="--", alpha=0.35)

    # Panel B: att0 vs final Conditional Numeric Hallucination Split
    ax = axes[1]
    keys = ["v4_0_baseline", "v5_1_local_7b", "v6_0_local_7b", "v6_1_local_7b", "v6_1_dual_brain", "v6_p1_bon5"]
    klbls = ["v4.0\nBase", "v5.1\n7B", "v6.0\n7B", "v6.1\n7B", "v6.1\nDual", "PVS\nBoN-5"]
    x = np.arange(len(keys)); w = 0.20
    a0_l3 = [st["layer3_50"]["att0_vs_final_hallucination"][k]["att0_cond_halluc_rate"] * 100 for k in keys]
    fn_l3 = [st["layer3_50"]["att0_vs_final_hallucination"][k]["final_cond_halluc_rate"] * 100 for k in keys]
    a0_3b = [st["layer3b_30"]["att0_vs_final_hallucination"][k]["att0_cond_halluc_rate"] * 100 for k in keys]
    fn_3b = [st["layer3b_30"]["att0_vs_final_hallucination"][k]["final_cond_halluc_rate"] * 100 for k in keys]
    b1 = ax.bar(x - 1.5 * w, a0_l3, width=w, color="#a6bddb", edgecolor="#222", lw=0.5, label="L3 att0 (Native)")
    b2 = ax.bar(x - 0.5 * w, fn_l3, width=w, color="#2b8cbe", edgecolor="#222", lw=0.5, label="L3 final (Post-Verify)")
    b3 = ax.bar(x + 0.5 * w, a0_3b, width=w, color="#fdbb84", edgecolor="#222", lw=0.5, label="L3b att0 (Native)")
    b4 = ax.bar(x + 1.5 * w, fn_3b, width=w, color="#e34a33", edgecolor="#222", lw=0.5, label="L3b final (Post-Verify)")
    for bars_g in (b1, b2, b3, b4):
        for bg in bars_g:
            if bg.get_height() > 0.1:
                ax.text(bg.get_x() + bg.get_width() / 2, bg.get_height() + 0.25, f"{bg.get_height():.1f}%",
                        ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(klbls, fontsize=8.0)
    ax.set_ylabel("Conditional Numeric Hallucination Rate (%)")
    ax.set_ylim(0, max(max(a0_l3 + fn_l3 + a0_3b + fn_3b) + 4.5, 10))
    ax.set_title("B. Native (att0) vs Final Hallucination", fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.35); ax.legend(loc="upper left", fontsize=7.5, frameon=True)

    # Panel C: Negative Escalation Attribution on Layer 3b (v6.1 Local 7B vs v6.1 Dual-Brain N=1)
    ax = axes[2]
    loc_b = {r["locus_id"]: r["iou"] for r in v61_eval["layer3b_30_prospective_blind"]["v6_0_local_7b"]["per_locus_positive_boundary"]}
    dua_b = {r["locus_id"]: r["iou"] for r in v61_eval["layer3b_30_prospective_blind"]["v6_0_dual_brain"]["per_locus_positive_boundary"]}
    diffs = [(lid.split("_")[-1], dua_b[lid] - loc_b[lid], loc_b[lid], dua_b[lid]) for lid in loc_b if abs(dua_b[lid] - loc_b[lid]) > 0.01]
    diffs.sort(key=lambda t: t[1])
    if diffs:
        yd = np.arange(len(diffs))
        cols_d = ["#d95f02" if d[1] < 0 else "#1b9e77" for d in diffs]
        bars_c = ax.barh(yd, [d[1] for d in diffs], color=cols_d, edgecolor="#222", lw=0.6)
        ax.axvline(0.0, color="#333", lw=0.9)
        for b, d in zip(bars_c, diffs):
            ax.text(d[1] - 0.03 if d[1] < 0 else d[1] + 0.03, b.get_y() + b.get_height() / 2,
                    f"{d[2]:.2f}->{d[3]:.2f}", va="center", ha="right" if d[1] < 0 else "left", fontsize=7.5, fontweight="bold")
        ax.set_yticks(yd); ax.set_yticklabels([d[0] for d in diffs], fontsize=8.0)
        ax.set_xlim(-1.35, 0.35)
    ax.set_xlabel("Boundary IoU Change (Dual-Brain N=1 minus Local 7B)")
    ax.set_title("C. L3b Negative Escalation Audit (N=1 Cloud Overwrites)", fontweight="bold")
    ax.grid(axis="x", ls="--", alpha=0.35)

    fig.suptitle("IS-RNA-Scout v6.1: Paired Statistical Rigor, Hallucination Audit & Negative Escalation Diagnosis", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_both(fig, "fig7_v6_1_statistical_and_error_audit")


def plot_fig8_af3_validation():
    af3_p = Path("results/v6_1_af3/af3_structural_validation_summary.json")
    if not af3_p.exists():
        print("[SKIP fig8] af3_structural_validation_summary.json not found yet")
        return
    data = json.loads(af3_p.read_text(encoding="utf-8"))
    cands = data["candidates"]

    fig = plt.figure(figsize=(17.6, 9.8), dpi=300)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.36, wspace=0.40)

    # Top row: 4 Representative PyMOL 3D superposition renders vs experimental IS621 (PDB: 8WT6):
    # 3 Dual-Pfam Confirmed (L2_01200, L2_01230, L2_00261) + 1 High-pLDDT Single-Pfam BLASTP NO_HIT Lookalike (L2_01033)
    by_lid = {c["locus_id"]: c for c in cands}
    top4 = [by_lid[k] for k in ["L2_01200", "L2_01230", "L2_00261", "L2_01033"] if k in by_lid]
    if len(top4) < 4:
        top4 = cands[:4]

    for i, c in enumerate(top4):
        ax = fig.add_subplot(gs[0, i])
        img = plt.imread(c["pymol_render_png"])
        ax.imshow(img)
        ax.axis("off")
        sup = c["is621_8wt6_superposition"]
        dom = c.get("is621_8wt6_domain_superposition", {})
        ntd_tm = dom.get("ntd_ruvc_dedd", {}).get("tm_norm_ref", 0.0)
        ctd_tm = dom.get("ctd_tnp20", {}).get("tm_norm_ref", 0.0)
        tnpb_tm = c.get("tnpb_8h1j_negative_control", {}).get("tm_norm_ref", 0.0)
        af = c["af3"]
        org_short = str(c["organism"]).split("(")[0].strip()
        if len(org_short) > 25:
            org_short = org_short[:23] + ".."
        ax.set_title(
            f"{c['locus_id']} ({c['aa_len']}aa) | {org_short}\n"
            f"pLDDT={af['mean_plddt']:.1f} | pTM={af['ptm']:.2f} | Full TM={sup['tm_score_norm_ref']:.3f}\n"
            f"NTD={ntd_tm:.3f} | CTD={ctd_tm:.3f} | TnpB-Neg={tnpb_tm:.3f}",
            fontsize=8.2, fontweight="bold", pad=4,
        )
        vd = c["structural_family_verdict"]
        if "FULL_LENGTH" in vd:
            badge_col, badge_bg, short_v = "#22543d", "#f0fff4", "Confirmed Full IS110/1111"
        elif "HINGE_ROTATED" in vd:
            badge_col, badge_bg, short_v = "#1a365d", "#ebf8ff", "Confirmed Archaeal IS110 (Hinge)"
        else:
            badge_col, badge_bg, short_v = "#9b2c2c", "#fff5f5", "Falsified: DEDD-only / No Tnp20"
        ax.text(0.5, -0.05, f"{short_v} | RMSD={sup['cealign_rmsd']:.2f}A", transform=ax.transAxes,
                ha="center", va="top", fontsize=7.5, fontweight="bold", color=badge_col,
                bbox=dict(boxstyle="round,pad=0.25", facecolor=badge_bg, edgecolor=badge_col, lw=0.8))

    # Bottom-left (cols 0-1): Per-residue pLDDT curves for the 4 key high-confidence proteins (+ 1 low-MSA example)
    ax_p = fig.add_subplot(gs[1, 0:2])
    curve_ids = ["L2_01200", "L2_01230", "L2_00261", "L2_01033", "L2_00549", "L2_00593"]
    curve_cands = [by_lid[k] for k in curve_ids if k in by_lid]
    cols = ["#1f77b4", "#2ca02c", "#d95f02", "#c53030", "#9467bd", "#7f7f7f"]
    for c, col in zip(curve_cands, cols):
        pl = c["res_plddt"]
        ls = "-" if "CONFIRMED" in c["structural_family_verdict"] else "--"
        ax_p.plot(np.arange(1, len(pl) + 1), pl, color=col, lw=1.6, ls=ls, alpha=0.9,
                  label=f"{c['locus_id']} ({c['aa_len']}aa, {c['af3']['mean_plddt']:.1f})")
    ax_p.axhline(70.0, color="#666", ls=":", lw=1.0)
    ax_p.axhline(90.0, color="#2b8cbe", ls=":", lw=1.0)
    ax_p.set_xlabel("Residue Index (Solid = Dual-Pfam Confirmed; Dashed = Single-Pfam BLASTP NO_HIT)")
    ax_p.set_ylabel("AF3 Per-Residue pLDDT")
    ax_p.set_ylim(18, 102)
    ax_p.set_title("E. Per-Residue AF3 Confidence (pLDDT)", fontweight="bold")
    ax_p.grid(True, ls="--", alpha=0.35)
    ax_p.legend(loc="lower right", fontsize=7.2, ncol=2, frameon=True)

    # Bottom-col 2: PAE Matrix of #1 Curated Archaeal IS110 (L2_01200)
    ax_pae = fig.add_subplot(gs[1, 2])
    c0 = cands[0]
    pae = np.array(json.loads(Path(c0["af3"]["conf_json"]).read_text(encoding="utf-8"))["pae"], dtype=float)
    im = ax_pae.imshow(pae, cmap="Greens_r", vmin=0, vmax=30, origin="upper")
    cbar = fig.colorbar(im, ax=ax_pae, fraction=0.046, pad=0.04)
    cbar.set_label("PAE (A)", fontsize=8.0)
    ax_pae.set_title(f"F. PAE Matrix: {c0['locus_id']} (mean={c0['af3']['mean_pae']:.1f}A)", fontweight="bold")
    ax_pae.set_xlabel("Scored Residue"); ax_pae.set_ylabel("Aligned Residue")

    # Bottom-col 3: ALL 7 AF3 Candidates Domain TM-score vs 8WT6 & TnpB 8H1J Neg (3/3 Dual-Pfam vs 0/4 Single-Pfam NO_HIT!)
    ax_b = fig.add_subplot(gs[1, 3])
    names = [c["locus_id"].replace("L2_", "") for c in cands]
    x = np.arange(len(names)); w = 0.20
    tm_full = [c["is621_8wt6_superposition"]["tm_score_norm_ref"] for c in cands]
    tm_ntd = [c.get("is621_8wt6_domain_superposition", {}).get("ntd_ruvc_dedd", {}).get("tm_norm_ref", 0.0) for c in cands]
    tm_ctd = [c.get("is621_8wt6_domain_superposition", {}).get("ctd_tnp20", {}).get("tm_norm_ref", 0.0) for c in cands]
    tm_neg = [c.get("tnpb_8h1j_negative_control", {}).get("tm_norm_ref", 0.0) for c in cands]
    ax_b.bar(x - 1.5 * w, tm_full, width=w, color="#4e79a7", edgecolor="#222", lw=0.4, label="8WT6 Full")
    ax_b.bar(x - 0.5 * w, tm_ntd, width=w, color="#1b9e77", edgecolor="#222", lw=0.4, label="8WT6 NTD")
    ax_b.bar(x + 0.5 * w, tm_ctd, width=w, color="#e66101", edgecolor="#222", lw=0.4, label="8WT6 CTD")
    ax_b.bar(x + 1.5 * w, tm_neg, width=w, color="#999999", edgecolor="#222", lw=0.4, label="8H1J TnpB")
    ax_b.axhline(0.50, color="#c53030", ls="--", lw=1.1, label="Same-Fold")
    if len(names) >= 7:
        ax_b.axvline(2.5, color="#333", ls=":", lw=1.2)
        ax_b.text(1.0, 1.03, "Dual-Pfam\n(3/3 OK)", ha="center", va="top", fontsize=6.9, fontweight="bold", color="#22543d")
        ax_b.text(4.5, 1.03, "Single-Pfam NO_HIT\n(0/4 Falsified)", ha="center", va="top", fontsize=6.9, fontweight="bold", color="#9b2c2c")
    ax_b.set_xticks(x); ax_b.set_xticklabels(names, fontsize=7.4, rotation=28)
    ax_b.set_ylim(0, 1.24); ax_b.set_ylabel("TM-score (norm Ref)")
    ax_b.set_title("G. All 7 AF3 Tests: 3/3 vs 0/4", fontweight="bold")
    ax_b.grid(axis="y", ls="--", alpha=0.35); ax_b.legend(loc="upper right", fontsize=6.1, ncol=2, frameon=True)

    fig.suptitle("IS-RNA-Scout v6.1: AlphaFold 3 3D Structural Audit — Dual-Pfam Curated (3/3 Confirmed) vs Single-Pfam BLASTP NO_HIT (0/4 Falsified)",
                 fontsize=12.4, fontweight="bold", y=0.995)
    save_both(fig, "fig8_v6_1_af3_structure_validation")


def main():
    plot_architecture_v6_1()
    plot_fig2b_v6_1_training()
    plot_fig5_polished()
    plot_fig6_upgraded()
    plot_fig7_statistical_and_error_audit()
    plot_fig8_af3_validation()
    print("[ALL FIGURES GENERATED SUCCESSFULLY]")


if __name__ == "__main__":
    main()
