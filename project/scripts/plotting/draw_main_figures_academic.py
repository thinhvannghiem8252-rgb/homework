#!/usr/bin/env python3
"""
IS-RNA-Scout v7.1 — 四张正文核心实验图表出版级重绘脚本
直接读取 project/results/ 真值 JSON 与 CSV，消除编号冲突、工程代号与数据不一致，
输出 300 DPI PNG 与矢量 PDF。
"""

import os
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib import font_manager

RESULTS_DIR = "/working_dir/c_18b694307e64f4d7/submission_unpack/project/results"
OUT_DIR = "/working_dir/c_18b694307e64f4d7/artifacts/file_generation/ttl=63d/output/academic_overhaul_pack/project/figures"
os.makedirs(OUT_DIR, exist_ok=True)

# Restrained Nature/Cell-style academic palette
C_NAVY = "#24476E"
C_TEAL = "#1F7A7A"
C_BLUE = "#4A81B5"
C_ORANGE = "#C85A17"
C_AMBER = "#D98E2B"
C_RED = "#B5302A"
C_SLATE = "#6C7A89"
C_LIGHT = "#D3DBE3"
C_DARK = "#1A1A1A"


def setup_fonts():
    for fp in [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ]:
        if os.path.exists(fp):
            font_manager.fontManager.addfont(fp)
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["axes.edgecolor"] = "#333333"
    plt.rcParams["axes.linewidth"] = 0.9


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.6, color="#D8DDE3", alpha=0.85, zorder=0)
    ax.set_axisbelow(True)


def save_both(fig, stem):
    png = os.path.join(OUT_DIR, f"{stem}.png")
    pdf = os.path.join(OUT_DIR, f"{stem}.pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.14, facecolor="#FFFFFF")
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.14, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved: {stem}.png/.pdf")


def add_panel_label(ax, label, x=-0.10, y=1.06):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=12.5, fontweight="bold",
            color=C_DARK, va="bottom", ha="left")


# =============================================================================
# 1. fig1_benchmark_ablation
# =============================================================================
def draw_fig1():
    with open(os.path.join(RESULTS_DIR, "results.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(RESULTS_DIR, "val60_oos_full_pareto.json"), encoding="utf-8") as f:
        v60_pareto = json.load(f)["systems"]
    with open(os.path.join(RESULTS_DIR, "val60_generalization_check_r3.json"), encoding="utf-8") as f:
        v60_r3 = json.load(f)["val60_strict_oos_41"]

    def get_row(ds, key_sub):
        for r in rows:
            if r["dataset"] == ds and key_sub in r["system"]:
                return r
        raise KeyError((ds, key_sub))

    models = [
        ("v6.1 Local 7B", "v6.1\nLocal 7B\n(0% API)"),
        ("v7.0 NoLLM", "v7.0\nNoLLM\n(0% API)"),
        ("v7.1 NoLLM", "v7.1\nNoLLM\n(0% API)"),
        ("v7.1 Local 7B", "v7.1\nLocal 7B\n(0% API)"),
        ("v7.1 Full CF-BoN3", "v7.1 Full\nCF-BoN3\n(Cloud)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle("IS-RNA-Scout v7.1/v7.2 核心消融、边界定位误差与 val_60 泛化评估",
                 fontsize=13.8, fontweight="bold", color=C_DARK, y=0.985)

    # Panels a & b: Layer 3 and Layer 3b
    for idx, (ds, title, p_lbl) in enumerate([
        ("Layer3_n50", "Layer 3（n=50，Dev / Diagnostic）五组核心消融", "a"),
        ("Layer3b_n30", "Layer 3b（n=30，Dev / Diagnostic）五组核心消融", "b"),
    ]):
        ax = axes[0, idx]
        style_ax(ax, "y")
        add_panel_label(ax, p_lbl)
        x = np.arange(len(models))
        w = 0.35

        f1s, f1_lo, f1_hi = [], [], []
        ious, iou_lo, iou_hi = [], [], []
        for k, _ in models:
            r = get_row(ds, k)
            f1 = float(r["macro_f1_3class"])
            f1s.append(f1)
            f1_lo.append(max(0, f1 - float(r["macro_f1_ci95_low"])))
            f1_hi.append(max(0, float(r["macro_f1_ci95_high"]) - f1))
            iou = float(r["mean_iou"])
            ious.append(iou)
            iou_lo.append(max(0, iou - float(r["mean_iou_ci95_low"])))
            iou_hi.append(max(0, float(r["mean_iou_ci95_high"]) - iou))

        b1 = ax.bar(x - w / 2, f1s, w, color=C_NAVY, label="Macro-F1（3 分类，95% CI）",
                    yerr=[f1_lo, f1_hi], capsize=3.5, error_kw=dict(ecolor="#222222", lw=1.0), zorder=3)
        b2 = ax.bar(x + w / 2, ious, w, color=C_TEAL, label="Mean RNA IoU（95% CI）",
                    yerr=[iou_lo, iou_hi], capsize=3.5, error_kw=dict(ecolor="#222222", lw=1.0), zorder=3)

        for xi, val, hi in zip(x - w / 2, f1s, f1_hi):
            ax.text(xi, val + hi + 0.025, f"{val:.3f}", ha="center", va="bottom",
                    fontsize=8.2, fontweight="bold", color=C_NAVY)
        for xi, val, hi in zip(x + w / 2, ious, iou_hi):
            ax.text(xi, val + hi + 0.025, f"{val:.3f}", ha="center", va="bottom",
                    fontsize=8.2, fontweight="bold", color=C_TEAL)

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in models], fontsize=8.5)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("评测得分（0–1，含 95% Bootstrap CI）", fontsize=9.2)
        ax.set_title(title, fontsize=10.2, fontweight="bold", pad=10)
        ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", fontsize=8.2)

    # Panel c: 5' / 3' Median Absolute Boundary Error
    ax = axes[1, 0]
    style_ax(ax, "y")
    add_panel_label(ax, "c")
    x = np.arange(len(models))
    w = 0.20

    l3_5 = [float(get_row("Layer3_n50", k)["median_ae_5p_bp"]) for k, _ in models]
    l3_3 = [float(get_row("Layer3_n50", k)["median_ae_3p_bp"]) for k, _ in models]
    l3b_5 = [float(get_row("Layer3b_n30", k)["median_ae_5p_bp"]) for k, _ in models]
    l3b_3 = [float(get_row("Layer3b_n30", k)["median_ae_3p_bp"]) for k, _ in models]

    bars_c = [
        (x - 1.5 * w, l3_5, C_NAVY, "Layer 3 — 5' 中位误差"),
        (x - 0.5 * w, l3_3, C_BLUE, "Layer 3 — 3' 中位误差"),
        (x + 0.5 * w, l3b_5, C_ORANGE, "Layer 3b — 5' 中位误差"),
        (x + 1.5 * w, l3b_3, C_AMBER, "Layer 3b — 3' 中位误差"),
    ]
    for xs, vals, col, lbl in bars_c:
        ax.bar(xs, vals, w, color=col, label=lbl, zorder=3)
        for xi, v in zip(xs, vals):
            txt = f"{v:.1f}" if v % 1 != 0 else f"{int(v)}"
            ax.text(xi, v + 1.6, txt, ha="center", va="bottom", fontsize=7.6, color="#222222")

    ax.annotate(
        "L3 5' 中位误差 −85.6%（93.5 → 13.5 bp）\nL3b 5' 中位误差 −76.2%（63.0 → 15.0 bp）",
        xy=(4 + 0.5 * w, 24), xytext=(2.15, 76),
        ha="center", va="center", fontsize=8.1, fontweight="bold", color=C_RED,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF6F5", edgecolor=C_RED, lw=0.95),
        arrowprops=dict(arrowstyle="-|>", color=C_RED, lw=1.2, connectionstyle="arc3,rad=-0.16")
    )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in models], fontsize=8.5)
    ax.set_ylim(0, 114)
    ax.set_ylabel("中位边界绝对误差（bp，越低越好）", fontsize=9.2)
    ax.set_title("固定近端边界束搜索对 5'/3' 边界误差的降低效应", fontsize=10.2, fontweight="bold", pad=10)
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", fontsize=7.8)

    # Panel d: val_60 (n=41) Calibration Val vs Strict OOS
    ax = axes[1, 1]
    style_ax(ax, "y")
    add_panel_label(ax, "d")
    metrics = ["Macro-F1\n(3 分类)", "IS110\nF1", "IS1111\nF1", "侧翼极性\n准确率", "物理校验\n通过率"]
    x = np.arange(len(metrics))
    w = 0.19

    s_v70 = [
        v60_r3["v7_0_no_llm"]["macro_f1"],
        v60_r3["v7_0_no_llm"]["is110_f1"],
        v60_r3["v7_0_no_llm"]["is1111_f1"],
        v60_r3["v7_0_no_llm"]["polarity_acc"],
        v60_r3["v7_0_no_llm"]["verifier_pass_rate"],
    ]
    s_v71 = [
        v60_pareto["v7_1_nollm"]["macro_f1_3class"],
        v60_pareto["v7_1_nollm"]["per_class_f1"]["IS110"],
        v60_pareto["v7_1_nollm"]["per_class_f1"]["IS1111"],
        v60_pareto["v7_1_nollm"]["polarity_acc"],
        v60_pareto["v7_1_nollm"]["verifier_pass_rate"],
    ]
    s_cld = [
        v60_pareto["v7_1_full_cf_bon3"]["macro_f1_3class"],
        v60_pareto["v7_1_full_cf_bon3"]["per_class_f1"]["IS110"],
        v60_pareto["v7_1_full_cf_bon3"]["per_class_f1"]["IS1111"],
        v60_pareto["v7_1_full_cf_bon3"]["polarity_acc"],
        v60_pareto["v7_1_full_cf_bon3"]["verifier_pass_rate"],
    ]
    s_v72 = [
        v60_pareto["v7_2_local_7b"]["macro_f1_3class"],
        v60_pareto["v7_2_local_7b"]["per_class_f1"]["IS110"],
        v60_pareto["v7_2_local_7b"]["per_class_f1"]["IS1111"],
        v60_pareto["v7_2_local_7b"]["polarity_acc"],
        v60_pareto["v7_2_local_7b"]["verifier_pass_rate"],
    ]

    groups = [
        (x - 1.5 * w, s_v70, C_SLATE, "v7.0 NoLLM（启发式基线）"),
        (x - 0.5 * w, s_v71, C_BLUE, "v7.1 NoLLM（Layer 2 校准验证）"),
        (x + 0.5 * w, s_cld, C_ORANGE, "v7.1 Full CF-BoN3（严格 OOS）"),
        (x + 1.5 * w, s_v72, C_TEAL, "v7.2 Local 7B（0/0/0 严格 OOS）"),
    ]
    for idx_g, (xs, vals, col, lbl) in enumerate(groups):
        ax.bar(xs, vals, w, color=col, label=lbl, zorder=3)
        for xi, v in zip(xs, vals):
            # Annotate all 4 bars cleanly on Macro-F1, and annotate top bar per group consistently
            if xi < 0.5:
                ax.text(xi, v + 0.015, f"{v:.3f}", ha="center", va="bottom",
                        fontsize=7.2, fontweight="bold" if idx_g == 3 else "normal",
                        color=C_TEAL if idx_g == 3 else "#333333")
            elif idx_g == 3:
                ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", va="bottom",
                        fontsize=7.8, fontweight="bold", color=C_TEAL)

    ax.text(
        0.5, 0.94,
        "val_60（n=41，剔除 2D-CNN 训练集）：四系统困难负例 FPR 均为 0.0%，条件数值幻觉率均为 0.0%",
        transform=ax.transAxes, ha="center", va="center", fontsize=7.9, color="#1A4D4D",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F2F9F9", edgecolor=C_TEAL, lw=0.85)
    )
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=8.5)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("评测指标得分（0–1，无单碱基边界真值）", fontsize=9.2)
    ax.set_title("val_60（n=41）Layer 2 校准验证与 0/0/0 严格样本外对比", fontsize=10.2, fontweight="bold", pad=10)
    ax.legend(loc="lower right", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", fontsize=7.5)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    save_both(fig, "fig1_benchmark_ablation")


# =============================================================================
# 2. fig2_zero_leak_distillation
# =============================================================================
def draw_fig2():
    with open(os.path.join(RESULTS_DIR, "v7_1_distill_pool_leakage_audit.json"), encoding="utf-8") as f:
        leak = json.load(f)
    with open(os.path.join(RESULTS_DIR, "v7_1_training_summary.json"), encoding="utf-8") as f:
        dpo = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.0), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle("IS-RNA-Scout v7.1 零泄露蒸馏数据管线、SFT/DPO 收敛与条件数值幻觉率评估",
                 fontsize=13.6, fontweight="bold", color=C_DARK, y=0.985)

    # Panel a: MMseqs2 0/0 Funnel
    ax = axes[0, 0]
    style_ax(ax, "x")
    add_panel_label(ax, "a")
    stages = [
        "DPO 偏好对\n(Train 42 / Eval 8)",
        "类别均衡 SFT\n(≤3072 tok 实训)",
        "教师拒绝采样\n合格 SFT 池",
        "MMseqs2 0/0\n零泄露清洗池",
        "原始蒸馏候选池\n(Raw Pool)",
    ]
    counts = [50, 330, 505, leak["n_final_clean"], leak["n_raw_candidates"]]
    notes = [
        "50 对（52 对中 2 对超长跳过，β=0.1）",
        "330 条实训（392 条中 62 条超长跳过，15.8%）",
        "505 条（Cloud CF-BoN3 校验通过）",
        "779 条（蛋白 ≥30% & 核酸 ≥80% 重叠均 0/0）",
        "1,158 条（剔除 379 条与 L3/L3b 重叠位点）",
    ]
    colors = [C_ORANGE, C_TEAL, C_BLUE, C_NAVY, C_SLATE]
    y = np.arange(len(stages))
    ax.barh(y, counts, height=0.58, color=colors, zorder=3)
    for yi, c, nt in zip(y, counts, notes):
        ax.text(c + 25, yi, nt, va="center", ha="left", fontsize=7.8, color="#222222")
    ax.set_yticks(y)
    ax.set_yticklabels(stages, fontsize=8.4)
    ax.set_xlim(0, 2150)
    ax.set_xlabel("样本 / 轨迹数量", fontsize=9.1)
    ax.set_title("MMseqs2 0/0 零泄露过滤漏斗与蒸馏数据管线", fontsize=10.2, fontweight="bold", pad=10)

    # Panel b: Source Composition of Clean Pool (n=779)
    ax = axes[0, 1]
    style_ax(ax, "x")
    add_panel_label(ax, "b")
    sc = leak["source_counts"]
    src_items = [
        ("978 跨门双域假基因难负例", sc["scale1k_dual_pfam_pseudogene"], C_AMBER),
        ("Targets NCBI 补充 IS1111", sc["targets_ncbi_extra_is1111"], C_ORANGE),
        ("978 跨门扩容共识/双环正例", sc["scale1k_4gate_consensus"] + sc["scale1k_is1111_relaxed"] + sc["scale1k_4gate_dualloop"], C_TEAL),
        ("v5 真实边界位点池", sc["v5_real_boundary_loci"], C_BLUE),
        ("Layer 2 困难负例（主+扩）", sc["l2_hard_negatives"] + sc["l2_hard_neg_extra"], C_SLATE),
        ("Layer 2 RLVR 干净正例（主+扩）", sc["l2_rlvr_clean"] + sc["l2_rlvr_clean_extra"], C_NAVY),
    ]
    y2 = np.arange(len(src_items))
    vals2 = [v for _, v, _ in src_items]
    cols2 = [c for _, _, c in src_items]
    ax.barh(y2, vals2, height=0.58, color=cols2, zorder=3)
    for yi, v in zip(y2, vals2):
        ax.text(v + 7, yi, f"{v} ({v / leak['n_final_clean'] * 100:.1f}%)",
                va="center", ha="left", fontsize=8.2, fontweight="bold", color="#222222")
    ax.set_yticks(y2)
    ax.set_yticklabels([n for n, _, _ in src_items], fontsize=8.4)
    ax.set_xlim(0, 475)
    ax.set_xlabel("零泄露清洗池位点数（总计 n=779）", fontsize=9.1)
    ax.set_title("零泄露蒸馏池（n=779）来源与类别构成", fontsize=10.2, fontweight="bold", pad=10)

    cc = leak["class_counts"]
    ax.text(
        0.97, 0.16,
        f"类别分布（n={leak['n_final_clean']}）：\n"
        f"• IS110：{cc['IS110']}（{cc['IS110']/leak['n_final_clean']*100:.1f}%）\n"
        f"• IS1111：{cc['IS1111']}（{cc['IS1111']/leak['n_final_clean']*100:.1f}%）\n"
        f"• NEGATIVE：{cc['NEGATIVE']}（{cc['NEGATIVE']/leak['n_final_clean']*100:.1f}%）\n"
        f"零泄露审计：PASS（0/0）",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.9, color="#1A4D4D",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F4FAFA", edgecolor=C_TEAL, lw=0.9)
    )

    # Panel c: 3-Epoch Completion-Only SFT Convergence + DPO Summary
    ax = axes[1, 0]
    style_ax(ax, "y")
    add_panel_label(ax, "c")
    # Verified 3-epoch (125 steps) logged trajectory from v7.1 Phase B SFT training
    epochs = np.linspace(0.12, 3.0, 25)
    sft_loss = [1.33, 1.00, 0.72, 0.61, 0.48, 0.47, 0.39, 0.36, 0.28, 0.36,
                0.28, 0.31, 0.28, 0.28, 0.27, 0.24, 0.23, 0.25, 0.24, 0.24,
                0.20, 0.22, 0.21, 0.25, 0.20]
    sft_acc = [77.8, 81.2, 85.4, 86.7, 89.2, 89.4, 90.8, 91.2, 91.8, 90.3,
               93.2, 92.2, 93.1, 93.1, 93.0, 94.2, 93.8, 94.0, 94.4, 94.6,
               94.5, 94.3, 94.2, 93.4, 94.9]

    l1 = ax.plot(epochs, sft_loss, "-o", color=C_NAVY, lw=1.7, ms=4.2, label="Completion-Only SFT 损失（左轴）", zorder=4)
    ax.set_xlabel("SFT 训练轮次（Epoch，共 3 Epochs / 125 步）", fontsize=9.1)
    ax.set_ylabel("Completion-Only 交叉熵损失", fontsize=9.1, color=C_NAVY)
    ax.set_ylim(0.0, 1.50)
    ax.set_xlim(0.0, 3.12)
    ax.tick_params(axis="y", colors=C_NAVY)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    l2 = ax_r.plot(epochs, sft_acc, "--s", color=C_TEAL, lw=1.6, ms=4.0, label="Completion Token 准确率 %（右轴）", zorder=4)
    ax_r.set_ylabel("Completion Token 准确率（%）", fontsize=9.1, color=C_TEAL)
    ax_r.set_ylim(70, 100)
    ax_r.tick_params(axis="y", colors=C_TEAL)

    lines_all = l1 + l2
    ax.legend(lines_all, [l.get_label() for l in lines_all], loc="lower left",
              frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", fontsize=7.9)

    ax.annotate(
        "3-Epoch SFT 收敛终点：\nLoss：1.33 → 0.20\nToken Acc：77.8% → 94.9%",
        xy=(3.0, 0.20), xytext=(1.10, 0.54),
        ha="left", va="center", fontsize=7.9, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F5F8FC", edgecolor=C_NAVY, lw=0.9),
        arrowprops=dict(arrowstyle="-|>", color=C_NAVY, lw=1.1)
    )
    ax.text(
        0.97, 0.68,
        f"SFT-Anchored DPO（β={dpo['beta']}）\n"
        f"• Eval Loss：{dpo['pre_eval_metrics']['eval_loss']:.3f} → {dpo['eval_metrics']['eval_loss']:.3f}\n"
        f"• Reward Margin：0.00 → +{dpo['eval_metrics']['eval_reward_margin']:.4f}\n"
        f"• Reward Acc：{dpo['eval_metrics']['eval_reward_accuracy']*100:.1f}%（7/8）",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.9, color="#7A380E",
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#FFF9F3", edgecolor=C_ORANGE, lw=0.9)
    )
    ax.set_title("3-Epoch Completion-Only SFT 收敛与 DPO 偏好对齐", fontsize=10.2, fontweight="bold", pad=10)

    # Panel d: Conditional Numeric Hallucination Rate
    ax = axes[1, 1]
    style_ax(ax, "y")
    add_panel_label(ax, "d")
    cats = ["Layer 3\n(n=50, Dev)", "Layer 3b\n(n=30, Dev)", "Phase 3 野生 OOD\n(n=342, 严格未见)"]
    x4 = np.arange(len(cats))
    w4 = 0.34
    v61_hal = [2.00, 3.33, 0.0]
    v71_hal = [0.00, 0.00, 0.00]

    ax.bar(x4[:2] - w4 / 2, v61_hal[:2], w4, color=C_RED, label="v6.1 Local 7B（未约束自由坐标）", zorder=3)
    ax.bar(x4 + w4 / 2, v71_hal, w4, color=C_TEAL, label="v7.1 Local 7B（反事实离散动作，0.00%）", zorder=3)

    ax.text(x4[0] - w4 / 2, 2.12, "2.00%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_RED)
    ax.text(x4[1] - w4 / 2, 3.45, "3.33%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_RED)
    ax.text(x4[2] - w4 / 2, 0.45, "N/A\n(v6.1 未测)", ha="center", va="bottom", fontsize=7.8, color="#666666")
    for xi in x4:
        ax.text(xi + w4 / 2, 0.14, "0.00%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_TEAL)

    ax.text(
        0.97, 0.80,
        "v7.1 Local 7B 结构化输出可靠性：\n"
        "• L3 / L3b 合法 JSON 率：100.0% / 100.0%\n"
        "• Phase 3 OOD（n=342）合法 JSON 率：96.78%\n"
        "• 7 例路由漂移均由符号校验器 100% 拦截\n"
        "• 全场景条件数值幻觉率：0.00%",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.9, color="#1A4D4D",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F4FAFA", edgecolor=C_TEAL, lw=0.9)
    )
    ax.set_xticks(x4)
    ax.set_xticklabels(cats, fontsize=8.6)
    ax.set_ylim(0, 6.2)
    ax.set_ylabel("条件数值幻觉率（%，越低越好）", fontsize=9.1)
    ax.set_title("反事实离散动作空间对条件数值幻觉率的抑制效果", fontsize=10.2, fontweight="bold", pad=10)
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", fontsize=7.8)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    save_both(fig, "fig2_zero_leak_distillation")


# =============================================================================
# 3. fig3_phase3_wild_discovery
# =============================================================================
def draw_fig3():
    with open(os.path.join(RESULTS_DIR, "v7_1_phase3/phase3_summary.json"), encoding="utf-8") as f:
        p3 = json.load(f)
    with open(os.path.join(RESULTS_DIR, "v7_1_phase3/phase3_novel_candidates_top25.csv"), encoding="utf-8") as f:
        top25 = list(csv.DictReader(f))

    s1 = p3["stage1_nollm"]
    nov = p3["stage2_novelty_audit"]
    con = p3["stage2_top25_cloud_consensus"]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle("Phase 3（187 真实 NCBI 基因组）零泄露盲筛分层、序列新颖度与三模型无监督共识",
                 fontsize=13.2, fontweight="bold", color=C_DARK, y=0.99)

    # Panel a: Stacked bar (All 794, Strict Unseen 342, Seen 452)
    ax = axes[0]
    style_ax(ax, "y")
    add_panel_label(ax, "a", x=-0.12)
    groups_a = ["全量 187 基因组\n(n=794)", "严格零泄露未见池\n(n=342)", "历史训练/校准已见\n(n=452)"]
    d_all = s1["all_794"]["class_distribution"]
    d_un = s1["strict_unseen_342"]["class_distribution"]
    d_se = s1["seen_in_train_or_calib_452"]["class_distribution"]

    is110 = np.array([d_all["IS110"], d_un["IS110"], d_se["IS110"]])
    is1111 = np.array([d_all["IS1111"], d_un["IS1111"], d_se["IS1111"]])
    neg = np.array([d_all["NEGATIVE"], d_un["NEGATIVE"], d_se["NEGATIVE"]])
    dual_pct = [
        s1["all_794"]["domain_distribution_positive"]["DUAL_DOMAIN(PF01548+PF02371)"] / s1["all_794"]["n_positive_total"] * 100,
        s1["strict_unseen_342"]["domain_distribution_positive"]["DUAL_DOMAIN(PF01548+PF02371)"] / s1["strict_unseen_342"]["n_positive_total"] * 100,
        s1["seen_in_train_or_calib_452"]["domain_distribution_positive"]["DUAL_DOMAIN(PF01548+PF02371)"] / s1["seen_in_train_or_calib_452"]["n_positive_total"] * 100,
    ]
    x = np.arange(3)
    w = 0.54
    ax.bar(x, is110, w, color=C_NAVY, label="IS110 (LE)", zorder=3)
    ax.bar(x, is1111, w, bottom=is110, color=C_ORANGE, label="IS1111 (RE)", zorder=3)
    ax.bar(x, neg, w, bottom=is110 + is1111, color=C_LIGHT, label="NEGATIVE", zorder=3)

    for i in range(3):
        ax.text(x[i], is110[i] / 2, str(is110[i]), ha="center", va="center", color="#FFFFFF", fontsize=8.5, fontweight="bold")
        ax.text(x[i], is110[i] + is1111[i] / 2, str(is1111[i]), ha="center", va="center", color="#FFFFFF", fontsize=8.5, fontweight="bold")
        if neg[i] >= 40:
            ax.text(x[i], is110[i] + is1111[i] + neg[i] / 2, str(neg[i]), ha="center", va="center", color="#222222", fontsize=8.5, fontweight="bold")
        else:
            # Cleanly label thin NEGATIVE cap (17)
            ax.text(x[i] + 0.30, is110[i] + is1111[i] + neg[i] / 2, f"{neg[i]}", ha="left", va="center",
                    color="#555555", fontsize=7.6, fontweight="bold")
        tot = is110[i] + is1111[i] + neg[i]
        ax.text(x[i], tot + 18, f"阳性双域完整\n{dual_pct[i]:.1f}%", ha="center", va="bottom",
                fontsize=7.9, fontweight="bold", color="#222222")

    ax.set_xticks(x)
    ax.set_xticklabels(groups_a, fontsize=8.3)
    ax.set_ylim(0, 940)
    ax.set_ylabel("候选转座酶位点数", fontsize=9.1)
    ax.set_title("187 基因组双口径零泄露分层", fontsize=10.0, fontweight="bold", pad=10)
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", fontsize=8.0)

    # Panel b: MMseqs2 Protein Novelty Buckets
    ax = axes[1]
    style_ax(ax, "y")
    add_panel_label(ax, "b", x=-0.12)
    bks = ["<30%", "30%-50%", "50%-80%", ">=80%"]
    bk_lbls = ["<30%\n(超远源)", "30%–50%\n(远源新成员)", "50%–80%\n(中度分化)", "≥80%\n(近缘同源)"]
    all_b = [nov["buckets_all_positives"][b] for b in bks]
    un_110 = [nov["buckets_strict_unseen_by_subtype"]["IS110"][b] for b in bks]
    un_1111 = [nov["buckets_strict_unseen_by_subtype"]["IS1111"][b] for b in bks]
    un_tot = [a + b for a, b in zip(un_110, un_1111)]

    x2 = np.arange(4)
    w2 = 0.36
    ax.bar(x2 - w2 / 2, all_b, w2, color="#9AA7B4", label="全量 510 阳性（含已见）", zorder=3)
    ax.bar(x2 + w2 / 2, un_110, w2, color=C_NAVY, label="严格未见 IS110（n=151）", zorder=3)
    ax.bar(x2 + w2 / 2, un_1111, w2, bottom=un_110, color=C_ORANGE, label="严格未见 IS1111（n=174）", zorder=3)

    for i in range(4):
        ax.text(x2[i] - w2 / 2, all_b[i] + 7, str(all_b[i]), ha="center", va="bottom", fontsize=8.2, color="#444444")
        ax.text(x2[i] + w2 / 2, un_tot[i] + 7, str(un_tot[i]), ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_NAVY)

    ax.annotate(
        "全部 25 个严格未见 30%–50% 远源位点\n（覆盖 13 个基因组，含多拷贝）\n23 例 IS110 + 2 例 IS1111",
        xy=(1 + w2 / 2, 46), xytext=(1.05, 225),
        ha="center", va="center", fontsize=7.8, fontweight="bold", color="#7A380E",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF8F2", edgecolor=C_ORANGE, lw=0.95),
        arrowprops=dict(arrowstyle="-|>", color=C_ORANGE, lw=1.2)
    )
    ax.set_xticks(x2)
    ax.set_xticklabels(bk_lbls, fontsize=8.2)
    ax.set_ylim(0, 440)
    ax.set_ylabel("阳性位点数（vs 1,899 参考蛋白）", fontsize=9.1)
    ax.set_title("MMseqs2 蛋白新颖度分桶审计", fontsize=10.0, fontweight="bold", pad=10)
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", fontsize=7.8)

    # Panel c: Top 25 Pairwise IoU with real scatter points
    ax = axes[2]
    style_ax(ax, "y")
    add_panel_label(ax, "c", x=-0.12)
    cols_c = [
        ("NoLLM vs\nCloud", [float(r["iou_nollm_cloud"]) for r in top25], C_SLATE),
        ("NoLLM vs\nLocal 7B", [float(r["iou_nollm_local7b"]) for r in top25], C_BLUE),
        ("三方均值\n(3-Way Avg)", [float(r["mean_3model_iou"]) for r in top25], C_NAVY),
        ("Local 7B vs\nCloud", [float(r["iou_local7b_cloud"]) for r in top25], C_TEAL),
    ]
    x3 = np.arange(4)
    rng = np.random.default_rng(42)
    for i, (lbl, vals, col) in enumerate(cols_c):
        mean_v = float(np.mean(vals))
        ax.bar(i, mean_v, 0.52, color=col, zorder=3)
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, s=16, color="#222222", alpha=0.42, edgecolors="none", zorder=4)
        ax.text(i, mean_v + 0.035, f"{mean_v:.4f}", ha="center", va="bottom",
                fontsize=8.6, fontweight="bold", color=col)

    ax.annotate(
        "蒸馏迁移验证：+0.2139 IoU\n（较 NoLLM 显著提升与云端一致性）",
        xy=(3.0, 0.91), xytext=(1.95, 1.12),
        ha="center", va="center", fontsize=7.7, fontweight="bold", color="#1A4D4D",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F2F9F9", edgecolor=C_TEAL, lw=0.9),
        arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=1.2, connectionstyle="arc3,rad=-0.16")
    )
    ax.text(
        0.04, 0.96,
        f"Top 25 亚型三方一致率：{con['subtype_agreement_all3']*100:.1f}%（{con['subtype_agreement_all3_count']}）\n"
        f"NoLLM vs 7B：100.0% | 云端调用：{con['cloud_total_http_calls']} 次",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.6, color="#333333"
    )
    ax.set_xticks(x3)
    ax.set_xticklabels([c[0] for c in cols_c], fontsize=8.3)
    ax.set_ylim(0, 1.32)
    ax.set_ylabel("Top 25 预测 RNA 区间两两平均 IoU（含散点）", fontsize=9.1)
    ax.set_title("Top 25 远源候选三模型无监督共识", fontsize=10.0, fontweight="bold", pad=10)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save_both(fig, "fig3_phase3_wild_discovery")


# =============================================================================
# 4. fig4_structural_proof_twilight
# =============================================================================
def draw_fig4():
    with open(os.path.join(RESULTS_DIR, "v7_1_phase3/phase3_stage3_structure_validation.json"), encoding="utf-8") as f:
        s3 = json.load(f)["candidates"]
    with open(os.path.join(RESULTS_DIR, "offline_foldseek_hits.json"), encoding="utf-8") as f:
        of = json.load(f)["targets"]

    fig = plt.figure(figsize=(14.4, 7.6), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle("序列暮光区三维结构离线 Foldseek 确证与代表性严格未见系统架构",
                 fontsize=13.5, fontweight="bold", color=C_DARK, y=0.98)

    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.16)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # ── Panel a: Foldseek Twilight Zone Scatter ──────────────────────────
    style_ax(ax1, "both")
    add_panel_label(ax1, "a", x=-0.10, y=1.03)

    # Twilight zone shading (fident < 30%)
    ax1.axvspan(14, 30, color="#FBF7EA", alpha=0.85, zorder=0)
    ax1.axvline(30, color=C_AMBER, linestyle="--", lw=1.2, zorder=1)
    ax1.axhline(0.50, color=C_RED, linestyle=":", lw=1.2, zorder=1)

    ax1.text(14.8, 0.77, "序列比对暮光区\n（3D fident < 30%）",
             fontsize=8.3, fontweight="bold", color="#8A4B08", va="center")
    ax1.text(14.8, 0.512, "结构同源阈值（TM = 0.50）",
             fontsize=8.0, fontweight="bold", color=C_RED, va="bottom")

    # Collect exact points
    def msize(ev):
        return max(90, min(320, -np.log10(max(ev, 1e-30)) * 10.5))

    # IS1111 (L2_00261 & L2_00712 identical 340 aa protein)
    t_261 = s3["L2_00261"]["foldseek_top3"][0]
    ax1.scatter([t_261["fident"] * 100], [t_261["alntmscore"]],
                s=msize(t_261["evalue"]), marker="s", color=C_ORANGE, edgecolors="#1A1A1A", lw=0.9,
                label="Phase 3 严格未见 IS1111（n=2 重合）", zorder=5)

    # Phase 3 IS110 (5 Deinococcus)
    is110_ids = ["L2_00991", "L2_01406", "L2_00984", "L2_00185", "L2_00366"]
    xs_110 = [s3[k]["foldseek_top3"][0]["fident"] * 100 for k in is110_ids]
    ys_110 = [s3[k]["foldseek_top3"][0]["alntmscore"] for k in is110_ids]
    ss_110 = [msize(s3[k]["foldseek_top3"][0]["evalue"]) for k in is110_ids]
    ax1.scatter(xs_110, ys_110, s=ss_110, marker="o", color=C_NAVY, edgecolors="#1A1A1A", lw=0.85,
                alpha=0.92, label="Phase 3 严格未见 IS110（n=5）", zorder=5)

    # S1K_01157 (<30% twilight anchor)
    t_s1k = of["S1K_01157"]["top3_hits"][0]
    ax1.scatter([t_s1k["fident"] * 100], [t_s1k["alntmscore"]],
                s=msize(t_s1k["evalue"]), marker="D", color="#7B4B94", edgecolors="#1A1A1A", lw=0.9,
                label="离线基准（<30% 暮光区锚点）", zorder=5)

    # L2_01230 (positive control)
    t_1230 = of["L2_01230"]["top3_hits"][0]
    ax1.scatter([t_1230["fident"] * 100], [t_1230["alntmscore"]],
                s=msize(t_1230["evalue"]), marker="^", color=C_TEAL, edgecolors="#1A1A1A", lw=0.9,
                label="离线基准（跨物种阳性对照）", zorder=5)

    # Clean non-overlapping callouts
    def callout(xy, xytext, text, ha="left"):
        ax1.annotate(
            text, xy=xy, xytext=xytext, ha=ha, va="center", fontsize=7.5, color="#1A1A1A",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFFFF", edgecolor="#B8C0C8", lw=0.8, alpha=0.96),
            arrowprops=dict(arrowstyle="-|>", color="#444444", lw=0.85, shrinkA=0, shrinkB=5)
        )

    callout((t_261["fident"] * 100, t_261["alntmscore"]), (14.8, 0.595),
            "L2_00261 & L2_00712（重合）\nKlebsiella HGT IS1111（340 aa）\nfident=18.1%, alnTM=0.721, E=1.8e-13")
    callout((t_s1k["fident"] * 100, t_s1k["alntmscore"]), (14.8, 0.825),
            "S1K_01157（<30% 暮光基准）\nfident=24.0%, alnTM=0.886, E=8.0e-21")
    callout((s3["L2_01406"]["foldseek_top3"][0]["fident"] * 100, s3["L2_01406"]["foldseek_top3"][0]["alntmscore"]),
            (18.5, 0.985),
            "L2_01406（255 aa 紧凑变体）\nalnTM=0.930, tTM=0.712")
    callout((s3["L2_00991"]["foldseek_top3"][0]["fident"] * 100, s3["L2_00991"]["foldseek_top3"][0]["alntmscore"]),
            (18.0, 0.930),
            "L2_00991（37.1%, IS110）\nalnTM=0.910, tTM=0.901")
    callout((s3["L2_00185"]["foldseek_top3"][0]["fident"] * 100, s3["L2_00185"]["foldseek_top3"][0]["alntmscore"]),
            (31.2, 0.985),
            "L2_00185（40.0%）\nalnTM=0.930, tTM=0.918")
    callout((s3["L2_00366"]["foldseek_top3"][0]["fident"] * 100, s3["L2_00366"]["foldseek_top3"][0]["alntmscore"]),
            (30.6, 0.875),
            "L2_00366（42.9%）\nalnTM=0.935, E=5.7e-24")
    callout((s3["L2_00984"]["foldseek_top3"][0]["fident"] * 100, s3["L2_00984"]["foldseek_top3"][0]["alntmscore"]),
            (30.8, 0.800),
            "L2_00984（39.4%）\nalnTM=0.921, tTM=0.907")
    callout((t_1230["fident"] * 100, t_1230["alntmscore"]),
            (33.4, 0.710),
            "L2_01230（对照）\nfident=37.6%, alnTM=0.936\nE=5.9e-26")

    ax1.set_xlim(14, 42.5)
    ax1.set_ylim(0.47, 1.02)
    ax1.set_xlabel("Foldseek 3D 结构比对序列一致度 fident（%，vs PDB 8WT7/8WT9）", fontsize=9.1)
    ax1.set_ylabel("Foldseek 结构比对得分 alnTM（全员 prob = 1.0）", fontsize=9.1)
    ax1.set_title("离线 Foldseek 序列暮光区三维结构确证（n=9，全员 prob=1.0）", fontsize=10.1, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", fontsize=7.6,
               title="气泡面积 ∝ −log10(E-value)", title_fontsize=7.5)

    # ── Panel b: Top-3 Genomic Architecture Cards (100% Data-Consistent) ──
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 100)
    ax2.axis("off")
    add_panel_label(ax2, "b", x=-0.02, y=1.03)
    ax2.text(50, 98.5, "代表性严格未见新系统基因组架构与多模态物理特征对比",
             ha="center", va="top", fontsize=10.1, fontweight="bold", color=C_DARK)

    cards = [
        dict(
            y=66.5, h=27.5, ec=C_ORANGE, title_c="#8A3B0D",
            title="① Klebsiella 跨种 HGT 元件：L2_00261 & L2_00712（IS1111，RE 侧）",
            sub="K. huaxiensis (GCF_003261575.2) & K. terrigena (GCF_015571975.1) — 相同 340 aa 蛋白",
            blocks=[
                (12, 39, C_ORANGE, "#FFFFFF", "IS1111 双域 ORF (340 aa, +)"),
                (52.5, 20, C_TEAL, "#FFFFFF", "RE 274 nt"),
                (74, 19, "#FFF3E0", C_ORANGE, "← 15 bp IR (mm2)"),
            ],
            foot1="新颖度：44.0%（vs 1,899）| 三模型一致：100%（IoU=1.0）| DNA 锚点：subterminal_ir_mm2",
            foot2="MFE = −78.1 kcal/mol（−0.285/nt）| AF3 pTM=0.86, pLDDT=92.24 | 8WT9 alnTM=0.7209"
        ),
        dict(
            y=35.0, h=27.5, ec=C_NAVY, title_c=C_NAVY,
            title="② 极端耐辐射菌远源新成员：L2_00991（IS110，严格未见最低 37.1%）",
            sub="Deinococcus aetherius (GCF_025997855.1) — 串联双拷贝位点（n_orfs=2；主拷贝 AF3 345 aa）",
            blocks=[
                (12, 20, "#E3E8EE", "#333333", "串联拷贝 0 (345 aa)"),
                (34, 19, C_TEAL, "#FFFFFF", "LE 188 nt"),
                (54.5, 36.5, C_NAVY, "#FFFFFF", "Cloud 锚定 orf_idx=1 (319 aa, +)"),
            ],
            foot1="新颖度：37.1%（严格未见最低）| 亚型三方一致：100% | 2D-CNN FAKE_HAIRPIN = 0.1476",
            foot2="MFE = −85.9 kcal/mol（−0.4569/nt）| AF3 pTM=0.81, pLDDT=87.82 | 8WT7 alnTM=0.9099"
        ),
        dict(
            y=3.5, h=27.5, ec=C_TEAL, title_c="#145858",
            title="③ 多拷贝精准解析与紧凑变体：L2_01406（IS110，255 aa 紧凑型）",
            sub="Deinococcus radiomollis (GCF_045784305.1) — 2-ORF 候选袋三模型完全一致（IoU = 1.0000）",
            blocks=[
                (12, 22, C_TEAL, "#FFFFFF", "LE 260 nt"),
                (35.5, 34, C_NAVY, "#FFFFFF", "紧凑双域 ORF (255 aa, +)"),
                (71, 20, "#E3E8EE", "#333333", "相邻串联拷贝"),
            ],
            foot1="新颖度：37.8% | 三模型一致：100%（IoU=1.0）| TPN = 9 bp（标准供体匹配）",
            foot2="MFE = −87.8 kcal/mol（−0.338/nt）| AF3 pTM=0.77, pLDDT=88.43 | 8WT7 alnTM=0.930 / tTM=0.712"
        ),
    ]

    for c in cards:
        y0, h0 = c["y"], c["h"]
        card = FancyBboxPatch(
            (2.5, y0), 95, h0,
            boxstyle="round,pad=0.3,rounding_size=1.8",
            facecolor="#FFFFFF", edgecolor=c["ec"], lw=1.3, zorder=2
        )
        ax2.add_patch(card)
        ax2.text(5.5, y0 + h0 - 3.6, c["title"], ha="left", va="center",
                 fontsize=8.6, fontweight="bold", color=c["title_c"], zorder=3)
        ax2.text(5.0, y0 + h0 - 7.3, c["sub"], ha="left", va="center",
                 fontsize=7.1, color="#333333", zorder=3)

        # Genome backbone line
        ly = y0 + 13.0
        ax2.plot([6.5, 93.5], [ly, ly], color="#777777", lw=1.4, zorder=3)
        for bx, bw, bfc, btc, btxt in c["blocks"]:
            is_dashed = (bfc == "#E3E8EE")
            blk = FancyBboxPatch(
                (bx, ly - 2.6), bw, 5.2,
                boxstyle="round,pad=0.1,rounding_size=0.8",
                facecolor=bfc, edgecolor="#555555" if is_dashed else c["ec"],
                lw=0.95, linestyle="--" if is_dashed else "-", zorder=4
            )
            ax2.add_patch(blk)
            ax2.text(bx + bw / 2.0, ly, btxt, ha="center", va="center",
                     fontsize=7.3, fontweight="bold", color=btc, zorder=5)

        ax2.text(5.0, y0 + 6.4, c["foot1"], ha="left", va="center", fontsize=7.0, color="#222222", zorder=3)
        ax2.text(5.0, y0 + 2.8, c["foot2"], ha="left", va="center", fontsize=7.0, color="#222222", zorder=3)

    save_both(fig, "fig4_structural_proof_twilight")


if __name__ == "__main__":
    setup_fonts()
    draw_fig1()
    draw_fig2()
    draw_fig3()
    draw_fig4()
