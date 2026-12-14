#!/usr/bin/env python3
"""
重绘图 4（原 fig6_v7_4_1_scaling_and_offline_agent）：
IS-RNA-Scout v7.4.1 测试时扩展定律、离线 7B 门控晋级、离线多轮工具调用与对抗重折审计。

修复细节：
1. Panel a：消除 K=1 处 0.865 与深蓝折线的重叠、分离 K=2 处 0.914 与 0.9333 标注、补全 Phase 3 60-fail 关键节点标签；
2. Panel b：学术化标题（去除“全线刷新纪录”等口语），微调 Layer 3b 双 0.865 标签水平间距；
3. Panel c：学术化标题（去除“首次实现”），规范注释框与零截断修复箭头；
4. Panel d：学术化标题与注释框（去除“揭露”“铁证”等新闻口吻），高对比度白底半透明框防阴影条纹干扰；
5. 全图无内嵌“图 4 / 图 6”前缀，仅保留子图标签 a/b/c/d，输出 300 DPI PNG + 矢量 PDF。
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

import os
from matplotlib import font_manager
for _fp in [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
]:
    if os.path.exists(_fp):
        font_manager.fontManager.addfont(_fp)
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(colors="#1E293B", labelsize=9.2)
    ax.grid(axis="y", linestyle="--", linewidth=0.55, color="#CBD5E1", alpha=0.75, zorder=0)


def main() -> None:
    out_dir = Path(__file__).resolve().parents[2] / "project" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 10.6), dpi=300)
    fig.patch.set_facecolor("white")

    # 学术克制色板（Nature / Cell 风格）
    C_NAVY = "#1E3A5F"
    C_TEAL = "#1B7A6E"
    C_STEEL = "#4A78A8"
    C_AMBER = "#C85A17"
    C_SLATE = "#64748B"
    C_RED = "#B23A3A"
    C_LIGHT_SLATE = "#CBD5E1"

    # =========================================================================
    # Panel a: Stage 1 Test-Time Scaling Law & Verifier Proxy Gap
    # =========================================================================
    ax = axes[0, 0]
    style_axes(ax)
    ks = np.array([0, 1, 2, 3])
    k_labels = ["K=1", "K=2", "K=4", "K=8"]

    oracle_pass = np.array([0.8646, 0.9144, 0.9466, 0.9669])
    p3_repair = np.array([0.8333, 0.9167, 0.9833, 1.0000])
    l3_f1 = np.array([0.8885, 0.9333, 0.9111, 0.9107])
    overall_f1 = np.array([0.8951, 0.9044, 0.8875, 0.8692])

    ax.plot(ks, oracle_pass, "-o", color=C_NAVY, lw=2.2, ms=6.2, label="Overall Oracle pass@K (n=181)", zorder=4)
    ax.plot(ks, p3_repair, "-s", color=C_TEAL, lw=2.1, ms=5.8, label="Phase 3 野生 60-fail 修复率 (n=60)", zorder=4)
    ax.plot(ks, l3_f1, "--^", color=C_STEEL, lw=1.8, ms=5.8, label="Layer 3 PVS-BoN F1（K=2 峰值 0.9333）", zorder=3)
    ax.plot(ks, overall_f1, "-D", color=C_AMBER, lw=2.2, ms=5.8, label="Overall PVS-BoN Macro-F1（Goodhart 拐点）", zorder=5)

    # 零重叠精确数据标签
    ax.annotate("86.5%", (0, oracle_pass[0]), xytext=(8, -11), textcoords="offset points",
                fontsize=8.3, color=C_NAVY, fontweight="bold")
    ax.annotate("94.7%", (2, oracle_pass[2]), xytext=(-12, -13), textcoords="offset points",
                fontsize=8.3, color=C_NAVY, fontweight="bold")
    ax.annotate("96.7%", (3, oracle_pass[3]), xytext=(-18, -13), textcoords="offset points",
                fontsize=8.3, color=C_NAVY, fontweight="bold")

    ax.annotate("83.3%", (0, p3_repair[0]), xytext=(11, -2), textcoords="offset points",
                fontsize=8.3, color=C_TEAL, fontweight="bold")
    ax.annotate("98.3%", (2, p3_repair[2]), xytext=(-14, 7), textcoords="offset points",
                fontsize=8.3, color=C_TEAL, fontweight="bold")
    ax.annotate("100.0%", (3, p3_repair[3]), xytext=(-26, 7), textcoords="offset points",
                fontsize=8.4, color=C_TEAL, fontweight="bold")

    ax.annotate("0.933", (1, l3_f1[1]), xytext=(-14, 7), textcoords="offset points",
                fontsize=8.3, color=C_STEEL, fontweight="bold")

    ax.annotate("0.895", (0, overall_f1[0]), xytext=(-8, 8), textcoords="offset points",
                fontsize=8.3, color=C_AMBER, fontweight="bold")
    ax.annotate("0.904", (1, overall_f1[1]), xytext=(-14, -15), textcoords="offset points",
                fontsize=8.3, color=C_AMBER, fontweight="bold")
    ax.annotate("0.888", (2, overall_f1[2]), xytext=(-14, -14), textcoords="offset points",
                fontsize=8.3, color=C_AMBER)
    ax.annotate("0.869", (3, overall_f1[3]), xytext=(-18, 8), textcoords="offset points",
                fontsize=8.3, color=C_AMBER, fontweight="bold")

    # Goodhart / Verifier Proxy Gap 标注框（清晰无遮挡）
    ax.annotate(
        "代理奖励过拟合间隙（Verifier Proxy Gap）\nK=2→8：Oracle +5.25 pp vs. PVS-BoN -3.52 pp",
        xy=(3, overall_f1[3] - 0.003),
        xytext=(1.68, 0.788),
        fontsize=8.0,
        color=C_RED,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#FFF5F5", edgecolor=C_RED, lw=0.95),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.1, connectionstyle="arc3,rad=0.12"),
        zorder=6,
    )

    ax.set_xticks(ks)
    ax.set_xticklabels(k_labels, fontsize=9.5)
    ax.set_ylim(0.76, 1.055)
    ax.set_ylabel("指标得分 / 校验修复率", fontsize=10, fontweight="bold", color="#0F172A")
    ax.set_title("Stage 1 测试时扩展定律与代理分过拟合拐点（1,533 任务，0 失败）",
                 fontsize=10.8, fontweight="bold", pad=10, color="#0F172A")
    ax.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.96)
    ax.text(-0.08, 1.07, "a", transform=ax.transAxes, fontsize=13.5, fontweight="bold", color="#0F172A")

    # =========================================================================
    # Panel b: 离线 4-bit 7B 四代演进与 v7.4.1 基准性能对比
    # =========================================================================
    ax = axes[0, 1]
    style_axes(ax)
    metrics = [
        "Layer 3\n(n=50)\nMacro-F1",
        "Layer 3\n(n=50)\nMean IoU",
        "Layer 3b\n(n=30)\nMacro-F1",
        "Layer 3b\n(n=30)\nMean IoU",
        "val_60 OOS\n(n=41)\nMacro-F1",
    ]
    v71 = [0.9111, 0.6665, 0.8647, 0.6091, np.nan]
    v73 = [0.8443, 0.5698, 0.8653, 0.6422, 0.8917]
    v741 = [0.9352, 0.7168, 0.9327, 0.6780, 0.9398]

    x = np.arange(len(metrics))
    w = 0.255

    b1 = ax.bar(x - w, [v if not np.isnan(v) else 0 for v in v71], w,
                color=C_SLATE, edgecolor="#1E293B", lw=0.65, label="Scout-7B-Base（早期冻结基线，含截断）", zorder=3)
    b2 = ax.bar(x, v73, w,
                color=C_STEEL, edgecolor="#1E293B", lw=0.65, label="Scout-7B-SkewedDPO（零截断，偏斜 DPO）", zorder=3)
    b3 = ax.bar(x + w, v741, w,
                color=C_TEAL, edgecolor="#1E293B", lw=0.65, label="IS-RNA-Scout-7B（最终版：四重 0 + 1:1 DPO）", zorder=3)

    # 隐藏 val_60 上 v7.1 的柱体并加规范说明
    b1[-1].set_visible(False)
    ax.text(x[-1] - w, 0.525, "同源\n排除", ha="center", va="bottom", fontsize=7.8, color="#64748B", style="italic")

    for idx in range(len(metrics)):
        if not np.isnan(v71[idx]):
            dx = -0.025 if idx == 2 else 0.0
            ax.text(x[idx] - w + dx, v71[idx] + 0.008, f"{v71[idx]:.3f}",
                    ha="center", va="bottom", fontsize=7.6, color="#475569")
        dx2 = 0.025 if idx == 2 else 0.0
        ax.text(x[idx] + dx2, v73[idx] + 0.008, f"{v73[idx]:.3f}",
                ha="center", va="bottom", fontsize=7.6, color="#1E3A5F")
        ax.text(x[idx] + w, v741[idx] + 0.008, f"{v741[idx]:.3f}",
                ha="center", va="bottom", fontsize=8.0, color="#0F4C45", fontweight="bold")

    ax.text(
        0.98, 0.96,
        "A/B 晋级门控：6/6 全项通过\nHard Neg FPR = 0.00% | 幻觉率 = 0.00%\n（Compact 消融 val_60 OOS 参照：0.9190）",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.0, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F8FAFC", edgecolor="#64748B", lw=0.85),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=8.7)
    ax.set_ylim(0.50, 1.15)
    ax.set_ylabel("评估指标得分（0% 云端 API）", fontsize=10, fontweight="bold", color="#0F172A")
    ax.set_title("离线 4-bit 7B 关键机制消融与 IS-RNA-Scout-7B 对比（单卡 16 GB）",
                 fontsize=10.8, fontweight="bold", pad=10, color="#0F172A")
    ax.legend(loc="upper left", fontsize=7.9, frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.96)
    ax.text(-0.08, 1.07, "b", transform=ax.transAxes, fontsize=13.5, fontweight="bold", color="#0F172A")

    # =========================================================================
    # Panel c: 离线多轮 ReAct 工具调用（0% API）压缩修复前后性能对比
    # =========================================================================
    ax = axes[1, 0]
    style_axes(ax)
    c_labels = [
        "L3 Macro-F1\n(压缩前截断)",
        "L3 Macro-F1\n(零截断压缩)",
        "L3 Mean IoU\n(Offline-ReAct)",
        "L3b Macro-F1\n(Offline-ReAct)",
        "val_60 OOS F1\n(Offline-ReAct)",
    ]
    c_vals = [0.1905, 0.8079, 0.5702, 0.6635, 0.8301]
    c_colors = [C_LIGHT_SLATE, C_NAVY, C_STEEL, C_TEAL, C_AMBER]
    cx = np.arange(len(c_labels))

    bars = ax.bar(cx, c_vals, width=0.56, color=c_colors, edgecolor="#1E293B", lw=0.85, zorder=3)
    bars[0].set_hatch("///")
    bars[0].set_edgecolor("#475569")

    for i, val in enumerate(c_vals):
        ax.text(cx[i], val + 0.02, f"{val:.4f}", ha="center", va="bottom",
                fontsize=8.6, fontweight="bold" if i in (1, 4) else "normal", color="#0F172A")

    ax.annotate(
        "+61.74 pp F1\n（第 2–4 轮 SFT 留存率\n2.7% → 98.8%）",
        xy=(0.82, 0.805),
        xytext=(-0.38, 0.54),
        fontsize=8.1,
        color=C_RED,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF5F5", edgecolor=C_RED, lw=0.95),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2),
        zorder=5,
    )

    ax.text(
        0.98, 0.97,
        "纯离线自主工具调用总计：265 次（0% API）\n"
        "• run_counterfactual_check：86 次\n"
        "• beam_search_boundary：86 次\n"
        "• inspect_sequence_and_fold：86 次\n"
        "• query_structure_foldseek：7 次\n"
        "纯离线校验自修复：5 例 | FPR = 0% | 幻觉率 = 0%",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.9, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#64748B", lw=0.85),
    )

    ax.set_xticks(cx)
    ax.set_xticklabels(c_labels, fontsize=8.7)
    ax.set_ylim(0.0, 1.24)
    ax.set_ylabel("离线多轮 ReAct 得分（0% API）", fontsize=10, fontweight="bold", color="#0F172A")
    ax.set_title("离线多轮 ReAct 工具调用（0% API）压缩修复前后性能对比",
                 fontsize=10.8, fontweight="bold", pad=10, color="#0F172A")
    ax.text(-0.08, 1.07, "c", transform=ax.transAxes, fontsize=13.5, fontweight="bold", color="#0F172A")

    # =========================================================================
    # Panel d: Stage 4 严格样本外二核苷酸保频洗牌重折对抗评估
    # =========================================================================
    ax = axes[1, 1]
    style_axes(ax)
    systems = [
        "IS-RNA-Scout (NoLLM)\n（0% API 确定性快轨）",
        "IS-RNA-Scout-7B\n（0% API 离线精判）",
        "Cloud Guarded ReAct\n（云端 4 轮多工具）",
    ]
    pos_rate = [1.00, 0.98, 0.95]
    decoy_fpr = [1.00, 1.00, 0.96]
    dx = np.arange(len(systems))
    dw = 0.33

    ax.bar(dx - dw / 2, pos_rate, dw, color=C_TEAL, edgecolor="#1E293B", lw=0.8,
           label="原阳性检出率（100 例样本外真阳性，越高越好）", zorder=3)
    d_bars = ax.bar(dx + dw / 2, decoy_fpr, dw, color=C_RED, edgecolor="#1E293B", lw=0.8, hatch="///",
                    label="保频洗牌诱饵假阳率 FPR（100 例实折诱饵，越低越好）", zorder=3)

    for i in range(len(systems)):
        ax.text(dx[i] - dw / 2, pos_rate[i] + 0.018, f"{int(pos_rate[i]*100)}%",
                ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_TEAL)
        ax.text(dx[i] + dw / 2, decoy_fpr[i] + 0.018, f"{int(decoy_fpr[i]*100)}%",
                ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_RED)

    ax.text(
        0.50, 0.25,
        "对抗审计结论（完整双域 ORF + 450 bp 二核苷酸保频洗牌实折）：\n"
        "• 蛋白先验（ESM-2 P ≥ 0.99）主导后验，且保频洗牌 DNA 仍可形成低 MFE 局部茎环；\n"
        "• 三套系统诱饵 FPR 达 96%–100%，表明单序列折叠不足以证伪完整 ORF 假基因侧翼，\n"
        "  后续需引入跨菌株多序列共进化协变检验（R-scape / Infernal CM）。",
        transform=ax.transAxes, ha="center", va="center", fontsize=7.9, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#475569", lw=1.0, alpha=0.96),
        zorder=6,
    )

    ax.set_xticks(dx)
    ax.set_xticklabels(systems, fontsize=8.9)
    ax.set_ylim(0.0, 1.24)
    ax.set_ylabel("阳性判定比例", fontsize=10, fontweight="bold", color="#0F172A")
    ax.set_title("Stage 4 严格样本外二核苷酸保频洗牌重折对抗评估",
                 fontsize=10.8, fontweight="bold", pad=10, color="#0F172A")
    ax.legend(loc="upper center", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.96)
    ax.text(-0.08, 1.07, "d", transform=ax.transAxes, fontsize=13.5, fontweight="bold", color="#0F172A")

    fig.suptitle(
        "IS-RNA-Scout：测试时扩展定律、离线 7B 机制消融、离线多轮工具调用与对抗重折审计",
        fontsize=13.2, fontweight="bold", color="#0F172A", y=0.985,
    )
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.955], h_pad=2.4, w_pad=2.0)

    png_path = out_dir / "fig6_v7_4_1_scaling_and_offline_agent.png"
    pdf_path = out_dir / "fig6_v7_4_1_scaling_and_offline_agent.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"SAVED: {png_path} & {pdf_path}")


if __name__ == "__main__":
    main()
