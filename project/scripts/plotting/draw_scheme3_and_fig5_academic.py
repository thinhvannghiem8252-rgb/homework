#!/usr/bin/env python3
"""
IS-RNA-Scout — 学术论文规范版 Scheme 3（黑白灰）与 Fig 5（463 位点 Agentic 帕累托）重绘脚本
直接读取 agentic_ablation_summary.json 真值，消除口语化措辞（如“治愈”“甜点区”），
统一为期刊论文级排版，输出 300 DPI PNG 与矢量 PDF。
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib import font_manager

RESULTS_DIR = "/working_dir/c_18b694307e64f4d7/final_audit_unpack/project/results"
OUT_DIR = "/working_dir/c_18b694307e64f4d7/artifacts/file_generation/ttl=63d/output/academic_paper_final_pack/project/figures"
os.makedirs(OUT_DIR, exist_ok=True)

C_NAVY = "#24476E"
C_TEAL = "#1F7A7A"
C_BLUE = "#4A81B5"
C_ORANGE = "#C85A17"
C_RED = "#B5302A"
C_PURPLE = "#6A4C93"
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


def save_both(fig, stem):
    png = os.path.join(OUT_DIR, f"{stem}.png")
    pdf = os.path.join(OUT_DIR, f"{stem}.pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.14, facecolor="#FFFFFF")
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.14, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved: {stem}.png/.pdf")


def draw_bw_box(ax, x, y, w, h, title, lines, fc="#FFFFFF", ec="#222222", lw=1.25,
                title_size=8.9, body_size=7.4, radius=0.55, zorder=3):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.12,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder
    )
    ax.add_patch(box)
    cx = x + w / 2.0
    title_y = y + h - 1.45
    ax.text(cx, title_y, title, ha="center", va="center",
            fontsize=title_size, fontweight="bold", color="#111111", zorder=zorder + 1)
    if lines:
        div_y = title_y - 1.0
        ax.plot([x + 0.8, x + w - 0.8], [div_y, div_y], color="#C4C4C4", lw=0.75, zorder=zorder + 1)
        avail = (div_y - 0.65) - (y + 0.65)
        mid = (div_y + y) / 2.0
        n = len(lines)
        if n == 1:
            ys = [mid]
        else:
            gap = min(2.2, avail / (n - 0.2))
            ys = [mid + (n - 1) / 2.0 * gap - i * gap for i in range(n)]
        for ly, txt in zip(ys, lines):
            ax.text(cx, ly, txt, ha="center", va="center", fontsize=body_size, color="#262626", zorder=zorder + 1)


def arrow(ax, x1, y1, x2, y2, color="#1A1A1A", lw=1.4, ls="-", zorder=4):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_length=0.52,head_width=0.28",
                        color=color, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0, mutation_scale=11),
        zorder=zorder
    )


# =============================================================================
# 1. Scheme 3: Monochrome Academic Chinese (Test-Time Scaling & Routing)
# =============================================================================
def draw_scheme3():
    fig, ax = plt.subplots(figsize=(15.2, 8.6), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    ax.text(50, 54.0, "测试时扩展范式对比（PVS-BoN vs 三角色辩论）与双脑路由护栏重构原理",
            ha="center", va="center", fontsize=13.4, fontweight="bold", color="#000000")

    cols = [
        (2.0, 30.0, "A. 并行物理验证打分（PVS-BoN-3/5，优选范式）"),
        (35.0, 30.0, "B. 序贯三角色自由辩论（保守弃权坍缩）"),
        (68.0, 30.0, "C. 路由负向升级诊断与预算护栏重构"),
    ]
    for cx, cw, title in cols:
        ax.text(cx + cw / 2.0, 50.8, title, ha="center", va="center",
                fontsize=9.4, fontweight="bold", color="#111111")
        ax.add_patch(FancyBboxPatch((cx, 2.0), cw, 47.4, boxstyle="round,pad=0.15,rounding_size=0.8",
                                    facecolor="#FAFAFA", edgecolor="#666666", lw=1.0,
                                    linestyle=(0, (4, 3)), zorder=1))

    # Column A
    draw_bw_box(ax, 3.6, 40.4, 26.8, 7.6, "K 路独立并行采样（T = 0.6）",
                ["候选轨迹 Sample 1 | Sample 2 | ... | Sample K",
                 "Layer 3 上于 K = 3 达到精度饱和"], fc="#FFFFFF")
    arrow(ax, 17.0, 40.4, 17.0, 38.4)
    draw_bw_box(ax, 3.6, 28.4, 26.8, 9.8, "确定性符号过滤（verifier.py）",
                ["严格校验 JSON Schema 与 0-based 切片一致性",
                 "强制核验 100–450 nt 长度与 LE/RE 侧翼极性",
                 "ViennaRNA 二级结构（配对率 ≥0.45，茎 ≥4）"], fc="#F2F2F2", ec="#111111", lw=1.35)
    arrow(ax, 17.0, 28.4, 17.0, 26.4)
    draw_bw_box(ax, 3.6, 12.6, 26.8, 13.6, "无标签连续物理验证得分（PVS）",
                ["PVS(s) = reward + 0.65·ln P_bayes",
                 "+ (1 − P_fake) + 0.35·P_sub + 0.15·min(TPN/16, 1.5)",
                 "+ 0.20·min(|MFE/nt|, 0.5) + 坐标锚定与极性加权",
                 "+ 0.30·vote_frac（多路自洽，零测试集标签泄露）"], fc="#FFFFFF")
    arrow(ax, 17.0, 12.6, 17.0, 10.6)
    draw_bw_box(ax, 3.6, 3.4, 26.8, 7.0, "实证结论：显著占优",
                ["L3 Macro-F1 = 0.8429（Mean IoU = 0.554）",
                 "较辩论提升 +0.117（p=0.0072），较 NoLLM +0.094"], fc="#E8E8E8", ec="#000000", lw=1.5)

    # Column B
    draw_bw_box(ax, 36.6, 40.4, 26.8, 7.6, "角色 1：初始提案者（Proposer）",
                ["基于多模态证据生成初始亚型与 RNA 边界",
                 "单次调用约 1 次云端推理"], fc="#FFFFFF")
    arrow(ax, 50.0, 40.4, 50.0, 38.4)
    draw_bw_box(ax, 36.6, 28.8, 26.8, 9.4, "角色 2：自由文本质疑者（Skeptic）",
                ["针对缺失空位、弱 IR 等噪声特征提出自由文本质疑",
                 "在野生 OOD 噪声下引入强烈过度怀疑偏置"], fc="#F2F2F2")
    arrow(ax, 50.0, 28.8, 50.0, 26.8)
    draw_bw_box(ax, 36.6, 17.2, 26.8, 9.4, "角色 3：最终仲裁者（Final Judge）",
                ["综合正反两方自由文本论述作出最终裁决",
                 "面对无物理量化锚点的质疑倾向保守弃权为 NEGATIVE"], fc="#FFFFFF")
    arrow(ax, 50.0, 17.2, 50.0, 15.2)
    draw_bw_box(ax, 36.6, 3.4, 26.8, 11.6, "实证结论：保守弃权坍缩",
                ["推理开销更高（均值 ~3.3 次 > BoN-3）",
                 "L3 Macro-F1 跌至 0.7259，L3b IoU 跌至 0.3643",
                 "IS1111 呈非对称坍缩（F1 = 0.571）",
                 "启示：科学推理中连续物理打分显著优于自由辩论"], fc="#E8E8E8", ec="#111111", lw=1.4)

    # Column C
    draw_bw_box(ax, 69.6, 29.0, 26.8, 19.0, "早期双脑负向升级缺陷诊断（v6.1）",
                ["旧触发条件：H ≥ 0.85 或 KL ≥ 1.75",
                 "旧目标路由：无校验单路云端 N = 1",
                 "L3b 过度升级率达 50%（15/30）",
                 "无校验云端覆盖 8 例本地正确预测致 IoU 归零",
                 "导致显著负向升级：ΔF1 = −0.1403（p = 0.0164）"], fc="#FFFFFF", ec="#444444", lw=1.25)
    arrow(ax, 83.0, 29.0, 83.0, 25.4, lw=1.5, ls=(0, (3, 2)))
    ax.text(83.0, 27.2, "诊断 → 护栏与预算路由重构", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color="#111111",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="#222222", lw=0.9), zorder=6)

    draw_bw_box(ax, 69.6, 3.4, 26.8, 21.8, "生产级护栏路由与预算分位数控制（v7.1+）",
                ["1. 快速路径（NoLLM / 7B）优先处理低不确定度位点",
                 "2. 严格按校验失败、多拷贝与不确定度分位数分级路由",
                 "3. 慢轨强制采用 PVS-BoN3 或 6 工具 Guarded ReAct",
                 "4. Phase 3 342 野生位点实测：",
                 "   将 72.2% 升级漂移控回 20%–30%（降载 3.6×）",
                 "   捕获 98.3%–100% 故障，通过率达 96.49%"], fc="#E8E8E8", ec="#000000", lw=1.5)

    save_both(fig, "scheme3_pvs_bon_vs_debate_and_dualbrain")


# =============================================================================
# 2. Fig 5: 463-Locus Guarded ReAct Pareto & Memory Audit (Academic Polish)
# =============================================================================
def draw_fig5():
    with open(os.path.join(RESULTS_DIR, "agentic_ablation_summary.json"), encoding="utf-8") as f:
        data = json.load(f)["datasets"]

    l3 = data["layer3_50"]
    v60 = data["val60_oos_41"]
    p3 = data["phase3_strict_unseen_342"]

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle("IS-RNA-Scout Guarded ReAct 全量 463 位点端到端预算帕累托与智能体行为实证",
                 fontsize=13.2, fontweight="bold", color=C_DARK, y=0.99)

    def style_ax(ax, grid="both"):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis=grid, linestyle="--", lw=0.6, color="#D8DDE3", alpha=0.85, zorder=0)
        ax.set_axisbelow(True)

    # ── Panel a: L3 & val_60 Hybrid Macro-F1 vs Slow-Track Budget ────────
    ax = axes[0]
    style_ax(ax, "both")
    ax.text(-0.11, 1.05, "a", transform=ax.transAxes, fontsize=12.5, fontweight="bold", color=C_DARK)

    l3_x = [p["actual_escalation_ratio"] * 100 for p in l3["budget_pareto_strict"]]
    l3_y = [p["hybrid_metrics"]["macro_f1_3class"] for p in l3["budget_pareto_strict"]]
    v60_x = [p["actual_escalation_ratio"] * 100 for p in v60["budget_pareto_strict"]]
    v60_y = [p["hybrid_metrics"]["macro_f1_3class"] for p in v60["budget_pareto_strict"]]

    ax.plot(l3_x, l3_y, "-o", color=C_NAVY, lw=2.0, ms=6.0, label="Layer 3 (n=50, Dev) 混合 Macro-F1", zorder=4)
    ax.plot(v60_x, v60_y, "-s", color=C_TEAL, lw=2.0, ms=5.8, label="val_60 (n=41, 严格 OOS) 混合 Macro-F1", zorder=4)
    ax.axhline(0.7400, color=C_ORANGE, linestyle="--", lw=1.35, label="v7.1 Full CF-BoN3 val_60 基线 (0.7400)", zorder=2)

    ax.annotate(
        "30% 预算即达峰值\nL3 F1 = 0.9333",
        xy=(l3_x[3], l3_y[3]), xytext=(36, 0.965),
        ha="left", va="center", fontsize=7.9, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor=C_NAVY, lw=0.85, alpha=0.95),
        arrowprops=dict(arrowstyle="-|>", color=C_NAVY, lw=1.1)
    )
    ax.annotate(
        "val_60 50% 预算达峰值\n0.8647 (+0.1247 vs CF-BoN3)",
        xy=(v60_x[4], v60_y[4]), xytext=(52, 0.785),
        ha="center", va="center", fontsize=7.7, fontweight="bold", color="#145858",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#FFFFFF", edgecolor=C_TEAL, lw=0.85, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=1.1)
    )

    ax.set_xlim(-4, 105)
    ax.set_ylim(0.60, 1.03)
    ax.set_xlabel("慢轨 Guarded ReAct 实际升级预算（%）", fontsize=9.1)
    ax.set_ylabel("端到端混合系统 Macro-F1（3 分类）", fontsize=9.1)
    ax.set_title("有标注基准：端到端 F1 预算帕累托前沿", fontsize=10.0, fontweight="bold", pad=10)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", fontsize=7.5)

    # ── Panel b: Phase 3 Wild Unseen Pool (n=342) Drift Suppression ──────
    ax = axes[1]
    style_ax(ax, "both")
    ax.text(-0.11, 1.05, "b", transform=ax.transAxes, fontsize=12.5, fontweight="bold", color=C_DARK)

    p3_x = [p["actual_escalation_ratio"] * 100 for p in p3["budget_pareto_strict"]]
    p3_pass = [p["hybrid_metrics"]["verifier_pass_rate"] * 100 for p in p3["budget_pareto_strict"]]
    p3_cap = [p["verifier_fail_capture_rate"] * 100 for p in p3["budget_pareto_strict"]]

    ax.axvspan(18, 32, color="#EBF3FA", alpha=0.8, label="帕累托最优预算区间（20%–30%）", zorder=0)
    ax.axvline(72.22, color=C_RED, linestyle=":", lw=1.6, label="旧固定阈值升级漂移（72.2%）", zorder=2)
    ax.plot(p3_x, p3_pass, "-o", color=C_NAVY, lw=2.0, ms=6.0, label="野生 342 位点物理校验通过率（%）", zorder=4)
    ax.plot(p3_x, p3_cap, "--^", color=C_TEAL, lw=1.6, ms=5.5, label="NoLLM 失败位点捕获率（60 例，%）", zorder=3)

    ax.annotate(
        "30% 预算峰值：96.49%\n（高于 100% 全慢轨 95.91%）",
        xy=(p3_x[3], p3_pass[3]), xytext=(38, 86.0),
        ha="left", va="center", fontsize=7.7, fontweight="bold", color="#145858",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor=C_TEAL, lw=0.85, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=1.1)
    )
    ax.annotate(
        "20% 预算：96.20%\n捕获 98.3% 故障（3.6× 降载）",
        xy=(p3_x[2], p3_pass[2]), xytext=(30, 74.5),
        ha="left", va="center", fontsize=7.7, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor=C_NAVY, lw=0.85, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>", color=C_NAVY, lw=1.1)
    )

    ax.set_xlim(-4, 105)
    ax.set_ylim(50, 105)
    ax.set_xlabel("BudgetAwareRouter 实际升级预算（%）", fontsize=9.1)
    ax.set_ylabel("校验通过率 / 故障捕获率（%）", fontsize=9.1)
    ax.set_title("Phase 3 野生未见池（n=342）：抑制 72.2% 升级漂移", fontsize=10.0, fontweight="bold", pad=10)
    ax.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", fontsize=7.3)

    # ── Panel c: Tool-Use Breakdown & Episodic Memory Safety Audit ───────
    ax = axes[2]
    style_ax(ax, "x")
    ax.text(-0.11, 1.05, "c", transform=ax.transAxes, fontsize=12.5, fontweight="bold", color=C_DARK)

    # Aggregate across all 4 datasets in agentic_ablation_summary.json
    tool_totals = {}
    tot_n, tot_pass, tot_turns_sum = 0, 0, 0.0
    for ds_key, ds_val in data.items():
        kpi = ds_val["trajectory_kpi"]
        tot_n += kpi["n_total"]
        tot_pass += kpi["verifier_pass_count"]
        tot_turns_sum += kpi["mean_turns"] * kpi["n_total"]
        for tk, tv in kpi["tool_use_breakdown"].items():
            tool_totals[tk] = tool_totals.get(tk, 0) + tv

    tool_items = [
        ("离线 Foldseek 3D 检索", tool_totals.get("query_structure_foldseek", 0), C_PURPLE),
        ("湿实验重编程卡片", tool_totals.get("design_wetlab_reprogramming", 0), C_ORANGE),
        ("局部束搜索重折", tool_totals.get("beam_search_boundary", 0), C_BLUE),
        ("实时切片折叠核验", tool_totals.get("inspect_sequence_and_fold", 0), C_TEAL),
        ("双侧反事实对比", tool_totals.get("run_counterfactual_check", 0), C_NAVY),
    ]
    y3 = np.arange(len(tool_items))
    vals3 = [v for _, v, _ in tool_items]
    cols3 = [c for _, _, c in tool_items]
    ax.barh(y3, vals3, height=0.58, color=cols3, zorder=3)
    for yi, v in zip(y3, vals3):
        ax.text(v + 6, yi, str(v), va="center", ha="left", fontsize=8.5, fontweight="bold", color="#222222")

    p3_kpi = p3["trajectory_kpi"]
    mean_turns_all = tot_turns_sum / tot_n
    ax.text(
        0.97, 0.08,
        f"全量 {tot_n} 位点 KPI（均值 {mean_turns_all:.2f} 轮）\n"
        f"• 物理校验总通过：{tot_pass}/{tot_n}（{tot_pass/tot_n*100:.2f}%）\n"
        f"• 野生 60 故障挽回：48/60（80.0%）\n"
        f"• 记忆 0 轮复用：{p3_kpi['episodic_memory_hit_count']} 例（野生 {p3_kpi['episodic_memory_hit_rate']*100:.1f}%）\n"
        f"• 侧翼退化拦截：{p3_kpi['paralog_flank_degraded_count']} 例转慢轨复核\n"
        f"• 条件数值幻觉率：0.00%（零自由坐标）",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.6, color="#1A2B3C",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F5F8FC", edgecolor=C_NAVY, lw=0.9)
    )
    ax.set_yticks(y3)
    ax.set_yticklabels([t[0] for t in tool_items], fontsize=8.4)
    ax.set_xlim(0, 355)
    ax.set_xlabel("Guarded ReAct 自主调用次数（全量 463 位点）", fontsize=9.1)
    ax.set_title("工具调用频次分布与情景记忆安全审计", fontsize=10.0, fontweight="bold", pad=10)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save_both(fig, "fig5_agentic_pareto_and_memory")


if __name__ == "__main__":
    setup_fonts()
    draw_scheme3()
    draw_fig5()
