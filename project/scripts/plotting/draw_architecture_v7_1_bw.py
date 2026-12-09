#!/usr/bin/env python3
"""
IS-RNA-Scout v7.1 — 黑白灰学术出版级系统架构图 (Monochrome Publication Style)
输出 300 DPI PNG 与矢量 PDF，严格符合学术论文排版规范。
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib import font_manager

OUT_DIR = "/working_dir/c_18b694307e64f4d7/artifacts/file_generation/ttl=63d/output/academic_overhaul_pack/project/figures"
os.makedirs(OUT_DIR, exist_ok=True)


def setup_fonts():
    font_candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ]
    for fp in font_candidates:
        if os.path.exists(fp):
            font_manager.fontManager.addfont(fp)
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42


def draw_box(ax, x, y, w, h, title, lines,
             fc="#FFFFFF", ec="#222222", lw=1.25,
             title_color="#111111", body_color="#262626",
             title_size=9.4, body_size=7.9, radius=0.55, zorder=3):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.12,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder
    )
    ax.add_patch(box)

    cx = x + w / 2.0
    n = len(lines)
    title_y = y + h - 1.45
    ax.text(cx, title_y, title, ha="center", va="center",
            fontsize=title_size, fontweight="bold", color=title_color, zorder=zorder + 1)

    if n > 0:
        div_y = title_y - 1.05
        ax.plot([x + 0.9, x + w - 0.9], [div_y, div_y],
                color="#BFBFBF", lw=0.75, zorder=zorder + 1)

        # Evenly center body lines within [y + 0.8, div_y - 0.8]
        avail = (div_y - 0.8) - (y + 0.8)
        mid = (div_y + y) / 2.0
        if n == 1:
            ys = [mid]
        else:
            # Cap gap so lines don't spread too far apart in tall boxes
            max_gap = 2.65
            gap = min(max_gap, avail / (n - 0.25))
            ys = [mid + (n - 1) / 2.0 * gap - i * gap for i in range(n)]
        for ly, text in zip(ys, lines):
            ax.text(cx, ly, text, ha="center", va="center",
                    fontsize=body_size, color=body_color, zorder=zorder + 1)


def draw_stage_frame(ax, x, y, w, h, header, fc="#FAFAFA", ec="#666666"):
    frame = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.15,rounding_size=0.8",
        facecolor=fc, edgecolor=ec, linewidth=1.0,
        linestyle=(0, (4, 3)), zorder=1
    )
    ax.add_patch(frame)
    ax.text(x + w / 2.0, y + h - 1.15, header,
            ha="center", va="center", fontsize=9.8, fontweight="bold",
            color="#111111", zorder=2)


def draw_pill(ax, x, y, text, fc="#FFFFFF", ec="#222222", tc="#111111", size=7.2, zorder=6):
    ax.text(
        x, y, text, ha="center", va="center",
        fontsize=size, fontweight="bold", color=tc, zorder=zorder,
        bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.35",
                  facecolor=fc, edgecolor=ec, linewidth=0.95)
    )


def arrow(ax, x1, y1, x2, y2, color="#1A1A1A", lw=1.4, ls="-", zorder=4):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.52,head_width=0.28",
            color=color, lw=lw, linestyle=ls,
            shrinkA=0, shrinkB=0, mutation_scale=11
        ),
        zorder=zorder
    )


def poly_arrow(ax, pts, color="#1A1A1A", lw=1.4, ls="-", zorder=4):
    for i in range(len(pts) - 2):
        ax.plot([pts[i][0], pts[i + 1][0]], [pts[i][1], pts[i + 1][1]],
                color=color, lw=lw, linestyle=ls, solid_capstyle="butt", zorder=zorder)
    arrow(ax, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1],
          color=color, lw=lw, ls=ls, zorder=zorder)


def main():
    setup_fonts()
    fig, ax = plt.subplots(figsize=(16.5, 9.0), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 54)
    ax.axis("off")

    # ── Top Title & Subtitle ─────────────────────────────────────────────
    ax.text(50.0, 51.9, "IS-RNA-Scout v7.1 系统架构与神经-符号多模态智能体闭环",
            ha="center", va="center", fontsize=15.0, fontweight="bold", color="#000000")
    ax.text(50.0, 49.6,
            "多模态物理感知  ·  分层贝叶斯后验校准与情景记忆路由  ·  护栏约束反事实决策  ·  离线三维结构同源确证",
            ha="center", va="center", fontsize=9.4, color="#444444")

    # ── Column 0: Input ──────────────────────────────────────────────────
    in_x, in_y, in_w, in_h = 1.6, 17.5, 11.4, 15.0
    draw_box(
        ax, in_x, in_y, in_w, in_h,
        "原核基因组输入",
        ["Multi-Contig FASTA", "NCBI RefSeq 序列", "口径 B 自屏蔽防泄露"],
        fc="#F2F2F2", ec="#1A1A1A", lw=1.4, title_size=9.5, body_size=7.9
    )

    # ── Stage 1: Multimodal Physical Perception ──────────────────────────
    s1_x, s1_y, s1_w, s1_h = 15.6, 4.4, 21.6, 42.6
    draw_stage_frame(ax, s1_x, s1_y, s1_w, s1_h, "阶段一：多模态物理感知（Steps 1–3）")

    bx1, bw1 = s1_x + 1.0, s1_w - 2.0
    draw_box(
        ax, bx1, 33.4, bw1, 10.6,
        "Step 1 · 多拷贝蛋白进化编码",
        ["pyrodigal 多拷贝 ORF 候选袋",
         "pyhmmer 双域检索（PF01548+PF02371）",
         "温度校准 ESM-2 650M LoRA"],
        fc="#FFFFFF", ec="#222222", lw=1.25
    )
    draw_box(
        ax, bx1, 19.6, bw1, 10.8,
        "Step 2 · DNA 边界锚定与条件 IR",
        ["minimap2 空位–占位分解（±24 bp 靶标）",
         "11–15 bp 亚末端倒置重复（0–2 mm）",
         "Phase 0 后置条件门控（保护 IS110）"],
        fc="#FFFFFF", ec="#222222", lw=1.25
    )
    draw_box(
        ax, bx1, 6.0, bw1, 10.6,
        "Step 3 · RNA 二级结构与双环物理",
        ["固定近端边界束搜索 + 1D 空洞 CNN",
         "ViennaRNA 折叠 + 2D BPPM 卷积网络",
         "TPN 供体/靶标配对 + 50× 洗牌 Z"],
        fc="#FFFFFF", ec="#222222", lw=1.25
    )

    # Orthogonal Bus: Input -> Stage 1
    bus0 = 14.3
    ax.plot([in_x + in_w, bus0], [25.0, 25.0], color="#1A1A1A", lw=1.4, zorder=4)
    ax.plot([bus0, bus0], [11.3, 38.7], color="#1A1A1A", lw=1.4, zorder=4)
    arrow(ax, bus0, 38.7, bx1, 38.7)
    arrow(ax, bus0, 25.0, bx1, 25.0)
    arrow(ax, bus0, 11.3, bx1, 11.3)

    # ── Stage 2: Calibration & Memory Routing ────────────────────────────
    s2_x, s2_y, s2_w, s2_h = 39.8, 4.4, 15.8, 42.6
    draw_stage_frame(ax, s2_x, s2_y, s2_w, s2_h, "阶段二：校准融合与记忆路由")

    bx2, bw2 = s2_x + 1.0, s2_w - 2.0
    draw_box(
        ax, bx2, 26.8, bw2, 17.2,
        "Layer 2 分层贝叶斯校准",
        ["样本外锁定（零窥探测试集）",
         "dominant_flank_v7 经验先验",
         "输出：后验 P(y|E) 与熵 H",
         "跨模态 JS 散度与全候选袋"],
        fc="#F4F4F4", ec="#1A1A1A", lw=1.35
    )
    draw_box(
        ax, bx2, 6.0, bw2, 16.4,
        "情景记忆与预算分位数路由",
        ["跨位点记忆：多拷贝去重与反思",
         "自适应预算分位数分级路由",
         "低不确定度 → 确定性快速路径",
         "高不确定度/多拷贝 → 深度推理"],
        fc="#F4F4F4", ec="#1A1A1A", lw=1.35
    )
    arrow(ax, bx2 + bw2 / 2.0, 26.8, bx2 + bw2 / 2.0, 22.4)

    # Orthogonal Bus: Stage 1 -> Stage 2 (Layer 2)
    bus1 = 38.2
    ax.plot([bx1 + bw1, bus1], [38.7, 38.7], color="#1A1A1A", lw=1.4, zorder=4)
    ax.plot([bx1 + bw1, bus1], [26.8, 26.8], color="#1A1A1A", lw=1.4, zorder=4)
    ax.plot([bx1 + bw1, bus1], [11.3, 11.3], color="#1A1A1A", lw=1.4, zorder=4)
    ax.plot([bus1, bus1], [11.3, 38.7], color="#1A1A1A", lw=1.4, zorder=4)
    arrow(ax, bus1, 35.4, bx2, 35.4)

    # Phase 0 Conditional IR Feedback Loop (dashed dark gray, clean routing)
    poly_arrow(
        ax,
        [(bx2, 29.0), (39.0, 29.0), (39.0, 22.8), (bx1 + bw1, 22.8)],
        color="#444444", lw=1.3, ls=(0, (5, 3)), zorder=5
    )
    draw_pill(ax, 38.5, 19.6, "Phase 0\n条件 IR", fc="#FFFFFF", ec="#555555", tc="#222222", size=6.9, zorder=7)

    # ── Stage 3: Agent Decision & Symbolic Verifier ──────────────────────
    s3_x, s3_y, s3_w, s3_h = 58.6, 4.4, 22.8, 42.6
    draw_stage_frame(ax, s3_x, s3_y, s3_w, s3_h, "阶段三：智能体决策与符号校验")

    bx3, bw3 = s3_x + 1.0, s3_w - 2.6
    draw_box(
        ax, bx3, 36.2, bw3, 7.8,
        "Tier 1 · 确定性快速路径（NoLLM，0% API）",
        ["毫秒级全库初筛与确定性后验裁决",
         "直接处理低不确定度常规位点"],
        fc="#FFFFFF", ec="#222222", lw=1.25, title_size=8.9, body_size=7.7
    )
    draw_box(
        ax, bx3, 27.0, bw3, 7.8,
        "Tier 2 · 离线 4-bit 7B 主力（0% API）",
        ["MMseqs2 零泄露 SFT + DPO 蒸馏",
         "反事实离散动作与 BPE 约束解码"],
        fc="#FFFFFF", ec="#222222", lw=1.25, title_size=8.9, body_size=7.7
    )
    draw_box(
        ax, bx3, 17.8, bw3, 7.8,
        "Tier 3 · 护栏 ReAct / CF-BoN3（条件深推）",
        ["六类生物物理工具按需调用与复核",
         "疑难与远源位点反事实深度仲裁"],
        fc="#F3F3F3", ec="#111111", lw=1.4, title_size=8.9, body_size=7.7
    )
    draw_box(
        ax, bx3, 6.0, bw3, 8.2,
        "确定性符号校验器（verifier.py）",
        ["Schema · 正负链切片 · 100–450 nt · 折叠校验",
         "条件数值幻觉率 0.00% · 诊断码驱动自修复"],
        fc="#E8E8E8", ec="#000000", lw=1.8, title_size=9.2, body_size=7.7
    )

    # Orthogonal Bus: Stage 2 -> Stage 3 Tiers
    bus2 = 57.1
    ax.plot([bx2 + bw2, bus2], [14.2, 14.2], color="#1A1A1A", lw=1.4, zorder=4)
    ax.plot([bus2, bus2], [14.2, 40.1], color="#1A1A1A", lw=1.4, zorder=4)
    arrow(ax, bus2, 40.1, bx3, 40.1)
    arrow(ax, bus2, 30.9, bx3, 30.9)
    arrow(ax, bus2, 21.7, bx3, 21.7)
    draw_pill(ax, bus2, 42.3, "快速路径", fc="#FFFFFF", ec="#333333", tc="#111111", size=7.1, zorder=7)
    draw_pill(ax, bus2, 26.3, "深度路径", fc="#F0F0F0", ec="#111111", tc="#000000", size=7.1, zorder=7)

    # Internal Collector Bus: Tiers 1/2/3 -> verifier.py (clean right-edge entry, no stray tick)
    bus3_in = bx3 + bw3 + 0.9
    ax.plot([bx3 + bw3, bus3_in], [40.1, 40.1], color="#1A1A1A", lw=1.35, zorder=4)
    ax.plot([bx3 + bw3, bus3_in], [30.9, 30.9], color="#1A1A1A", lw=1.35, zorder=4)
    ax.plot([bx3 + bw3, bus3_in], [21.7, 21.7], color="#1A1A1A", lw=1.35, zorder=4)
    ax.plot([bus3_in, bus3_in], [11.6, 40.1], color="#1A1A1A", lw=1.35, zorder=4)
    arrow(ax, bus3_in, 11.6, bx3 + bw3, 11.6, color="#1A1A1A", lw=1.35)

    # Self-repair feedback loop: verifier.py -> Tier 3 (vertical dotted bold black, zero crossings)
    rep_x = bx3 + bw3 / 2.0
    arrow(ax, rep_x, 14.2, rep_x, 17.8, color="#000000", lw=1.6, ls=(0, (2.5, 2)), zorder=5)
    draw_pill(ax, rep_x, 16.0, "校验失败 → 注入诊断码自修复", fc="#FFFFFF", ec="#000000", tc="#000000", size=7.1, zorder=7)

    # ── Stage 4: Offline 3D Proof & Wet-Lab Delivery ─────────────────────
    s4_x, s4_y, s4_w, s4_h = 84.0, 4.4, 14.6, 42.6
    draw_stage_frame(ax, s4_x, s4_y, s4_w, s4_h, "阶段四：三维确证与交付")

    bx4, bw4 = s4_x + 0.9, s4_w - 1.8
    draw_box(
        ax, bx4, 26.8, bw4, 17.2,
        "离线三维结构确证",
        ["MMseqs2 新颖度分桶审计",
         "本地 AlphaFold 3 单体预测",
         "离线 Foldseek（PDB）检索",
         "序列暮光区同源折叠验证"],
        fc="#F4F4F4", ec="#1A1A1A", lw=1.35, title_size=9.2, body_size=7.7
    )
    draw_box(
        ax, bx4, 6.0, bw4, 16.4,
        "可信预测与湿实验交付",
        ["IS110 / IS1111 / NEG 分类",
         "0-based 精确 RNA 坐标",
         "TBL / DBL 内环与供体区",
         "湿实验重编程设计卡片"],
        fc="#FFFFFF", ec="#1A1A1A", lw=1.35, title_size=9.2, body_size=7.7
    )
    arrow(ax, bx4 + bw4 / 2.0, 26.8, bx4 + bw4 / 2.0, 22.4)

    # Orthogonal Bus: verifier.py (Stage 3) -> Stage 4 (pass)
    bus4 = 82.7
    poly_arrow(
        ax,
        [(bx3 + bw3, 8.8), (bus4, 8.8), (bus4, 35.4), (bx4, 35.4)],
        color="#111111", lw=1.55, ls="-", zorder=5
    )
    draw_pill(ax, bus4, 22.0, "校验\n通过", fc="#FFFFFF", ec="#111111", tc="#000000", size=7.2, zorder=7)

    # ── Bottom Legend ────────────────────────────────────────────────────
    leg_y = 2.0
    ax.text(21.5, leg_y, "图例：", ha="right", va="center", fontsize=8.3, fontweight="bold", color="#111111")

    ax.plot([22.2, 25.0], [leg_y, leg_y], color="#1A1A1A", lw=1.5)
    ax.text(25.6, leg_y, "实线：主干前向数据流", ha="left", va="center", fontsize=8.1, color="#222222")

    ax.plot([42.5, 45.3], [leg_y, leg_y], color="#444444", lw=1.3, ls=(0, (5, 3)))
    ax.text(45.9, leg_y, "长虚线：Phase 0 条件 IR 门控回环", ha="left", va="center", fontsize=8.1, color="#222222")

    ax.plot([68.5, 71.3], [leg_y, leg_y], color="#000000", lw=1.6, ls=(0, (2.5, 2)))
    ax.text(71.9, leg_y, "短虚线：verifier.py 诊断码自修复闭环", ha="left", va="center", fontsize=8.1, color="#222222")

    png_path = os.path.join(OUT_DIR, "architecture_v7_1.png")
    pdf_path = os.path.join(OUT_DIR, "architecture_v7_1.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.15, facecolor="#FFFFFF")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.15, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved: {png_path} and {pdf_path}")


if __name__ == "__main__":
    main()
