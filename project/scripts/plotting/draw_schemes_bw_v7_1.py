#!/usr/bin/env python3
"""
IS-RNA-Scout v7.1 — 附录原理图（Scheme 1 / Scheme 2 / Scheme 4）黑白灰学术出版级重绘脚本
全面对齐 v7.1 锁定参数，消除原版英文 v6.1 遗留参数矛盾，输出 300 DPI PNG 与矢量 PDF。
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


def draw_box(ax, x, y, w, h, title, lines, fc="#FFFFFF", ec="#222222", lw=1.25,
             title_size=9.2, body_size=7.9, radius=0.55, zorder=3):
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
        ax.plot([x + 0.9, x + w - 0.9], [div_y, div_y], color="#C4C4C4", lw=0.75, zorder=zorder + 1)
        avail = (div_y - 0.7) - (y + 0.7)
        mid = (div_y + y) / 2.0
        n = len(lines)
        if n == 1:
            ys = [mid]
        else:
            gap = min(2.4, avail / (n - 0.25))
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


def save_both(fig, stem):
    png = os.path.join(OUT_DIR, f"{stem}.png")
    pdf = os.path.join(OUT_DIR, f"{stem}.pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.14, facecolor="#FFFFFF")
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.14, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved: {stem}.png/.pdf")


# =============================================================================
# Scheme 1: Biological Mechanism, Empty-Site Decomposition & Conditional IR Gate
# =============================================================================
def draw_scheme1():
    fig, ax = plt.subplots(figsize=(15.0, 8.6), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    ax.text(50, 54.0, "IS110 / IS1111 桥接 RNA 基因组极性、空位–占位分解与 Phase 0 条件 IR 门控原理",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color="#000000")

    # Panel A Frame
    ax.text(2.5, 50.8, "A. 基因组极性与环化配对机制（IS110 vs IS1111）",
            ha="left", va="center", fontsize=10.2, fontweight="bold", color="#111111")
    ax.add_patch(FancyBboxPatch((2.0, 30.0), 96.0, 19.6, boxstyle="round,pad=0.15,rounding_size=0.8",
                                facecolor="#FAFAFA", edgecolor="#777777", lw=1.0, zorder=1))

    # IS110 row
    ax.text(4.0, 44.5, "经典 IS110 亚型\n（LE Bridge RNA）", ha="left", va="center",
            fontsize=8.8, fontweight="bold", color="#111111")
    ax.plot([19.0, 62.5], [44.5, 44.5], color="#555555", lw=1.5, zorder=2)
    for bx, bw, fc, txt in [
        (20.0, 14.5, "#E6E6E6", "LE ncRNA\n(Bridge RNA, 150–350 nt)"),
        (35.0, 11.5, "#FFFFFF", "NTD: DEDD\n(PF01548)"),
        (47.0, 11.5, "#FFFFFF", "CTD: Tnp_20\n(PF02371)"),
        (59.0, 3.0, "#F2F2F2", "RE"),
    ]:
        ax.add_patch(FancyBboxPatch((bx, 41.8), bw, 5.4, boxstyle="round,pad=0.1,rounding_size=0.6",
                                    facecolor=fc, edgecolor="#1A1A1A", lw=1.2, zorder=3))
        ax.text(bx + bw / 2, 44.5, txt, ha="center", va="center", fontsize=7.6, fontweight="bold", color="#111111", zorder=4)

    # IS1111 row
    ax.text(4.0, 36.2, "IS1111 亚群\n（RE seekRNA + IR）", ha="left", va="center",
            fontsize=8.8, fontweight="bold", color="#111111")
    ax.plot([19.0, 62.5], [36.2, 36.2], color="#555555", lw=1.5, zorder=2)
    for bx, bw, fc, txt in [
        (19.5, 5.0, "#D9D9D9", "IR-L"),
        (25.0, 11.2, "#FFFFFF", "NTD: DEDD\n(PF01548)"),
        (36.7, 11.2, "#FFFFFF", "CTD: Tnp_20\n(PF02371)"),
        (48.4, 9.2, "#E6E6E6", "RE ncRNA\n(seekRNA)"),
        (58.1, 4.4, "#D9D9D9", "IR-R"),
    ]:
        ax.add_patch(FancyBboxPatch((bx, 33.5), bw, 5.4, boxstyle="round,pad=0.1,rounding_size=0.6",
                                    facecolor=fc, edgecolor="#1A1A1A", lw=1.2, zorder=3))
        ax.text(bx + bw / 2, 36.2, txt, ha="center", va="center", fontsize=7.6, fontweight="bold", color="#111111", zorder=4)

    ax.text(41.0, 31.4, "IS1111 两端伴随 11–15 bp 亚末端倒置重复（0–2 错配）；核心靶标/TSD 为 2–4 bp 相同侧翼基序",
            ha="center", va="center", fontsize=7.6, style="italic", color="#333333")

    arrow(ax, 63.3, 40.3, 68.5, 40.3, lw=1.5)
    ax.text(65.9, 42.3, "切除与\n环化中间体", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#111111")

    draw_box(
        ax, 69.0, 31.8, 27.5, 16.2,
        "Bridge RNA 环化与 TPN 双环配对机制",
        ["1. 切除态形成环状 DNA：供体 = RE_tip(24bp)+LE_tip(24bp)",
         "2. ViennaRNA 将 ncRNA 折叠为含内部环（≥6 nt）的多茎环嵌套结构",
         "3. TPN 评分器扫描内环与供体/靶标 DNA 间反向平行 WC/G-U 配对",
         "4. 经 50× 二核苷酸洗牌计算 TPN Z-score 抑制随机配对假阳性"],
        fc="#F3F3F3", ec="#111111", lw=1.35, title_size=8.8, body_size=6.9
    )

    # Panel B Frame
    ax.text(2.5, 27.4, "B. 比较基因组空位–占位分解（minimap2）与 Phase 0 后置条件 2-mm IR 门控",
            ha="left", va="center", fontsize=10.2, fontweight="bold", color="#111111")
    ax.add_patch(FancyBboxPatch((2.0, 2.0), 96.0, 24.2, boxstyle="round,pad=0.15,rounding_size=0.8",
                                facecolor="#FAFAFA", edgecolor="#777777", lw=1.0, zorder=1))

    draw_box(
        ax, 3.8, 14.5, 43.5, 10.2,
        "Step 2 主路径：minimap2 空位–占位分解",
        ["Query 占位：[左翼] === [IS 元件 0.5–25 kb] === [右翼]",
         "Ref 空位：[左翼] --------（缺口 ≤30 bp）-------- [右翼]",
         "口径 B 自屏蔽剔除自身 contig；联合解析单 PAF CIGAR 'I' 与分裂比对"],
        fc="#FFFFFF", ec="#222222", lw=1.25, title_size=8.8, body_size=7.6
    )
    draw_box(
        ax, 3.8, 3.3, 43.5, 9.2,
        "元件尺度识别与精确边界锚点提取",
        ["覆盖常规 IS110/IS1111（0.5–4.0 kb）与大载荷 IS110（4.0–25.0 kb）",
         "提取精确 [insert_start, insert_end] 生成 LE/RE 侧翼几何证据；无空位则回退 IR/1D-CNN"],
        fc="#F3F3F3", ec="#222222", lw=1.25, title_size=8.8, body_size=7.6
    )
    arrow(ax, 25.5, 14.5, 25.5, 12.5, lw=1.4)

    arrow(ax, 47.3, 19.6, 52.8, 19.6, lw=1.4, ls=(0, (4, 2)))
    ax.text(50.0, 21.8, "无空位且检出\n2-mm IR", ha="center", va="center", fontsize=7.1, fontweight="bold", color="#222222")

    draw_box(
        ax, 53.0, 14.5, 43.2, 10.2,
        "Phase 0：后置亚型条件 2-mm IR 门控",
        ["设计动机：宽松 2-mm IR 在 IS110 侧翼随机出现，直接放行将误覆真实 LE 边界",
         "门控策略：延迟至分层贝叶斯融合输出校准后验 P(y|E) 后按亚型条件裁决"],
        fc="#F3F3F3", ec="#111111", lw=1.35, title_size=8.8, body_size=7.6
    )
    draw_box(
        ax, 53.0, 3.3, 20.8, 9.2,
        "P(IS1111) ≥ P(IS110)",
        ["放行 2-mm IR 提升至首选 RE 窗",
         "显著收敛 IS1111 3' 边界定位误差"],
        fc="#FFFFFF", ec="#111111", lw=1.35, title_size=8.6, body_size=7.5
    )
    draw_box(
        ax, 75.4, 3.3, 20.8, 9.2,
        "P(IS110) > P(IS1111)",
        ["严格阻断 2-mm IR 干扰信号",
         "完整保护 IS110 LE 侧翼零误翻"],
        fc="#E8E8E8", ec="#000000", lw=1.45, title_size=8.6, body_size=7.5
    )
    arrow(ax, 66.0, 14.5, 63.4, 12.5, lw=1.35)
    arrow(ax, 83.0, 14.5, 85.8, 12.5, lw=1.35)

    save_both(fig, "scheme1_biological_mechanism_and_empty_site")


# =============================================================================
# Scheme 2: Multimodal Physical Perception & v7.1 Layer 2 Bayesian Fusion
# =============================================================================
def draw_scheme2():
    fig, ax = plt.subplots(figsize=(15.0, 8.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 54)
    ax.axis("off")

    ax.text(50, 52.0, "IS-RNA-Scout v7.1 多模态物理感知、神经编码与 Layer 2 分层贝叶斯融合原理",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color="#000000")

    # Left column: 3 modalities
    draw_box(
        ax, 2.5, 35.5, 30.0, 13.5,
        "模态一：多拷贝蛋白进化编码",
        ["pyrodigal 提取多拷贝 ORF 候选袋",
         "pyhmmer 双域检索（PF01548 + PF02371）",
         "ESM-2 650M LoRA 温度校准：T_in=0.85, T_ood=1.85",
         "输出先验概率 P_cal(y | E_esm) = softmax(z / T_eff)"],
        fc="#FFFFFF", ec="#222222", lw=1.25, title_size=8.9, body_size=7.5
    )
    draw_box(
        ax, 2.5, 19.5, 30.0, 13.5,
        "模态二：DNA 边界与条件 IR 锚定",
        ["minimap2 空位分解提取精确 [ins_s, ins_e]",
         "侧翼几何分桶：LE_dom / RE_dom / bal / unk",
         "亚末端 IR（11–15 bp, 0–2 mm）+ Phase 0 后置门控",
         "Layer 2 零泄露经验似然表 L(E_ir | y)、L(E_flank | y)"],
        fc="#FFFFFF", ec="#222222", lw=1.25, title_size=8.9, body_size=7.5
    )
    draw_box(
        ax, 2.5, 3.5, 30.0, 13.5,
        "模态三：RNA 1D/2D 物理与束搜索",
        ["固定近端边界束搜索 + 1D 空洞 CNN（291K 参数）",
         "ViennaRNA 热力学折叠生成 MFE、茎环与 128×128 BPPM",
         "2D BPPM CNN（79K 参数）鉴真：FAKE / IS110 / IS1111",
         "结合 TPN 供体/靶标配对输出似然 L(E_cnn2d | y)"],
        fc="#FFFFFF", ec="#222222", lw=1.25, title_size=8.9, body_size=7.5
    )

    # Center: Layer 2 Hierarchical Bayesian Fusion Engine
    draw_box(
        ax, 37.5, 11.5, 29.0, 29.5,
        "Layer 2 分层贝叶斯后验融合引擎",
        ["对数似然空间联合后验（dominant_flank_v7）：",
         "P(y|E) ∝ P_cal(y|E_esm)·L(E_ir|y)·L(E_flank|y)",
         "× L(E_cnn2d|y)^0.65（对数似然空间融合）",
         "经验先验锁定于剔除 2D-CNN 训练集的 Layer 2 集",
         "（val_60 n=41, rft_pool_300 n=151；0 窥探 L3/L3b）",
         "不确定度与跨模态冲突诊断指标：",
         "1. 后验香农熵 H = −Σ P(y|E) log P(y|E)（阈值 0.68）",
         "2. 跨模态 JS 散度（蛋白先验 vs 非蛋白物理似然，阈值 0.30）"],
        fc="#F2F2F2", ec="#000000", lw=1.6, title_size=9.4, body_size=7.5
    )

    # Right column: 3 outputs
    draw_box(
        ax, 71.5, 35.5, 26.0, 13.5,
        "结构化多拷贝证据包（JSON）",
        ["校准后验 P(y|E)、熵 H 与跨模态 JS 散度",
         "多拷贝 ORF 候选袋与 Pfam 双域状态",
         "LE / RE 束搜索候选窗、2D-CNN 与 TPN 评分",
         "输入 v7.1 本地 7B / 护栏 ReAct 智能体"],
        fc="#FFFFFF", ec="#222222", lw=1.25, title_size=8.9, body_size=7.5
    )
    draw_box(
        ax, 71.5, 19.5, 26.0, 13.5,
        "Tier 1 确定性快速路径（NoLLM）",
        ["直接按 argmax P(y|E) 与主侧翼首选窗裁决",
         "v7.1 NoLLM（0% API，毫秒级吞吐）：",
         "L3 Macro-F1 = 0.8878，L3b Macro-F1 = 0.9327",
         "作为严格消融下界量化大模型增量增益"],
        fc="#F4F4F4", ec="#222222", lw=1.25, title_size=8.9, body_size=7.5
    )
    draw_box(
        ax, 71.5, 3.5, 26.0, 13.5,
        "情景记忆与预算分位数路由",
        ["低不确定度常规位点 → 直接交付快速路径",
         "高熵 / 高 JS 冲突 / 多拷贝位点 → 深度推理",
         "支持自适应预算分位数分级控制云端调用占比",
         "协同 verifier.py 阻断 0.00% 条件数值幻觉"],
        fc="#E8E8E8", ec="#000000", lw=1.45, title_size=8.9, body_size=7.5
    )

    # Orthogonal connectors Left -> Center
    for ly in [42.2, 26.2, 10.2]:
        ax.plot([32.5, 35.0], [ly, ly], color="#1A1A1A", lw=1.4, zorder=4)
    ax.plot([35.0, 35.0], [10.2, 42.2], color="#1A1A1A", lw=1.4, zorder=4)
    arrow(ax, 35.0, 26.2, 37.5, 26.2, lw=1.5)

    # Orthogonal connectors Center -> Right
    ax.plot([66.5, 69.0], [26.2, 26.2], color="#1A1A1A", lw=1.4, zorder=4)
    ax.plot([69.0, 69.0], [10.2, 42.2], color="#1A1A1A", lw=1.4, zorder=4)
    for ry in [42.2, 26.2, 10.2]:
        arrow(ax, 69.0, ry, 71.5, ry, lw=1.4)

    save_both(fig, "scheme2_multimodal_bayesian_and_cnn_pipeline")


# =============================================================================
# Scheme 4: v7.1 Zero-Leakage RFT Distillation, Completion-Only SFT & DPO
# =============================================================================
def draw_scheme4():
    fig, ax = plt.subplots(figsize=(15.0, 8.6), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    ax.text(50, 54.0, "IS-RNA-Scout v7.1 零泄露 RFT 蒸馏、Completion-Only SFT 掩码与 SFT-Anchored DPO 原理",
            ha="center", va="center", fontsize=13.2, fontweight="bold", color="#000000")

    # Section A: Top 4-step horizontal pipeline
    ax.text(2.5, 50.8, "A. MMseqs2 0/0 零泄露拒绝采样蒸馏与偏好对构建管线（v7.1 实测规模）",
            ha="left", va="center", fontsize=10.0, fontweight="bold", color="#111111")

    steps = [
        (2.5, "1. 零泄露清洗池（779 条）",
         ["原始候选池 1,158 条", "MMseqs2 剔除 L3/L3b 重叠 379 条", "蛋白 ≥30% & 核酸 ≥80% 均为 0/0", "IS110:480 / IS1111:118 / NEG:181"]),
        (27.0, "2. 云端教师拒绝采样（505 条）",
         ["Cloud CF-BoN3 反事实离散动作", "严格通过 verifier.py 符号校验", "零自由坐标生成，仅选候选动作编号", "同步收集校验失败与修正对比轨迹"]),
        (51.5, "3. 类别均衡 SFT 实训（330 条）",
         ["类别均衡采样 392 条（≤3072 tok）", "实训 330 条（62 条超长安全跳过）", "3-Epoch completion_only_loss", "Loss 1.33→0.20，Acc 94.92%"]),
        (76.0, "4. 混合偏好对 DPO（50 对）",
         ["52 对中 50 对有效（Train 42 / Eval 8）", "融合教师对比与学生在线错误样本", "单卡 15.8 GiB 4-bit QLoRA 稳定对齐", "Eval Acc 87.5%，Margin +1.0405"]),
    ]
    for i, (sx, st, sl) in enumerate(steps):
        draw_box(ax, sx, 36.2, 21.8, 12.8, st, sl,
                 fc="#F4F4F4" if i in (0, 3) else "#FFFFFF", ec="#1A1A1A", lw=1.25,
                 title_size=8.6, body_size=7.4)
        if i < 3:
            arrow(ax, sx + 21.8, 42.6, sx + 24.5, 42.6, lw=1.4)

    # Section B (Bottom Left): Completion-Only Masking Diagnosis
    ax.text(2.5, 33.4, "B. 全序列损失致 Schema 复读坍缩 vs Completion-Only 掩码根治机理",
            ha="left", va="center", fontsize=10.0, fontweight="bold", color="#111111")
    ax.add_patch(FancyBboxPatch((2.5, 2.5), 59.5, 29.2, boxstyle="round,pad=0.15,rounding_size=0.8",
                                facecolor="#FAFAFA", edgecolor="#777777", lw=1.0, zorder=1))

    ax.text(4.5, 29.4, "早期全序列 SFT（completion_only_loss = False）→ 发生输入键名复读坍缩",
            ha="left", va="center", fontsize=8.6, fontweight="bold", color="#222222")
    ax.add_patch(FancyBboxPatch((4.5, 22.8), 41.0, 4.8, boxstyle="round,pad=0.1,rounding_size=0.5",
                                facecolor="#E0E0E0", edgecolor="#1A1A1A", lw=1.1, linestyle="--", zorder=3))
    ax.text(25.0, 25.2, "系统提示 + ~1,500-token 结构化证据 JSON\n[梯度开启：约 83% 损失消耗于记忆只读输入键名]",
            ha="center", va="center", fontsize=7.5, color="#111111", zorder=4)
    ax.add_patch(FancyBboxPatch((46.0, 22.8), 14.0, 4.8, boxstyle="round,pad=0.1,rounding_size=0.5",
                                facecolor="#FFFFFF", edgecolor="#1A1A1A", lw=1.1, zorder=3))
    ax.text(53.0, 25.2, "目标输出\n~300 tok (17%)", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#111111", zorder=4)

    ax.text(4.5, 19.6, "v7.1 掩码 SFT（completion_only_loss = True，3 Epochs）→ 梯度 100% 聚焦决策输出",
            ha="left", va="center", fontsize=8.6, fontweight="bold", color="#000000")
    ax.add_patch(FancyBboxPatch((4.5, 13.0), 41.0, 4.8, boxstyle="round,pad=0.1,rounding_size=0.5",
                                facecolor="#F2F2F2", edgecolor="#666666", lw=1.1, zorder=3))
    ax.text(25.0, 15.4, "系统提示 + 结构化证据 JSON\n[MASKED：label = −100（0% 梯度损失，纯只读上下文）]",
            ha="center", va="center", fontsize=7.5, color="#333333", zorder=4)
    ax.add_patch(FancyBboxPatch((46.0, 13.0), 14.0, 4.8, boxstyle="round,pad=0.1,rounding_size=0.5",
                                facecolor="#D9D9D9", edgecolor="#000000", lw=1.5, zorder=3))
    ax.text(53.0, 15.4, "反事实动作输出\n100% 有效梯度", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#000000", zorder=4)

    draw_box(
        ax, 4.5, 4.0, 55.5, 7.4,
        "v7.1 蒸馏实测收益（单卡 A40-16Q，0% 云端推理 API）",
        ["L3/L3b 合法 JSON 率均达 100.0%，条件数值幻觉率由 2.00%/3.33% 降至 0.00%",
         "L3 Macro-F1 达 0.9111（Mean IoU 0.6665），Phase 3 Top-25 与云端区间共识 IoU 达 0.8406"],
        fc="#FFFFFF", ec="#111111", lw=1.3, title_size=8.6, body_size=7.5
    )

    # Section C (Bottom Right): SFT-Anchored DPO
    ax.text(64.5, 33.4, "C. SFT-Anchored 温和偏好对齐（DPO）",
            ha="left", va="center", fontsize=10.0, fontweight="bold", color="#111111")
    ax.add_patch(FancyBboxPatch((64.5, 2.5), 33.3, 29.2, boxstyle="round,pad=0.15,rounding_size=0.8",
                                facecolor="#FAFAFA", edgecolor="#777777", lw=1.0, zorder=1))

    draw_box(
        ax, 66.3, 18.2, 29.7, 11.8,
        "锚定复合目标函数（15.8 GiB 显存安全）",
        ["L_total = L_DPO(β = 0.1) + λ · L_SFT",
         "• L_DPO 拉大优选与劣选轨迹对数似然间隔",
         "• SFT 锚定项防止纯 DPO 发生对数概率坍缩",
         "• 4-bit 量化 QLoRA，max_length = 3072"],
        fc="#FFFFFF", ec="#222222", lw=1.25, title_size=8.6, body_size=7.5
    )
    arrow(ax, 81.15, 18.2, 81.15, 15.8, lw=1.4)
    draw_box(
        ax, 66.3, 4.0, 29.7, 11.8,
        "v7.1 DPO 验证集收敛指标",
        ["• Eval Loss：0.6931 → 0.5152",
         "• Reward Margin：0.0000 → +1.0405",
         "• Reward Accuracy：87.5%（7/8）",
         "• 完整保留结构化 JSON 与离散动作约束"],
        fc="#E8E8E8", ec="#000000", lw=1.45, title_size=8.6, body_size=7.5
    )

    save_both(fig, "scheme4_rft_completion_only_sft_dpo")


if __name__ == "__main__":
    setup_fonts()
    draw_scheme1()
    draw_scheme2()
    draw_scheme4()
