# -*- coding: utf-8 -*-
"""make_figures.py — 生成报告全部插图（图 1 ~ 图 13）。

数据来源：experiments.json、ablation_extra.json。
所有图均为脚本生成，可随实验数据更新而重绘。
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

C_DARK = "#2f3640"
C_BLUE = "#3c6e9c"
C_ORANGE = "#d98b3a"
C_GREEN = "#4f8a5b"
C_RED = "#b5432f"
C_GREY = "#8a8f98"
C_PURPLE = "#7a5fa0"


def load(name):
    with open(HERE / name, "r", encoding="utf-8") as fh:
        return json.load(fh)


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def rect(ax, x, y, w, h, text, color, fs=9, lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.04",
                                linewidth=lw, edgecolor=color, facecolor=color + "22"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def diamond(ax, cx, cy, w, h, text, color=C_PURPLE, fs=8):
    ax.add_patch(plt.Polygon([(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)],
                             closed=True, linewidth=1.2, edgecolor=color, facecolor=color + "22"))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs)


def arrow(ax, p1, p2, color="#555", style="-|>", lw=1.1):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=11,
                                 linewidth=lw, color=color, shrinkA=1, shrinkB=1))


# ----------------------------------------------------------------------
# 图 1  系统架构
# ----------------------------------------------------------------------
def fig01():
    fig, ax = plt.subplots(figsize=(8.2, 5.0)); ax.set_xlim(0, 10); ax.set_ylim(0, 7); ax.axis("off")
    rect(ax, 3.6, 6.0, 2.8, 0.7, "main.py\n统一入口", C_BLUE)
    rect(ax, 1.0, 4.7, 3.0, 0.75, "gui.py\nTkinter 图形界面", C_GREEN)
    rect(ax, 6.0, 4.7, 3.0, 0.75, "main_cli.py\n命令行三模式", C_GREEN)
    rect(ax, 3.3, 3.1, 3.4, 0.75, "gomoku_game.py\n规则引擎", C_ORANGE)
    rect(ax, 3.3, 1.5, 3.4, 0.75, "ai_loader.py\n协议加载 / 看门狗", C_GREY)
    rect(ax, 3.3, 0.1, 3.4, 0.75, "gomoku_ai.py\nNegamax 搜索 AI", C_RED)
    rect(ax, 0.2, 1.5, 2.5, 0.75, "arena.py\n课程裁判", C_DARK, 8)
    rect(ax, 7.3, 1.5, 2.5, 0.75, "run_experiments.py\n实验脚本", C_DARK, 8)
    arrow(ax, (5.0, 6.0), (2.5, 5.45)); arrow(ax, (5.0, 6.0), (7.5, 5.45))
    arrow(ax, (2.5, 4.7), (4.2, 3.85)); arrow(ax, (7.5, 4.7), (5.8, 3.85))
    arrow(ax, (5.0, 3.1), (5.0, 2.25)); arrow(ax, (5.0, 1.5), (5.0, 0.85))
    arrow(ax, (2.7, 1.85), (3.3, 1.85)); arrow(ax, (7.3, 1.85), (6.7, 1.85))
    ax.set_title("图 1  系统模块与依赖关系", fontsize=11, pad=8)
    save(fig, "fig01_architecture.png")


# ----------------------------------------------------------------------
# 图 2  三种模式时序
# ----------------------------------------------------------------------
def _sequence(ax, names, xs, steps, title):
    ax.set_xlim(-0.5, len(names) - 0.5); ax.set_ylim(-0.6, len(steps) + 0.6); ax.axis("off")
    ax.set_title(title, fontsize=10)
    for name, x in zip(names, xs):
        rect(ax, x - 0.42, len(steps) + 0.05, 0.84, 0.45, name, C_BLUE, 8)
        ax.plot([x, x], [-0.4, len(steps)], color="#bbb", linestyle="--", linewidth=0.9)
    for i, (a, b, label) in enumerate(steps):
        y = len(steps) - 1 - i
        arrow(ax, (xs[a], y), (xs[b], y), color=C_DARK)
        ax.text((xs[a] + xs[b]) / 2, y + 0.12, label, ha="center", fontsize=7.5, color=C_DARK)


def fig02():
    fig, axes = plt.subplots(3, 1, figsize=(7.4, 8.2))
    _sequence(axes[0], ["玩家 A", "游戏引擎", "玩家 B"], [0, 1, 2],
              [(0, 1, "输入落子"), (1, 1, "校验+落子+判定"), (1, 2, "轮到 B"),
               (2, 1, "输入落子"), (1, 0, "轮到 A")], "（a）人人对战")
    _sequence(axes[1], ["人类玩家", "游戏引擎", "AI"], [0, 1, 2],
              [(0, 1, "输入落子"), (1, 1, "校验+落子+判定"), (1, 2, "get_move()"),
               (2, 1, "返回 (row,col)"), (1, 1, "校验+落子+判定"), (1, 0, "轮到人类")],
              "（b）人机对战（AI 在后台线程）")
    _sequence(axes[2], ["AI 黑", "游戏引擎", "AI 白"], [0, 1, 2],
              [(0, 1, "get_move()"), (1, 1, "校验+落子"), (1, 2, "get_move()"),
               (2, 1, "返回落子"), (1, 1, "校验+落子"), (1, 0, "……")], "（c）机机对战")
    fig.suptitle("图 2  三种对战模式的时序关系", fontsize=11, y=0.995)
    fig.tight_layout()
    save(fig, "fig02_modes.png")


# ----------------------------------------------------------------------
# 图 3  (N,K) 配置传播
# ----------------------------------------------------------------------
def fig03():
    fig, ax = plt.subplots(figsize=(8.6, 5.2)); ax.set_xlim(0, 10); ax.set_ylim(0, 7); ax.axis("off")
    rect(ax, 0.3, 5.9, 2.9, 0.7, "命令行\n--board N --win K", C_BLUE, 8)
    rect(ax, 3.5, 5.9, 2.9, 0.7, "图形界面\nN / K 输入控件", C_BLUE, 8)
    rect(ax, 6.7, 5.9, 3.0, 0.7, "裁判 / 实验\narena.py, run_experiments.py", C_BLUE, 7.5)
    rect(ax, 1.4, 4.3, 3.0, 0.7, "GomokuGame(N, K)\n规则引擎", C_ORANGE, 8)
    rect(ax, 5.6, 4.3, 3.0, 0.7, "GomokuAI(N, K)\n搜索与评估", C_RED, 8)
    deriv = [
        ("bitboard 长度 N²", C_GREEN), ("平移步长 / 边界掩码 N", C_GREEN),
        ("Zobrist 表 N, K", C_GREEN), ("棋型权重 L=K-1,K-2,K-3", C_GREEN),
        ("胜点判定阈值 K", C_GREEN), ("中心尺度 max(6,2N)", C_GREEN),
    ]
    for i, (text, color) in enumerate(deriv):
        x = 0.3 + (i % 3) * 3.25; y = 2.6 - (i // 3) * 0.85
        rect(ax, x, y, 3.0, 0.66, text, color, 8)
    arrow(ax, (1.75, 5.9), (2.4, 5.0)); arrow(ax, (4.95, 5.9), (3.3, 5.0))
    arrow(ax, (8.2, 5.9), (4.2, 5.0))
    arrow(ax, (4.4, 4.3), (6.0, 5.0)); arrow(ax, (8.2, 5.9), (7.6, 5.0))
    arrow(ax, (4.9, 4.3), (5.0, 4.0))
    ax.set_title("图 3  (N, K) 配置在各层的传播：所有搜索与评估要素均由参数派生", fontsize=10.5, pad=8)
    save(fig, "fig03_config.png")


# ----------------------------------------------------------------------
# 图 4  AI 决策流程
# ----------------------------------------------------------------------
def fig04():
    fig, ax = plt.subplots(figsize=(7.2, 8.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 13); ax.axis("off")
    rect(ax, 3.5, 12.0, 3.0, 0.7, "get_move(board, last, limit)", C_BLUE, 8.5)
    rect(ax, 3.5, 10.9, 3.0, 0.7, "解析 board → bitboard", C_GREY, 8.5)
    diamond(ax, 5.0, 9.6, 3.0, 1.0, "棋盘为空且先手？")
    rect(ax, 7.1, 9.25, 2.6, 0.7, "返回天元", C_GREEN, 8)
    diamond(ax, 5.0, 8.0, 3.0, 1.0, "W(me) 非空？（立即胜）")
    rect(ax, 7.1, 7.65, 2.6, 0.7, "返回胜点", C_GREEN, 8)
    diamond(ax, 5.0, 6.4, 3.2, 1.0, "W(opp) 非空？（对手胜点）")
    rect(ax, 7.1, 5.55, 2.6, 0.7, "堵唯一胜点 /\n在胜点中搜索", C_ORANGE, 7.5)
    rect(ax, 3.4, 4.6, 3.2, 0.7, "SearchRoot：迭代加深", C_PURPLE, 8.5)
    rect(ax, 3.4, 3.5, 3.2, 0.7, "RootWindow：PVS + TT + 排序", C_PURPLE, 7.8)
    rect(ax, 3.4, 2.4, 3.2, 0.7, "Negamax 递归", C_PURPLE, 8.5)
    rect(ax, 1.0, 1.3, 3.0, 0.7, "叶节点：Quiescence", C_ORANGE, 8)
    rect(ax, 6.0, 1.3, 3.0, 0.7, "叶节点：Evaluate", C_ORANGE, 8)
    rect(ax, 3.5, 0.2, 3.0, 0.7, "合法性兜底 → 输出落子", C_GREEN, 8)
    for y1, y2 in [(12.0, 11.6), (10.9, 10.1), (9.1, 8.5), (7.5, 6.9), (5.9, 5.3), (4.6, 4.2),
                   (3.5, 3.1), (2.4, 2.0)]:
        arrow(ax, (5.0, y1), (5.0, y2))
    ax.text(5.1, 10.25, "否", fontsize=8); ax.text(5.1, 8.65, "否", fontsize=8)
    ax.text(5.1, 7.05, "否", fontsize=8)
    for yy in (9.6, 8.0, 6.4):
        arrow(ax, (6.5, yy), (7.1, yy), color=C_GREEN); ax.text(6.65, yy + 0.13, "是", fontsize=8, color=C_GREEN)
    arrow(ax, (4.0, 2.4), (2.5, 2.0), color=C_ORANGE); arrow(ax, (6.0, 2.4), (7.5, 2.0), color=C_ORANGE)
    arrow(ax, (2.5, 1.3), (4.2, 0.9), color=C_ORANGE); arrow(ax, (7.5, 1.3), (5.8, 0.9), color=C_ORANGE)
    ax.set_title("图 4  AI 决策主流程", fontsize=11, pad=6)
    save(fig, "fig04_ai_flow.png")


# ----------------------------------------------------------------------
# 图 5  Alpha-Beta 剪枝示意
# ----------------------------------------------------------------------
def fig05():
    fig, ax = plt.subplots(figsize=(8.4, 5.0)); ax.set_xlim(0, 10); ax.set_ylim(-0.6, 5.6); ax.axis("off")
    ax.add_patch(Circle((5.0, 5.0), 0.34, facecolor=C_BLUE + "44", edgecolor=C_BLUE))
    ax.text(5.0, 5.0, "MAX\nα=-inf", ha="center", va="center", fontsize=7.5)
    kids = [2.0, 5.0, 8.0]
    labels = ["子树 A\n值=3", "子树 B\n值≥5", "已剪枝"]
    for x, lab in zip(kids, labels):
        color = C_RED if x == 8.0 else C_GREEN
        ax.add_patch(Circle((x, 3.3), 0.44, facecolor=color + "33", edgecolor=color))
        ax.text(x, 3.3, lab, ha="center", va="center", fontsize=7.5)
        arrow(ax, (5.0, 4.7), (x, 3.75))
    ax.plot([7.55, 8.45], [3.75, 3.75], color=C_RED, linewidth=2.2)
    ax.plot([7.55, 8.45], [2.85, 2.85], color=C_RED, linewidth=2.2)
    ax.text(8.0, 2.2, "α ≥ β：\n剩余子节点无需展开", ha="center", fontsize=8, color=C_RED)
    ax.text(3.5, 2.2, "先搜到值 5 的着法\n→ α = 5", ha="center", fontsize=8, color=C_GREEN)
    ax.text(5.0, 0.5, "剪枝正确性：被剪分支不可能改变根节点的极大极小值（式 1）",
            ha="center", fontsize=9, color=C_DARK)
    ax.set_title("图 5  Alpha-Beta 剪枝示意", fontsize=11, pad=8)
    save(fig, "fig05_alphabeta.png")


# ----------------------------------------------------------------------
# 图 6  迭代加深时间预算
# ----------------------------------------------------------------------
def fig06():
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    budget = 3.25
    spans = [(0.0, 0.02), (0.02, 0.07), (0.07, 0.20), (0.20, 0.48), (0.48, 1.05),
             (1.05, 2.10), (2.10, 3.20), (3.20, 3.55)]
    for i, (a, b) in enumerate(spans):
        over = b > budget
        ax.barh(i, b - a, left=a, height=0.62,
                color=(C_RED if over else C_BLUE), alpha=0.85)
        ax.text(b + 0.02, i, "深度 %d%s" % (i + 2, "（超时，丢弃）" if over else ""),
                va="center", fontsize=8, color=(C_RED if over else C_DARK))
    ax.axvline(budget, color=C_RED, linestyle="--", linewidth=1.3)
    ax.text(budget - 0.03, 7.7, "预算 = min(limit×0.65, 4.0) − safety", color=C_RED, fontsize=8, ha="right")
    ax.axvline(5.0, color=C_DARK, linestyle=":", linewidth=1.2)
    ax.text(5.0, -0.7, "裁判时限 5.0 s", color=C_DARK, fontsize=8, ha="center")
    ax.set_xlim(0, 5.3); ax.set_ylim(-0.6, 7.6); ax.set_yticks([])
    ax.set_xlabel("时间 (s)")
    ax.set_title("图 6  迭代加深的时间预算：完成的深度结果被保留，超时层被丢弃", fontsize=10.5)
    ax.grid(axis="x", alpha=0.3)
    save(fig, "fig06_time_budget.png")


# ----------------------------------------------------------------------
# 图 7  评估函数构成与棋型权重
# ----------------------------------------------------------------------
def fig07():
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
    parts = [("RunScore 棋型", 42000, C_BLUE), ("Immediate 即时胜势", 8000, C_ORANGE), ("Center 中心性", 900, C_GREEN)]
    bottom = 0
    for name, val, color in parts:
        axes[0].bar(["Score(B)"], [val], bottom=bottom, color=color, label=name)
        axes[0].text(0, bottom + val / 2, name + "\n≈%d" % val, ha="center", va="center", fontsize=8, color="white")
        bottom += val
    axes[0].set_ylim(0, bottom * 1.35)
    axes[0].set_title("(a) 单方评分 Score(B) 的构成（示意）")
    axes[0].set_ylabel("分值")
    axes[0].legend(fontsize=8, loc="upper right")
    k = 5
    lengths = ["L=K−1\n(活四)", "L=K−2\n(活三)", "L=K−3\n(活二)", "其他"]
    open_w = [50000, 4000, 300, 25]
    half_w = [5000, 400, 30, 2]
    x = range(len(lengths)); w = 0.38
    axes[1].bar([i - w / 2 for i in x], open_w, w, label="两端皆空（活）", color=C_BLUE)
    axes[1].bar([i + w / 2 for i in x], half_w, w, label="一端空（冲）", color=C_ORANGE)
    axes[1].set_yscale("log")
    axes[1].set_xticks(list(x)); axes[1].set_xticklabels(lengths, fontsize=8)
    axes[1].set_ylabel("权重（对数轴）")
    axes[1].set_title("(b) 棋型权重随 K 自适应（K=5 时）")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)
    for i, v in enumerate(open_w):
        axes[1].text(i - w / 2, v * 1.15, str(v), ha="center", fontsize=7.5)
    fig.suptitle("图 7  评估函数的构成与棋型权重", fontsize=11)
    fig.tight_layout()
    save(fig, "fig07_eval.png")


# ----------------------------------------------------------------------
# 图 8 ~ 图 12  实验图
# ----------------------------------------------------------------------
def fig08(exp):
    keys = list(exp["vs_random"].keys()); labels = [k.replace(",K=", ", K=") for k in keys]
    wr_b = [exp["vs_random"][k]["target_as_black"]["win_rate"] * 100 for k in keys]
    wr_w = [exp["vs_random"][k]["target_as_white"]["win_rate"] * 100 for k in keys]
    avg = [exp["vs_random"][k]["avg_move_time"] for k in keys]
    p95 = [exp["vs_random"][k]["p95_move_time"] for k in keys]
    mx = [exp["vs_random"][k]["max_move_time"] for k in keys]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1)); x = range(len(keys)); w = 0.36
    axes[0].bar([i - w / 2 for i in x], wr_b, w, label="执黑胜率", color=C_DARK)
    axes[0].bar([i + w / 2 for i in x], wr_w, w, label="执白胜率", color=C_GREY)
    axes[0].set_xticks(list(x)); axes[0].set_xticklabels(labels); axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("胜率 (%)"); axes[0].set_title("(a) 对 random_ai 的胜率（各 20 局）")
    axes[0].legend(); axes[0].grid(axis="y", alpha=0.3)
    for i, v in zip(x, wr_b):
        axes[0].text(i - w / 2, v + 1.5, "%.0f%%" % v, ha="center", fontsize=8)
    axes[1].bar([i - w for i in x], avg, w, label="平均每步", color=C_BLUE)
    axes[1].bar(list(x), p95, w, label="P95 每步", color=C_ORANGE)
    axes[1].bar([i + w for i in x], mx, w, label="最大每步", color=C_RED)
    axes[1].axhline(5.0, color=C_RED, linestyle="--", linewidth=1)
    axes[1].text(len(keys) - 0.5, 5.05, "裁判时限 5.0 s", color=C_RED, fontsize=8, ha="right")
    axes[1].set_xticks(list(x)); axes[1].set_xticklabels(labels); axes[1].set_ylabel("思考时间 (s)")
    axes[1].set_title("(b) 时间管理"); axes[1].legend(); axes[1].grid(axis="y", alpha=0.3)
    fig.suptitle("图 8  对随机 AI 的胜率与每步思考时间", fontsize=11)
    fig.tight_layout(); save(fig, "fig08_vs_random.png")


def fig09(exp):
    keys = list(exp["vs_random"].keys()); labels = [k.replace(",K=", ", K=") for k in keys]
    avg = [[g["a_stats"]["avg_time"] for g in exp["vs_random"][k]["games_raw"]] for k in keys]
    mx = [[g["a_stats"]["max_time"] for g in exp["vs_random"][k]["games_raw"]] for k in keys]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for ax, data, title in ((axes[0], avg, "(a) 每局平均每步时间"), (axes[1], mx, "(b) 每局最大每步时间")):
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.5)
        for patch in bp["boxes"]:
            patch.set_facecolor(C_BLUE + "66")
        ax.axhline(5.0, color=C_RED, linestyle="--", linewidth=1)
        ax.set_ylabel("时间 (s)"); ax.set_title(title); ax.grid(axis="y", alpha=0.3)
    fig.suptitle("图 9  40 局对随机 AI 的思考时间分布（红色虚线为 5 s 时限）", fontsize=11)
    fig.tight_layout(); save(fig, "fig09_move_time.png")


def fig10(exp):
    keys = list(exp["vs_random"].keys()); labels = [k.replace(",K=", ", K=") for k in keys]
    depth = [exp["vs_random"][k]["avg_depth"] for k in keys]
    nodes = [exp["vs_random"][k]["avg_nodes"] for k in keys]
    fig, ax = plt.subplots(figsize=(7.4, 4.0)); x = range(len(keys))
    ax.bar([i - 0.2 for i in x], depth, 0.4, label="平均完成深度", color=C_GREEN)
    ax.set_ylabel("深度", color=C_GREEN); ax.tick_params(axis="y", labelcolor=C_GREEN)
    ax.set_xticks(list(x)); ax.set_xticklabels(labels)
    ax2 = ax.twinx(); ax2.bar([i + 0.2 for i in x], nodes, 0.4, label="平均节点数", color=C_BLUE)
    ax2.set_ylabel("节点数", color=C_BLUE); ax2.tick_params(axis="y", labelcolor=C_BLUE)
    for i in x:
        ax.text(i - 0.2, depth[i] + 0.05, "%.2f" % depth[i], ha="center", fontsize=8)
        ax2.text(i + 0.2, nodes[i] + 100, "%.0f" % nodes[i], ha="center", fontsize=8)
    ax.set_title("图 10  不同配置下对随机 AI 的平均搜索深度与节点数")
    save(fig, "fig10_depth_nodes.png")


def fig11(exp):
    keys = list(exp["self_play"].keys())
    labels = [exp["self_play"][k]["config"] + "\n(%.2f s/步)" % exp["self_play"][k]["time_limit"] for k in keys]
    b = [exp["self_play"][k]["player1_wins"] for k in keys]
    w = [exp["self_play"][k]["player2_wins"] for k in keys]
    d = [exp["self_play"][k]["draws"] for k in keys]
    ln = [exp["self_play"][k]["avg_length"] for k in keys]
    fig, ax = plt.subplots(figsize=(7.2, 4.0)); x = range(len(keys))
    ax.bar(x, b, 0.5, label="先手（黑）胜", color=C_DARK)
    ax.bar(x, w, 0.5, bottom=b, label="后手（白）胜", color=C_GREY)
    ax.bar(x, d, 0.5, bottom=[b[i] + w[i] for i in x], label="和棋", color=C_ORANGE)
    for i in x:
        ax.text(i, b[i] + w[i] + d[i] + 0.08, "平均 %.1f 手" % ln[i], ha="center", fontsize=9)
    ax.set_xticks(list(x)); ax.set_xticklabels(labels); ax.set_ylabel("局数"); ax.set_ylim(0, max(b) + 1.6)
    ax.set_title("图 11  自我对战结果（每配置 6 局）"); ax.legend(); ax.grid(axis="y", alpha=0.3)
    save(fig, "fig11_selfplay.png")


def fig12(abl):
    labels = ["深度上限=1", "关闭战术延伸", "关闭置换表"]
    variant = [abl["depth1_vs_default"]["variant_wins"], abl["no_quiescence_vs_default"]["variant_wins"], abl["no_tt_vs_default"]["variant_wins"]]
    default = [abl["depth1_vs_default"]["default_wins"], abl["no_quiescence_vs_default"]["default_wins"], abl["no_tt_vs_default"]["default_wins"]]
    draws = [abl["depth1_vs_default"]["draws"], abl["no_quiescence_vs_default"]["draws"], abl["no_tt_vs_default"]["draws"]]
    fig, ax = plt.subplots(figsize=(7.6, 4.0)); x = range(len(labels)); w = 0.38
    ax.bar([i - w / 2 for i in x], variant, w, label="变体胜", color=C_ORANGE)
    ax.bar([i + w / 2 for i in x], default, w, label="默认完整版胜", color=C_BLUE)
    for i in x:
        ax.text(i - w / 2, variant[i] + 0.15, str(variant[i]), ha="center", fontsize=9)
        ax.text(i + w / 2, default[i] + 0.15, str(default[i]), ha="center", fontsize=9)
        if draws[i]:
            ax.text(i, max(variant[i], default[i]) + 0.7, "和 %d" % draws[i], ha="center", fontsize=8, color=C_GREY)
    ax.set_xticks(list(x)); ax.set_xticklabels(labels); ax.set_ylabel("胜局数 / 16 局"); ax.set_ylim(0, 18)
    ax.set_title("图 12  搜索组件消融（7x7, K=4, 0.3 s/步，每组 16 局）"); ax.legend(); ax.grid(axis="y", alpha=0.3)
    save(fig, "fig12_ablation.png")


def fig13(exp):
    keys = list(exp["vs_random"].keys()); labels = [k.replace(",K=", ", K=") for k in keys]
    data = [[g["moves"] for g in exp["vs_random"][k]["games_raw"]] for k in keys]
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.5)
    for patch in bp["boxes"]:
        patch.set_facecolor(C_GREEN + "55")
    for i, d in enumerate(data):
        xs = [i + 1] * len(d)
        ax.scatter(xs, d, s=8, color=C_DARK, alpha=0.35, zorder=3)
        ax.text(i + 1, max(d) + 0.3, "均值 %.1f" % (sum(d) / len(d)), ha="center", fontsize=8)
    ax.set_ylabel("对局手数")
    ax.set_title("图 13  不同配置对随机 AI 的对局长度分布（每配置 40 局）")
    ax.grid(axis="y", alpha=0.3)
    save(fig, "fig13_game_length.png")


def main():
    exp = load("experiments.json"); abl = load("ablation_extra.json")["ablation"]
    fig01(); fig02(); fig03(); fig04(); fig05(); fig06(); fig07()
    fig08(exp); fig09(exp); fig10(exp); fig11(exp); fig12(abl); fig13(exp)
    # 删除旧的命名
    for old in ["fig1_architecture.png", "fig2_vs_random.png", "fig3_selfplay.png",
                "fig4_ablation.png", "fig5_move_time.png", "fig6_depth_nodes.png"]:
        p = FIG / old
        if p.exists():
            p.unlink(); print("removed old", old)
    print("done")


if __name__ == "__main__":
    main()
