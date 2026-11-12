"""
生成学术报告中用于解释算法数学原理与几何机制的示意图：
1. figures/fig_scheme_svm_rbf.png       : SVM 间隔约束与 RBF 核 gamma 过拟合几何机制
2. figures/fig_scheme_ridge_lasso.png   : L2 (Ridge) vs L1 (Lasso) 正则化几何稀疏性原理
3. figures/fig_scheme_tree_pruning.png  : 回归树阶梯近似与深层叶节点方差爆炸机制
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon

def draw_svm_rbf_diagram():
    np.random.seed(42)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))

    # 构造二维示意数据
    X_pos = np.array([[2.2, 2.5], [2.8, 2.0], [3.2, 3.0], [2.5, 3.3], [3.5, 2.4], [1.8, 2.8]])
    X_neg = np.array([[0.8, 1.0], [1.2, 0.5], [1.5, 1.4], [0.6, 1.6], [1.8, 0.8], [2.7, 2.5]]) # 含一个混入正类区的噪声点

    # (a) 线性核与软间隔 C
    ax = axes[0]
    ax.scatter(X_pos[:, 0], X_pos[:, 1], c="#d9534f", s=60, edgecolors="k", label="Positive (num>0)", zorder=4)
    ax.scatter(X_neg[:, 0], X_neg[:, 1], c="#0275d8", s=60, edgecolors="k", label="Negative (num=0)", zorder=4)
    xx = np.linspace(0.2, 3.8, 100)
    # 线性超平面 w^T x + b = 0 -> y = -0.9x + 3.6
    yy = -0.9 * xx + 3.6
    yy_up = yy + 0.55
    yy_dn = yy - 0.55
    ax.plot(xx, yy, "k-", lw=2, label="Hyperplane w^T x + b = 0")
    ax.plot(xx, yy_up, "k--", lw=1.2, alpha=0.7, label="Margin (0 < alpha_i < C)")
    ax.plot(xx, yy_dn, "k--", lw=1.2, alpha=0.7)
    ax.fill_between(xx, yy_dn, yy_up, color="gray", alpha=0.12)
    # 标出支持向量与越界样本
    ax.scatter([1.8, 2.3], [2.8, 1.3], s=180, facecolors="none", edgecolors="#f0ad4e", lw=2, zorder=5, label="Support Vectors")
    ax.annotate("Slack xi_i > 0\n(alpha_i = C)", xy=(2.7, 2.5), xytext=(2.4, 0.45),
                arrowprops=dict(arrowstyle="->", color="#f0ad4e", lw=1.5), fontsize=8.5, fontweight="bold")
    ax.set_title("(a) Linear SVM & Soft Margin (Slide 10)", fontsize=10, fontweight="bold")
    ax.set_xlim(0.2, 3.8)
    ax.set_ylim(0.1, 3.8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="upper left", fontsize=7.5, framealpha=0.9)

    # (b) 适中 gamma (平滑边界)
    ax = axes[1]
    gx, gy = np.meshgrid(np.linspace(0.2, 3.8, 150), np.linspace(0.1, 3.8, 150))
    grid = np.c_[gx.ravel(), gy.ravel()]
    def rbf_score(pts, gamma):
        s = np.zeros(len(pts))
        for p in X_pos:
            s += np.exp(-gamma * np.sum((pts - p)**2, axis=1))
        for p in X_neg:
            s -= np.exp(-gamma * np.sum((pts - p)**2, axis=1))
        return s.reshape(gx.shape)

    Z_mod = rbf_score(grid, gamma=0.8)
    ax.contourf(gx, gy, Z_mod, levels=[-10, 0, 10], colors=["#0275d8", "#d9534f"], alpha=0.18)
    ax.contour(gx, gy, Z_mod, levels=[0], colors="k", linewidths=2)
    ax.scatter(X_pos[:, 0], X_pos[:, 1], c="#d9534f", s=60, edgecolors="k", zorder=4)
    ax.scatter(X_neg[:, 0], X_neg[:, 1], c="#0275d8", s=60, edgecolors="k", zorder=4)
    ax.set_title("(b) RBF Kernel: Moderate gamma (Smooth)", fontsize=10, fontweight="bold")
    ax.set_xlim(0.2, 3.8)
    ax.set_ylim(0.1, 3.8)
    ax.set_xticks([])
    ax.set_yticks([])

    # (c) 过大 gamma (孤岛碎裂)
    ax = axes[2]
    Z_high = rbf_score(grid, gamma=18.0)
    ax.contourf(gx, gy, Z_high, levels=[-10, 0, 10], colors=["#0275d8", "#d9534f"], alpha=0.18)
    ax.contour(gx, gy, Z_high, levels=[0], colors="k", linewidths=1.8)
    ax.scatter(X_pos[:, 0], X_pos[:, 1], c="#d9534f", s=60, edgecolors="k", zorder=4)
    ax.scatter(X_neg[:, 0], X_neg[:, 1], c="#0275d8", s=60, edgecolors="k", zorder=4)
    ax.annotate("Isolated Islands\n(1-NN Overfitting)", xy=(2.7, 2.5), xytext=(2.1, 0.45),
                arrowprops=dict(arrowstyle="->", color="black", lw=1.2), fontsize=8.5, fontweight="bold")
    ax.set_title("(c) RBF Kernel: Large gamma (Slide 15)", fontsize=10, fontweight="bold")
    ax.set_xlim(0.2, 3.8)
    ax.set_ylim(0.1, 3.8)
    ax.set_xticks([])
    ax.set_yticks([])

    plt.tight_layout()
    plt.savefig("figures/fig_scheme_svm_rbf.png", dpi=180)
    plt.close()

def draw_ridge_lasso_diagram():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))

    w1 = np.linspace(-2.2, 2.8, 300)
    w2 = np.linspace(-2.2, 2.8, 300)
    W1, W2 = np.meshgrid(w1, w2)
    # 椭球残差等高线，中心在 OLS 解 (1.6, 1.4)
    w1_ols, w2_ols = 1.6, 1.4
    Z = 1.8 * (W1 - w1_ols)**2 + 0.8 * (W2 - w2_ols)**2 + 0.9 * (W1 - w1_ols) * (W2 - w2_ols)
    levels = [0.4, 1.2, 2.35, 3.8, 5.5]

    # (a) Ridge (L2 球)
    ax = axes[0]
    ax.axhline(0, color="gray", lw=0.8)
    ax.axvline(0, color="gray", lw=0.8)
    cs = ax.contour(W1, W2, Z, levels=levels, colors="#d9534f", linewidths=1.3, linestyles="-")
    circle = Circle((0, 0), radius=1.0, facecolor="#0275d8", alpha=0.22, edgecolor="#0275d8", lw=2, label="L2 Constraint: ||w||_2^2 <= t")
    ax.add_patch(circle)
    ax.scatter([w1_ols], [w2_ols], color="black", s=50, zorder=5)
    ax.text(w1_ols + 0.08, w2_ols + 0.08, "OLS (w_hat)", fontsize=9, fontweight="bold")
    # 切点示意
    ax.scatter([0.62], [0.78], color="#0275d8", edgecolors="k", s=70, zorder=6)
    ax.annotate("Tangent Point:\nBoth w1, w2 != 0\n(No Sparsity)", xy=(0.62, 0.78), xytext=(-1.9, 1.6),
                arrowprops=dict(arrowstyle="->", color="#0275d8", lw=1.5), fontsize=8.5, fontweight="bold")
    ax.set_title("(a) Ridge Regression (L2 Penalty, Slide 27)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("w1 (Feature 1 Coefficient)")
    ax.set_ylabel("w2 (Feature 2 Coefficient)")
    ax.set_xlim(-2.1, 2.6)
    ax.set_ylim(-1.8, 2.5)
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=8)

    # (b) Lasso (L1 菱形)
    ax = axes[1]
    ax.axhline(0, color="gray", lw=0.8)
    ax.axvline(0, color="gray", lw=0.8)
    Z_lasso = 2.0 * (W1 - 1.2)**2 + 0.7 * (W2 - 1.8)**2
    ax.contour(W1, W2, Z_lasso, levels=[0.5, 1.4, 2.88, 4.8], colors="#d9534f", linewidths=1.3)
    diamond = Polygon([[1, 0], [0, 1], [-1, 0], [0, -1]], closed=True, facecolor="#5cb85c", alpha=0.25, edgecolor="#5cb85c", lw=2, label="L1 Constraint: ||w||_1 <= t")
    ax.add_patch(diamond)
    ax.scatter([1.2], [1.8], color="black", s=50, zorder=5)
    ax.text(1.28, 1.85, "OLS (w_hat)", fontsize=9, fontweight="bold")
    # 尖角交点 (0, 1)
    ax.scatter([0.0], [1.0], color="#5cb85c", edgecolors="k", s=70, zorder=6)
    ax.annotate("Corner Intersection:\nw1 = 0 exactly!\n(Variable Selection)", xy=(0.0, 1.0), xytext=(-1.9, 1.6),
                arrowprops=dict(arrowstyle="->", color="#385723", lw=1.5), fontsize=8.5, fontweight="bold")
    ax.set_title("(b) Lasso Regression (L1 Penalty, Slide 28)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("w1 (Feature 1 Coefficient)")
    ax.set_ylabel("w2 (Feature 2 Coefficient)")
    ax.set_xlim(-2.1, 2.6)
    ax.set_ylim(-1.8, 2.5)
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    plt.savefig("figures/fig_scheme_ridge_lasso.png", dpi=180)
    plt.close()

def draw_tree_pruning_diagram():
    np.random.seed(7)
    x = np.linspace(0, 4, 80)
    y_true = 0.85 * x + 0.2
    y_obs = y_true + np.random.normal(0, 0.55, size=len(x))
    # 加入一个高危离群点 (如样本 #211)
    y_obs[65] = 4.0

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # (a) 浅层树 (depth=2/3) 稳健均值
    ax = axes[0]
    ax.scatter(x, y_obs, c="gray", alpha=0.6, s=28, label="Training Samples (n_leaf ~ 20-30)")
    ax.plot(x, y_true, "k--", lw=1.5, label="True Linear Trend (num ~ X)")
    # 模拟 4 段阶梯
    bins = [0, 1, 2, 3, 4.01]
    for i in range(4):
        mask = (x >= bins[i]) & (x < bins[i+1])
        val = np.mean(y_obs[mask])
        ax.hlines(val, bins[i], bins[i+1], colors="#0275d8", lw=2.8, label="Pruned Tree (d=3)" if i == 0 else None)
        if i < 3:
            ax.vlines(bins[i+1], val, np.mean(y_obs[(x >= bins[i+1]) & (x < bins[i+2])]), colors="#0275d8", lw=1.2, linestyles=":")
    ax.set_title("(a) Controlled Depth (d=3): Low Leaf Variance", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Clinical Risk Score (e.g., ca / oldpeak)")
    ax.set_ylabel("Predicted Severity (num)")
    ax.set_ylim(-0.6, 4.6)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", fontsize=8.5)

    # (b) 深层过拟合树 (n_leaf -> 1, 方差爆炸)
    ax = axes[1]
    ax.scatter(x, y_obs, c="gray", alpha=0.6, s=28, label="Training Samples (n_leaf = 1-2)")
    ax.plot(x, y_true, "k--", lw=1.5, label="True Linear Trend")
    # 模拟 25 段高频阶梯追踪噪声
    bins_deep = np.linspace(0, 4.01, 26)
    for i in range(25):
        mask = (x >= bins_deep[i]) & (x < bins_deep[i+1])
        if np.any(mask):
            val = np.mean(y_obs[mask])
            ax.hlines(val, bins_deep[i], bins_deep[i+1], colors="#d9534f", lw=2.2, label="Unpruned Deep Tree" if i == 0 else None)
    ax.annotate("Variance Explosion\n(n_leaf = 1 -> Var = sigma^2/n)\nSevere Outlier Penalty on R2",
                xy=(x[65], y_obs[65]), xytext=(0.4, 3.65),
                arrowprops=dict(arrowstyle="->", color="#d9534f", lw=1.6), fontsize=8.5, fontweight="bold", color="#b52b27")
    ax.set_title("(b) Unpruned Deep Tree: Step-Function Overfitting", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Clinical Risk Score")
    ax.set_ylabel("Predicted Severity (num)")
    ax.set_ylim(-0.6, 4.6)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig("figures/fig_scheme_tree_pruning.png", dpi=180)
    plt.close()

def generate_all_diagrams():
    os.makedirs("figures", exist_ok=True)
    draw_svm_rbf_diagram()
    draw_ridge_lasso_diagram()
    draw_tree_pruning_diagram()
    print("3 张算法原理机制示意图已生成至 figures/ 目录。")

if __name__ == "__main__":
    generate_all_diagrams()
