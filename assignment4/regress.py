"""
Task B: 回归实验 (回归树 vs 岭回归 / Lasso)
包含：
1. 回归树预剪枝 (max_depth 扫描：叶节点数、深度、R2、MAE、RMSE 与机制解释)
2. 回归树后剪枝 (ccp_alpha 代价复杂度剪枝、结构可视化与临床前两层分裂解释)
3. 预剪枝 vs 后剪枝机制对比与 Slide 20 论断检验
4. 岭回归与 Lasso 的正则化强度 alpha 扫描与特征系数路径
5. 检验 Slide 27/28 论断 (系数稀疏性与全零常数退化)
6. 13 个特征相关性热力图与共线性讨论
7. 指标冲突深度剖析 (R2 vs MAE 排序逆序与真实样本误差贡献分析)
8. 回归结果总表（基线、最优、朴素均值参考线）
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 确保加载本地环境
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import load_data, load_cv_splits, calc_regression_metrics, show_table
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor, plot_tree

SEED = 42

def build_reg_pipeline(model, scale=True):
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)

def evaluate_reg_cv(pipe, X, y, cv):
    fold_metrics = []
    all_preds = np.zeros(len(y), dtype=float)
    
    for train_idx, test_idx in cv:
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te, y_te = X[test_idx], y[test_idx]
        pipe.fit(X_tr, y_tr)
        
        preds = pipe.predict(X_te)
        all_preds[test_idx] = preds
        
        m = calc_regression_metrics(y_te, preds)
        fold_metrics.append(m)
        
    avg_m = {
        "r2": np.mean([m["r2"] for m in fold_metrics]),
        "mae": np.mean([m["mae"] for m in fold_metrics]),
        "rmse": np.sqrt(np.mean([(m["rmse"] ** 2) for m in fold_metrics])),
    }
    pooled_m = calc_regression_metrics(y, all_preds)
    return avg_m, pooled_m, all_preds

def run_task_b():
    print("=" * 80)
    print("Task B: 医学数据回归实验 (回归树 vs 岭回归 / Lasso)")
    print("=" * 80)
    
    os.makedirs("figures", exist_ok=True)
    df, X, _, y, feature_names = load_data()
    cv = load_cv_splits()
    
    # -------------------------------------------------------------
    # 1. 回归树预剪枝 (max_depth 扫描)
    # -------------------------------------------------------------
    print("\n--- 1. 回归树预剪枝 (max_depth 扫描) ---")
    depth_candidates = [*range(1, 11), None]
    depth_labels = [str(depth) for depth in depth_candidates]
    
    tree_depth_results = []
    depth_predictions = {}
    
    for d in depth_candidates:
        tree = DecisionTreeRegressor(max_depth=d, random_state=SEED)
        pipe = build_reg_pipeline(tree, scale=False)
        avg_m, _, preds = evaluate_reg_cv(pipe, X, y, cv)
        depth_predictions[d] = preds
        
        # 统计在全集拟合下的叶节点数与深度
        pipe.fit(X, y)
        actual_tree = pipe.named_steps["model"]
        n_leaves = actual_tree.get_n_leaves()
        actual_depth = actual_tree.get_depth()
        
        res = {
            "max_depth": d,
            "median_leaf_size": np.median(actual_tree.tree_.n_node_samples[actual_tree.tree_.children_left == -1]),
            "actual_depth": actual_depth,
            "n_leaves": n_leaves,
            "r2": avg_m["r2"],
            "mae": avg_m["mae"],
            "rmse": avg_m["rmse"],
        }
        tree_depth_results.append(res)
        print(f"max_depth={str(d):<5} | 叶节点数: {n_leaves:<3} | 实际深度: {actual_depth:<2} | R2: {avg_m['r2']:>7.3f} | MAE: {avg_m['mae']:>7.3f} | RMSE: {avg_m['rmse']:>7.3f}")

    # 绘制预剪枝扫描曲线
    depth_plot_x = list(range(1, len(depth_candidates) + 1))
    r2_vals = [r["r2"] for r in tree_depth_results]
    mae_vals = [r["mae"] for r in tree_depth_results]
    rmse_vals = [r["rmse"] for r in tree_depth_results]
    
    plt.figure(figsize=(8, 5))
    plt.plot(depth_plot_x, r2_vals, marker="o", color="#d9534f", lw=2, label="5-Fold CV R2")
    plt.plot(depth_plot_x, mae_vals, marker="s", color="#0275d8", lw=2, label="5-Fold CV MAE")
    plt.plot(depth_plot_x, rmse_vals, marker="^", color="#5cb85c", lw=2, label="5-Fold CV RMSE")
    plt.xticks(depth_plot_x, depth_labels)
    plt.xlabel("max_depth constraint")
    plt.ylabel("Metric Value")
    plt.title("Pre-pruning: Regression Tree Performance vs max_depth")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/tree_depth_scan.png", dpi=180)
    plt.close()
    print("预剪枝扫描曲线已保存至 figures/tree_depth_scan.png")

    # -------------------------------------------------------------
    # 2. 回归树后剪枝 (ccp_alpha 代价复杂度剪枝)
    # -------------------------------------------------------------
    print("\n--- 2. 回归树后剪枝 (ccp_alpha 扫描) ---")
    # 每个测试折的剪枝候选仅由对应训练折的剪枝路径产生。
    def pruning_path(X_train, y_train):
        fitted = SimpleImputer(strategy="median").fit_transform(X_train)
        tree = DecisionTreeRegressor(random_state=SEED)
        return tree.cost_complexity_pruning_path(fitted, y_train).ccp_alphas

    def alpha_at(path, fraction):
        return float(path[round(fraction * (len(path) - 1))])

    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(X)
    full_path = pruning_path(X, y)
    fold_paths = [pruning_path(X[tr], y[tr]) for tr, _ in cv]
    pruning_results = []
    for fraction in (0, 0.25, 0.5, 0.65, 0.75, 0.85, 0.9, 0.93, 0.95, 0.97, 0.99, 1):
        fold_metrics = []
        fold_alphas = []
        for (tr, te), path in zip(cv, fold_paths):
            alpha = alpha_at(path, fraction)
            fold_alphas.append(alpha)
            model = build_reg_pipeline(DecisionTreeRegressor(ccp_alpha=alpha, random_state=SEED), scale=False)
            model.fit(X[tr], y[tr])
            fold_metrics.append(calc_regression_metrics(y[te], model.predict(X[te])))
        alpha = alpha_at(full_path, fraction)
        fitted_tree = DecisionTreeRegressor(ccp_alpha=alpha, random_state=SEED).fit(X_imputed, y)
        pruning_results.append({
            "fraction": fraction, "alpha": alpha, "fold_alpha": np.median(fold_alphas),
            "leaves": fitted_tree.get_n_leaves(), "depth": fitted_tree.get_depth(),
            "r2": np.mean([m["r2"] for m in fold_metrics]),
            "mae": np.mean([m["mae"] for m in fold_metrics]),
            "rmse": np.sqrt(np.mean([m["rmse"] ** 2 for m in fold_metrics])),
        })
    best_pruned = max(pruning_results, key=lambda result: result["r2"])
    show_table("Table 9. 回归树预剪枝扫描", ["max_depth", "实际树深", "叶数", "叶内样本数中位数", "R²", "MAE", "RMSE"], [
        (r["max_depth"], r["actual_depth"], r["n_leaves"], f"{r['median_leaf_size']:g}",
         f"{r['r2']:.3f}", f"{r['mae']:.3f}", f"{r['rmse']:.3f}")
        for r in tree_depth_results
    ])
    show_table("Table 9a. 回归树代价复杂度剪枝", ["路径位置", "五折 alpha 中位数", "全表 alpha", "全表树深", "全表叶数", "R²", "MAE", "RMSE"], [
        (f"{r['fraction']:.0%}", f"{r['fold_alpha']:.6f}", f"{r['alpha']:.6f}",
         r["depth"], r["leaves"], f"{r['r2']:.3f}", f"{r['mae']:.3f}", f"{r['rmse']:.3f}")
        for r in pruning_results
    ])

    plt.figure(figsize=(15, 8))
    vis_tree = DecisionTreeRegressor(ccp_alpha=best_pruned["alpha"], random_state=SEED).fit(X_imputed, y)
    plot_tree(vis_tree, feature_names=feature_names, filled=True)
    plt.title(f"Post-pruned Regression Tree (path position {best_pruned['fraction']:.0%}, alpha={best_pruned['alpha']:.5f})")
    plt.tight_layout()
    plt.savefig("figures/tree_pruned.png", dpi=180)
    plt.close()
    tree = vis_tree.tree_
    for node in (0, tree.children_left[0], tree.children_right[0]):
        left, right = tree.children_left[node], tree.children_right[node]
        if left != -1:
            print(f"剪枝树节点 {node}: {feature_names[tree.feature[node]]} <= {tree.threshold[node]:.3f}，"
                  f"左右子节点均值 {tree.value[left].item():.3f} / {tree.value[right].item():.3f}")

    # -------------------------------------------------------------
    # 3. 岭回归与 Lasso 扫描 (alpha 跨数个数量级)
    # -------------------------------------------------------------
    print("\n--- 3. 岭回归与 Lasso 的 alpha 扫描与特征系数路径 ---")
    alphas_log = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 30.0, 100.0, 1000.0]
    
    ridge_coefs = []
    lasso_coefs = []
    ridge_metrics = {}
    lasso_metrics = {}
    
    # 预先标准化以提取稳定系数
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)
    
    for a in alphas_log:
        r_model = Ridge(alpha=a)
        r_pipe = build_reg_pipeline(r_model, scale=True)
        r_avg, _, _ = evaluate_reg_cv(r_pipe, X, y, cv)
        r_model.fit(X_scaled, y)
        ridge_coefs.append(r_model.coef_)
        ridge_metrics[a] = r_avg
        
        l_model = Lasso(alpha=a)
        l_pipe = build_reg_pipeline(l_model, scale=True)
        l_avg, _, _ = evaluate_reg_cv(l_pipe, X, y, cv)
        l_model.fit(X_scaled, y)
        lasso_coefs.append(l_model.coef_)
        lasso_metrics[a] = l_avg
        
        n_zero_lasso = np.count_nonzero(l_model.coef_ == 0)
        print(f"alpha={a:<8.4f} | Ridge R2={r_avg['r2']:.4f} | Lasso R2={l_avg['r2']:.4f} (Lasso 零系数个数: {n_zero_lasso}/13)")

    ridge_coefs = np.array(ridge_coefs)
    lasso_coefs = np.array(lasso_coefs)

    ols_coef = LinearRegression().fit(X_scaled, y).coef_
    show_table("Table 10. 标准化回归系数", ["特征", "OLS", "Ridge 10", "Ridge 30", "Lasso 0.01", "Lasso 0.1"], [
        (name, *(f"{column[i]:+.4f}" if column[i] else "0.0000" for column in (
            ols_coef,
            ridge_coefs[alphas_log.index(10.0)], ridge_coefs[alphas_log.index(30.0)],
            lasso_coefs[alphas_log.index(0.01)], lasso_coefs[alphas_log.index(0.1)],
        )))
        for i, name in enumerate(feature_names)
    ])
    show_table("Table 10a. 正则化强度扫描", ["alpha", "Ridge R²", "Lasso R²", "Ridge 零系数", "Lasso 零系数"], [
        (f"{a:g}", f"{ridge_metrics[a]['r2']:.4f}", f"{lasso_metrics[a]['r2']:.4f}",
         np.count_nonzero(ridge_coefs[i] == 0), np.count_nonzero(lasso_coefs[i] == 0))
        for i, a in enumerate(alphas_log)
    ])

    # 绘制 Ridge 系数路径
    plt.figure(figsize=(9, 5.5))
    for j in range(len(feature_names)):
        plt.plot(alphas_log, ridge_coefs[:, j], marker="o", label=feature_names[j])
    plt.xscale("log")
    plt.xlabel("Regularization Strength alpha (log scale)")
    plt.ylabel("Standardized Coefficient")
    plt.title("Ridge Regression: Coefficient Shrinkage Path (Slide 27 Verification)")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(bbox_to_anchor=(1.04, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig("figures/ridge_coef_path.png", dpi=180)
    plt.close()
    print("Ridge 系数路径图已保存至 figures/ridge_coef_path.png")

    # 绘制 Lasso 系数路径
    plt.figure(figsize=(9, 5.5))
    for j in range(len(feature_names)):
        plt.plot(alphas_log, lasso_coefs[:, j], marker="s", label=feature_names[j])
    plt.xscale("log")
    plt.xlabel("Regularization Strength alpha (log scale)")
    plt.ylabel("Standardized Coefficient")
    plt.title("Lasso Regression: Feature Selection & Shrinkage Path (Slide 28 Verification)")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(bbox_to_anchor=(1.04, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig("figures/lasso_coef_path.png", dpi=180)
    plt.close()
    print("Lasso 系数路径图已保存至 figures/lasso_coef_path.png")

    # -------------------------------------------------------------
    # 4. 特征相关性结构热力图 (共线性分析)
    # -------------------------------------------------------------
    corr = pd.DataFrame(X_imputed, columns=feature_names).corr()
    pairs = corr.abs().where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
    first, second = pairs.idxmax()
    print(f"绝对值最高的特征相关: {first}, {second}, Pearson r={corr.loc[first, second]:.4f}")
    plt.figure(figsize=(9, 7.5))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(label="Pearson Correlation")
    plt.xticks(np.arange(len(feature_names)), feature_names, rotation=45, ha="right")
    plt.yticks(np.arange(len(feature_names)), feature_names)
    for i in range(len(feature_names)):
        for j in range(len(feature_names)):
            val = corr.iloc[i, j]
            color = "white" if abs(val) > 0.4 else "black"
            plt.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=7)
    plt.title("Cleveland Dataset 13 Features Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("figures/feature_correlation.png", dpi=180)
    plt.close()
    print("特征相关性热力图已保存至 figures/feature_correlation.png")

    # 比较两套排序并计算重尾残差对总误差的贡献。
    best_depth = max(tree_depth_results, key=lambda result: result["r2"])
    best_depth_mae = min(tree_depth_results, key=lambda result: result["mae"])
    print("树深按 R² 降序:", [r["max_depth"] for r in sorted(tree_depth_results, key=lambda r: -r["r2"])])
    print("树深按 MAE 升序:", [r["max_depth"] for r in sorted(tree_depth_results, key=lambda r: r["mae"])])
    for depth in dict.fromkeys((best_depth["max_depth"], best_depth_mae["max_depth"])):
        preds = depth_predictions[depth]
        error = np.abs(y - preds)
        squared = error ** 2
        large = error > 1.0
        worst = np.argmax(squared)
        print(f"树深 {depth}: 绝对误差>1 的样本 {large.sum()}/{len(y)} ({large.mean():.1%})，"
              f"占平方误差 {squared[large].sum() / squared.sum():.1%}，"
              f"占绝对误差 {error[large].sum() / error.sum():.1%}。"
              f"最大残差样本索引 {worst}: 标签 {y[worst]:g}，预测 {preds[worst]:.3f}，平方误差 {squared[worst]:.3f}。")

    best_ridge = max(ridge_metrics, key=lambda a: ridge_metrics[a]["r2"])
    best_lasso = max(lasso_metrics, key=lambda a: lasso_metrics[a]["r2"])
    naive, _, _ = evaluate_reg_cv(DummyRegressor(strategy="mean"), X, y, cv)
    baseline_tree = next(r for r in tree_depth_results if r["max_depth"] == 3)
    ols, _, _ = evaluate_reg_cv(build_reg_pipeline(LinearRegression(), scale=False), X, y, cv)

    def summary(metrics):
        return " / ".join(f"{metrics[k]:.3f}" for k in ("r2", "mae", "rmse"))

    show_table("Table 11. Task B 回归总表", ["模型", "基线（固定超参）", "扫描最优（按 R²）", "ΔR² 对比均值参考"], [
        ("线性回归（参考）", summary(ols), "—", f"{ols['r2'] - naive['r2']:+.3f}"),
        ("Ridge", f"alpha=1，{summary(ridge_metrics[1.0])}", f"alpha={best_ridge:g}，{summary(ridge_metrics[best_ridge])}", f"{ridge_metrics[best_ridge]['r2'] - naive['r2']:+.3f}"),
        ("Lasso", f"alpha=0.01，{summary(lasso_metrics[0.01])}", f"alpha={best_lasso:g}，{summary(lasso_metrics[best_lasso])}", f"{lasso_metrics[best_lasso]['r2'] - naive['r2']:+.3f}"),
        ("回归树（预剪枝）", f"max_depth=3，{summary(baseline_tree)}", f"max_depth={best_depth['max_depth']}，{summary(best_depth)}", f"{best_depth['r2'] - naive['r2']:+.3f}"),
        ("回归树（后剪枝）", f"路径起点，{summary(pruning_results[0])}", f"路径位置 {best_pruned['fraction']:.0%}，{summary(best_pruned)}", f"{best_pruned['r2'] - naive['r2']:+.3f}"),
        ("朴素参考（各折训练集均值）", summary(naive), "—", "—"),
    ])
    return best_ridge


if __name__ == "__main__":
    run_task_b()
