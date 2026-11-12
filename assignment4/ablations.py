"""
4.5 四项消融与对照实验
包含：
1. 特征消融：去掉 ca 与 thal 两列后重跑分类与回归，对比 SVM 与回归树/岭回归的变化。
2. 预处理对照：标准化 vs 不标准化在 SVM 上的差异，最优 C 漂移与树模型不需要标准化的机制解释。
3. 单次划分与五折对比：回归树以 10 个随机种子做 80/20 划分，统计 R2 极值与方差，评估单次划分风险。
4. 模型容量对照：岭回归加入二次多项式特征 (PolynomialFeatures(2))，探究小样本下增加容量的影响。
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# 确保加载本地环境
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import load_data, load_cv_splits, calc_classification_metrics, calc_regression_metrics, show_table
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures
from sklearn.svm import SVC
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.model_selection import train_test_split

SEED = 42

def run_ablations():
    print("=" * 80)
    print("4.5 四项消融与对照实验 (Ablation & Control Experiments)")
    print("=" * 80)
    
    os.makedirs("figures", exist_ok=True)
    df, X_all, y_cls, y_reg, feature_names = load_data()
    cv = load_cv_splits()
    
    # =============================================================
    # 消融 1: 特征消融 (移除 ca 与 thal)
    # =============================================================
    print("\n[消融 1] 特征消融：移除 ca 与 thal (有创/昂贵检查列)")
    print("-" * 70)
    
    keep_indices = [i for i, f in enumerate(feature_names) if f not in ["ca", "thal"]]
    keep_names = [feature_names[i] for i in keep_indices]
    X_no_cathal = X_all[:, keep_indices]
    print(f"原始特征数: {len(feature_names)} -> 剔除后特征数: {len(keep_names)} ({keep_names})")
    
    models_cls = {
        "SVM (linear, C=1)": SVC(kernel="linear", C=1.0),
        "SVM (RBF, C=1, scale)": SVC(kernel="rbf", C=1.0, gamma="scale"),
        "Decision Tree Cls (d=3)": DecisionTreeClassifier(max_depth=3, random_state=SEED),
    }
    models_reg = {
        "Linear Regression": (LinearRegression(), False),
        "Ridge (alpha=1)": (Ridge(alpha=1.0), True),
        "Regression Tree (d=3)": (DecisionTreeRegressor(max_depth=3, random_state=SEED), False),
    }
    
    def eval_cls(X_data, model, scale=True):
        pipe_steps = [("impute", SimpleImputer(strategy="median"))]
        if scale:
            pipe_steps.append(("scale", StandardScaler()))
        pipe_steps.append(("model", model))
        pipe = Pipeline(pipe_steps)
        aucs, accs = [], []
        for tr, te in cv:
            pipe.fit(X_data[tr], y_cls[tr])
            last_step = pipe.named_steps["model"]
            if hasattr(last_step, "decision_function"):
                s = pipe.decision_function(X_data[te])
            else:
                s = pipe.predict_proba(X_data[te])[:, 1]
            p = pipe.predict(X_data[te])
            m = calc_classification_metrics(y_cls[te], p, s)
            aucs.append(m["auc"])
            accs.append(m["accuracy"])
        return np.mean(aucs), np.mean(accs)

    def eval_reg(X_data, model, scale=True):
        pipe_steps = [("impute", SimpleImputer(strategy="median"))]
        if scale:
            pipe_steps.append(("scale", StandardScaler()))
        pipe_steps.append(("model", model))
        pipe = Pipeline(pipe_steps)
        r2s, maes = [], []
        for tr, te in cv:
            pipe.fit(X_data[tr], y_reg[tr])
            p = pipe.predict(X_data[te])
            m = calc_regression_metrics(y_reg[te], p)
            r2s.append(m["r2"])
            maes.append(m["mae"])
        return np.mean(r2s), np.mean(maes)

    print("\n特征消融对比表：")
    print(f"{'模型/任务':<28}{'全特征 (13)':>16}{'去掉 ca/thal (11)':>20}{'变化方向与差值':>18}")
    
    ablation_rows = []
    # 分类比较
    for name, m in models_cls.items():
        auc_full, _ = eval_cls(X_all, m, scale=True if "SVM" in name else False)
        auc_no, _ = eval_cls(X_no_cathal, m, scale=True if "SVM" in name else False)
        diff = auc_no - auc_full
        ablation_rows.append((name, "AUC", f"{auc_full:.3f}", f"{auc_no:.3f}", f"{diff:+.3f}"))
        print(f"{name:<28}{auc_full:>16.3f}{auc_no:>20.3f}{diff:>+18.3f} (AUC)")
        
    # 回归比较
    for name, (m, sc) in models_reg.items():
        r2_full, _ = eval_reg(X_all, m, scale=sc)
        r2_no, _ = eval_reg(X_no_cathal, m, scale=sc)
        diff = r2_no - r2_full
        ablation_rows.append((name, "R²", f"{r2_full:.3f}", f"{r2_no:.3f}", f"{diff:+.3f}"))
        print(f"{name:<28}{r2_full:>16.3f}{r2_no:>20.3f}{diff:>+18.3f} (R2)")

    show_table("Table 12. 特征消融", ["模型", "指标", "全特征", "去掉 ca、thal", "变化"], ablation_rows)
    for X, names in ((X_all, feature_names), (X_no_cathal, keep_names)):
        roots = []
        for train, _ in cv:
            X_train = SimpleImputer(strategy="median").fit_transform(X[train])
            tree = DecisionTreeRegressor(max_depth=3, random_state=SEED).fit(X_train, y_reg[train])
            roots.append(names[tree.tree_.feature[0]])
        print(f"{len(names)} 维回归树五个训练折的根节点特征: {', '.join(roots)}")
    
    # =============================================================
    # 消融 2: 预处理对照 (标准化 vs 不标准化)
    # =============================================================
    print("\n[消融 2] 预处理对照：标准化 vs 不标准化 (SVM 与 树模型)")
    print("-" * 70)
    
    c_list = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
    
    print(f"{'C 取值':<10}{'RBF (标准化) AUC':>18}{'RBF (不标准化) AUC':>20}{'Linear (标准化) AUC':>22}{'Linear (不标准化) AUC':>24}")
    scaling_rows = []
    
    for c_val in c_list:
        auc_rbf_sc, _ = eval_cls(X_all, SVC(kernel="rbf", C=c_val, gamma="scale"), scale=True)
        auc_rbf_un, _ = eval_cls(X_all, SVC(kernel="rbf", C=c_val, gamma="scale"), scale=False)
        auc_lin_sc, _ = eval_cls(X_all, SVC(kernel="linear", C=c_val), scale=True)
        auc_lin_un, _ = eval_cls(X_all, SVC(kernel="linear", C=c_val), scale=False)
        
        scaling_rows.append((c_val, auc_rbf_sc, auc_rbf_un, auc_lin_sc, auc_lin_un))
            
        print(f"{c_val:<10}{auc_rbf_sc:>18.3f}{auc_rbf_un:>20.3f}{auc_lin_sc:>22.3f}{auc_lin_un:>24.3f}")
        
    show_table("Table 12a. SVM 标准化对照", ["C", "RBF 标准化", "RBF 原量纲", "线性标准化", "线性原量纲"], [
        (f"{row[0]:g}", *(f"{auc:.3f}" for auc in row[1:])) for row in scaling_rows
    ])
    for i, label in enumerate(("RBF 标准化", "RBF 原量纲", "线性标准化", "线性原量纲"), 1):
        best = max(scaling_rows, key=lambda row: row[i])
        print(f"{label}最优 C={best[0]:g}，AUC={best[i]:.4f}")
    plt.figure(figsize=(7, 5))
    plt.plot(c_list, [row[1] for row in scaling_rows], marker="o", label="With StandardScaler")
    plt.plot(c_list, [row[2] for row in scaling_rows], marker="x", linestyle="--", label="Without StandardScaler")
    plt.xscale("log")
    plt.xlabel("C (log scale)")
    plt.ylabel("5-Fold ROC AUC")
    plt.title("Effect of Feature Scaling on RBF SVM")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/svm_scaling_c_drift.png", dpi=180)
    plt.close()

    # 检验树模型是否受标准化影响
    tree_m = DecisionTreeRegressor(max_depth=3, random_state=SEED)
    r2_tree_sc, _ = eval_reg(X_all, tree_m, scale=True)
    r2_tree_un, _ = eval_reg(X_all, tree_m, scale=False)
    print(f"回归树标准化检验：标准化 R2 = {r2_tree_sc:.6f} vs 不标准化 R2 = {r2_tree_un:.6f} (差值: {r2_tree_sc - r2_tree_un:.6f})")

    # =============================================================
    # 消融 3: 单次划分 vs 五折交叉验证对比
    # =============================================================
    print("\n[消融 3] 单次划分 vs 固定五折交叉验证对比 (以回归树 depth=3 为例)")
    print("-" * 70)
    
    seeds = [1, 7, 13, 21, 42, 66, 88, 123, 2024, 9999]
    single_split_r2s = []
    single_split_maes = []
    
    for s in seeds:
        X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_reg, test_size=0.2, random_state=s)
        pipe = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model", DecisionTreeRegressor(max_depth=3, random_state=SEED))
        ])
        pipe.fit(X_tr, y_tr)
        preds = pipe.predict(X_te)
        m = calc_regression_metrics(y_te, preds)
        single_split_r2s.append(m["r2"])
        single_split_maes.append(m["mae"])
        print(f"随机划分 (种子={s:<5}): 测试集 R2 = {m['r2']:>7.3f} | MAE = {m['mae']:>7.3f}")

    r2_tree_5fold, mae_tree_5fold = eval_reg(X_all, DecisionTreeRegressor(max_depth=3, random_state=SEED), scale=False)
    print("\n对比统计：")
    print(f"10 次单次划分 R2: 最小值={np.min(single_split_r2s):.3f}, 最大值={np.max(single_split_r2s):.3f}, 极差={np.max(single_split_r2s)-np.min(single_split_r2s):.3f}, 均值={np.mean(single_split_r2s):.3f}, 标准差={np.std(single_split_r2s):.3f}")
    print(f"固定五折交叉验证 R2: {r2_tree_5fold:.3f} (MAE: {mae_tree_5fold:.3f})")

    # 绘制单次划分波动对比图
    plt.figure(figsize=(7, 4.5))
    plt.scatter(range(1, 11), single_split_r2s, color="#d9534f", s=70, zorder=3, label="Single 80/20 Split (10 Seeds)")
    plt.axhline(y=r2_tree_5fold, color="#0275d8", linestyle="-", lw=2, label=f"Fixed 5-Fold CV R2 ({r2_tree_5fold:.3f})")
    plt.axhline(y=np.mean(single_split_r2s), color="orange", linestyle="--", lw=1.5, label=f"Single Splits Mean ({np.mean(single_split_r2s):.3f})")
    plt.fill_between([0, 11], [np.min(single_split_r2s)]*2, [np.max(single_split_r2s)]*2, color="#d9534f", alpha=0.1, label="Single Split Range")
    plt.xlim(0.5, 10.5)
    plt.xticks(range(1, 11), [f"S{s}" for s in seeds])
    plt.xlabel("Random Seed Index")
    plt.ylabel("R2 Score")
    plt.title("High Variance of Single Train/Test Split vs Robust 5-Fold CV")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/split_variance.png", dpi=180)
    plt.close()
    print("划分方差对比图已保存至 figures/split_variance.png")

    # =============================================================
    # 消融 4: 模型容量对照 (多项式特征 + 强正则化)
    # =============================================================
    print("\n[消融 4] 模型容量对照：多项式特征 (PolynomialFeatures(2)) vs 线性特征")
    print("-" * 70)
    
    alphas_poly = [0.1, 1.0, 10.0, 100.0, 1000.0]
    
    print(f"{'alpha':<10}{'原始特征 (13维) R2':>22}{'二次多项式特征 (104维) R2':>28}{'差值':>10}")
    poly_rows = []
    for a in alphas_poly:
        p_raw = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=a))
        ])
        p_poly = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=a))
        ])
        r2_raw_list = []
        r2_poly_list = []
        for tr, te in cv:
            p_raw.fit(X_all[tr], y_reg[tr])
            r2_raw_list.append(calc_regression_metrics(y_reg[te], p_raw.predict(X_all[te]))["r2"])
            p_poly.fit(X_all[tr], y_reg[tr])
            r2_poly_list.append(calc_regression_metrics(y_reg[te], p_poly.predict(X_all[te]))["r2"])
        r2_r = np.mean(r2_raw_list)
        r2_p = np.mean(r2_poly_list)
        print(f"{a:<10}{r2_r:>22.3f}{r2_p:>28.3f}{r2_p - r2_r:>+10.3f}")

        poly_rows.append((f"{a:g}", f"{r2_r:.3f}", f"{r2_p:.3f}", f"{r2_p-r2_r:+.3f}"))
    show_table("Table 12b. 二次特征消融", ["alpha", "线性特征 R²", "二次特征 R²", "变化"], poly_rows)

def run_extended_ablations_and_consistency():
    from scipy.stats import spearmanr, pearsonr
    df, X_all, y_cls, y_reg, feature_names = load_data()
    cv = load_cv_splits()

    # =============================================================
    # 扩展对照 5: 离散非等距特征 One-Hot 编码对照
    # =============================================================
    print("\n[扩展对照 5] 离散编码特征 One-Hot 编码对照 (cp, restecg, slope, thal)")
    print("-" * 70)
    from classify import build_svm_pipeline, evaluate_cv
    from regress import build_reg_pipeline, evaluate_reg_cv

    cat_cols = [feature_names.index(name) for name in ("cp", "restecg", "slope", "thal")]
    def encoded_pipeline(model):
        categories = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        numeric = SimpleImputer(strategy="median")
        prep = ColumnTransformer([("categorical", categories, cat_cols)], remainder=numeric)
        return Pipeline([("encode", prep), ("scale", StandardScaler()), ("model", model)])

    acc_13, _, _, _ = evaluate_cv(build_svm_pipeline("linear", C=0.01), X_all, y_cls, cv)
    acc_22, _, _, _ = evaluate_cv(encoded_pipeline(SVC(kernel="linear", C=0.01)), X_all, y_cls, cv)
    rows = [("线性 SVM，C=0.01", "Accuracy / AUC",
             f"{acc_13['accuracy']:.3f} / {acc_13['auc']:.3f}",
             f"{acc_22['accuracy']:.3f} / {acc_22['auc']:.3f}")]
    for alpha in (10.0, 30.0):
        raw, _, _ = evaluate_reg_cv(build_reg_pipeline(Ridge(alpha=alpha)), X_all, y_reg, cv)
        encoded, _, _ = evaluate_reg_cv(encoded_pipeline(Ridge(alpha=alpha)), X_all, y_reg, cv)
        rows.append((f"Ridge，alpha={alpha:g}", "R² / MAE", f"{raw['r2']:.3f} / {raw['mae']:.3f}",
                     f"{encoded['r2']:.3f} / {encoded['mae']:.3f}"))
    show_table("Table 13. 折内独热编码对照", ["模型", "指标", "原始编码", "折内独热编码"], rows)

    # =============================================================
    # 一致性自检 6: Task A 与 Task B 特征权重定量对比
    # =============================================================
    print("\n[一致性自检 6] 分类 (SVM Linear) 与回归 (Ridge) 特征权重定量一致性")
    print("-" * 70)
    X_s = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X_all))
    svm_m = SVC(kernel="linear", C=0.01).fit(X_s, y_cls)
    w_svm = svm_m.coef_[0]
    ridge_m = Ridge(alpha=10.0).fit(X_s, y_reg)
    w_ridge = ridge_m.coef_

    r_p, _ = pearsonr(np.abs(w_svm), np.abs(w_ridge))
    r_s, _ = spearmanr(np.abs(w_svm), np.abs(w_ridge))
    print(f"绝对权重相关性: Pearson r = {r_p:.4f}, Spearman rho = {r_s:.4f}")

    # 归一化便于同图展示
    w_svm_norm = w_svm / np.max(np.abs(w_svm))
    w_ridge_norm = w_ridge / np.max(np.abs(w_ridge))
    order = np.argsort(np.abs(w_ridge_norm))

    plt.figure(figsize=(8.5, 5.5))
    y_pos = np.arange(len(feature_names))
    height = 0.36
    plt.barh(y_pos + height/2, w_svm_norm[order], height=height, color="#0275d8", alpha=0.85, label="Task A: SVM Linear (C=0.01) Normalized w")
    plt.barh(y_pos - height/2, w_ridge_norm[order], height=height, color="#d9534f", alpha=0.85, label="Task B: Ridge (alpha=10) Normalized w")
    plt.yticks(y_pos, [feature_names[i] for i in order])
    plt.axvline(0, color="black", lw=0.8)
    plt.xlabel("Normalized Standardized Weight (w / max|w|)")
    plt.title(f"Cross-Task Feature Importance Consistency (Spearman rho = {r_s:.3f})")
    plt.grid(axis="x", linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig("figures/task_consistency_weights.png", dpi=180)
    plt.close()
    print("任务一致性权重对比图已保存至 figures/task_consistency_weights.png")

if __name__ == "__main__":
    run_ablations()
    run_extended_ablations_and_consistency()
