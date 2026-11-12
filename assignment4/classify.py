"""
Task A: 分类实验 (SVM 线性核 vs RBF 核)
包含：
1. 线性核与 RBF 核的基线对比与最优调参对比
2. 连续分数 vs 硬标签的 AUC 对比
3. RBF 核 C 与 gamma 网格扫描热力图
4. gamma 过大导致过拟合的直接实验验证 (Slide 15)
5. 线性核 C 扫描与敏感度分析 (Slide 10)
6. 标准化对 C 取值的影响与漂移分析 (消融 2)
7. 最优模型混淆矩阵与逐类评估指标 (含敏感性与特异性)
8. 分类结果总表（基线、最优、朴素参考线）
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# 确保加载本地环境
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import load_data, load_cv_splits, calc_classification_metrics, show_table
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, confusion_matrix

def build_svm_pipeline(kernel="rbf", C=1.0, gamma="scale", scale=True):
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", SVC(kernel=kernel, C=C, gamma=gamma)))
    return Pipeline(steps)

def evaluate_cv(pipe, X, y, cv):
    fold_metrics = []
    all_scores = np.zeros(len(y))
    all_preds = np.zeros(len(y), dtype=int)
    
    for train_idx, test_idx in cv:
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te, y_te = X[test_idx], y[test_idx]
        pipe.fit(X_tr, y_tr)
        
        # 连续分数与预测标签
        if hasattr(pipe, "decision_function"):
            scores = pipe.decision_function(X_te)
        else:
            scores = pipe.predict_proba(X_te)[:, 1]
        preds = pipe.predict(X_te)
        
        all_scores[test_idx] = scores
        all_preds[test_idx] = preds
        
        m = calc_classification_metrics(y_te, preds, scores)
        # 硬标签 AUC
        m["auc_hard"] = roc_auc_score(y_te, preds.astype(float))
        fold_metrics.append(m)
        
    avg_m = {
        "accuracy": np.mean([m["accuracy"] for m in fold_metrics]),
        "precision": np.mean([m["precision"] for m in fold_metrics]),
        "recall": np.mean([m["recall"] for m in fold_metrics]),
        "f1": np.mean([m["f1"] for m in fold_metrics]),
        "auc": np.mean([m["auc"] for m in fold_metrics]),
        "auc_hard": np.mean([m["auc_hard"] for m in fold_metrics]),
        "sensitivity": np.mean([m["sensitivity"] for m in fold_metrics]),
        "specificity": np.mean([m["specificity"] for m in fold_metrics]),
        "class_0_f1": np.mean([m["class_0"]["f1"] for m in fold_metrics]),
        "class_1_f1": np.mean([m["class_1"]["f1"] for m in fold_metrics]),
    }
    pooled_m = calc_classification_metrics(y, all_preds, all_scores)
    pooled_m["auc_hard"] = roc_auc_score(y, all_preds.astype(float))
    return avg_m, pooled_m, all_scores, all_preds


def mean_train_auc(pipe, X, y, cv):
    scores = []
    for train, _ in cv:
        pipe.fit(X[train], y[train])
        scores.append(roc_auc_score(y[train], pipe.decision_function(X[train])))
    return np.mean(scores)

def run_task_a():
    print("=" * 80)
    print("Task A: 医学数据分类实验 (SVM 线性核 vs RBF 核)")
    print("=" * 80)
    
    os.makedirs("figures", exist_ok=True)
    _, X, y, _, _ = load_data()
    cv = load_cv_splits()
    
    # -------------------------------------------------------------
    # 1. 基线对比 (C=1.0)
    # -------------------------------------------------------------
    print("\n--- 1. 默认设置基线对比 (C=1.0) ---")
    pipe_lin_base = build_svm_pipeline("linear", C=1.0)
    pipe_rbf_base = build_svm_pipeline("rbf", C=1.0, gamma="scale")
    
    lin_base_avg, lin_base_pool, _, _ = evaluate_cv(pipe_lin_base, X, y, cv)
    rbf_base_avg, rbf_base_pool, _, _ = evaluate_cv(pipe_rbf_base, X, y, cv)
    
    print(f"SVM (linear, C=1)    | Acc: {lin_base_avg['accuracy']:.3f} | Prec: {lin_base_avg['precision']:.3f} | Rec: {lin_base_avg['recall']:.3f} | F1: {lin_base_avg['f1']:.3f} | AUC: {lin_base_avg['auc']:.3f} (Hard AUC: {lin_base_avg['auc_hard']:.3f})")
    print(f"SVM (RBF, C=1, scale)| Acc: {rbf_base_avg['accuracy']:.3f} | Prec: {rbf_base_avg['precision']:.3f} | Rec: {rbf_base_avg['recall']:.3f} | F1: {rbf_base_avg['f1']:.3f} | AUC: {rbf_base_avg['auc']:.3f} (Hard AUC: {rbf_base_avg['auc_hard']:.3f})")

    show_table("Table 4. 同口径 AUC 核对", ["模型", "合并硬标签", "合并连续分数", "五折硬标签均值", "五折连续分数均值"], [
        (name, f"{p['auc_hard']:.4f}", f"{p['auc']:.4f}", f"{a['auc_hard']:.4f}", f"{a['auc']:.4f}")
        for name, a, p in [("SVM 线性核", lin_base_avg, lin_base_pool), ("SVM RBF 核", rbf_base_avg, rbf_base_pool)]
    ])

    # -------------------------------------------------------------
    # 2. RBF 核网格扫描 (C 与 gamma)
    # -------------------------------------------------------------
    print("\n--- 2. RBF 核网格扫描 (C 与 gamma) ---")
    C_candidates = [0.01, 0.1, 1.0, 10.0, 100.0]
    gamma_candidates = [0.001, 0.01, "scale", 0.1, 1.0]
    gamma_labels = [str(gamma) for gamma in gamma_candidates]
    
    rbf_grid_auc = np.zeros((len(C_candidates), len(gamma_candidates)))
    
    best_rbf_auc = -1.0
    best_rbf_param = None
    
    for i, c_val in enumerate(C_candidates):
        for j, g_val in enumerate(gamma_candidates):
            pipe = build_svm_pipeline("rbf", C=c_val, gamma=g_val)
            avg_m, _, _, _ = evaluate_cv(pipe, X, y, cv)
            rbf_grid_auc[i, j] = avg_m["auc"]
            if avg_m["auc"] > best_rbf_auc:
                best_rbf_auc = avg_m["auc"]
                best_rbf_param = (c_val, g_val)
                
    print(f"RBF 最优参数: C={best_rbf_param[0]}, gamma={best_rbf_param[1]}, 最高 AUC: {best_rbf_auc:.4f}")
    
    # 绘制热力图
    plt.figure(figsize=(7, 6))
    plt.imshow(rbf_grid_auc, cmap="YlGnBu", interpolation="nearest")
    plt.colorbar(label="5-Fold CV AUC")
    plt.xticks(np.arange(len(gamma_candidates)), gamma_labels, rotation=25)
    plt.yticks(np.arange(len(C_candidates)), [str(c) for c in C_candidates])
    plt.xlabel("gamma")
    plt.ylabel("C")
    plt.title("SVM (RBF Kernel) Hyperparameter Scan: C vs gamma (AUC)")
    for i in range(len(C_candidates)):
        for j in range(len(gamma_candidates)):
            color = "white" if rbf_grid_auc[i, j] > 0.88 else "black"
            plt.text(j, i, f"{rbf_grid_auc[i, j]:.3f}", ha="center", va="center", color=color, fontweight="bold")
    plt.tight_layout()
    plt.savefig("figures/svm_rbf_heatmap.png", dpi=180)
    plt.close()
    print("热力图已保存至 figures/svm_rbf_heatmap.png")

    # -------------------------------------------------------------
    # 3. Slide 15 过拟合验证: gamma 变化对训练集 vs 测试集 AUC 的影响
    # -------------------------------------------------------------
    print("\n--- 3. 验证 Slide 15: gamma 过大导致过拟合 ---")
    gammas_overfit = [0.001, 0.005, 0.01, 0.05, 0.0769, 0.1, 0.5, 1.0, 2.0]
    train_aucs = []
    test_aucs = []
    
    for g_val in gammas_overfit:
        tr_auc_list = []
        te_auc_list = []
        for train_idx, test_idx in cv:
            pipe = build_svm_pipeline("rbf", C=1.0, gamma=g_val)
            X_tr, y_tr = X[train_idx], y[train_idx]
            X_te, y_te = X[test_idx], y[test_idx]
            pipe.fit(X_tr, y_tr)
            
            # 训练集连续分数
            tr_scores = pipe.decision_function(X_tr)
            tr_auc = roc_auc_score(y_tr, tr_scores)
            tr_auc_list.append(tr_auc)
            
            # 测试集连续分数
            te_scores = pipe.decision_function(X_te)
            te_auc = roc_auc_score(y_te, te_scores)
            te_auc_list.append(te_auc)
            
        train_aucs.append(np.mean(tr_auc_list))
        test_aucs.append(np.mean(te_auc_list))
        print(f"gamma={g_val:<6}: Train AUC={np.mean(tr_auc_list):.4f} | Test AUC={np.mean(te_auc_list):.4f} | Gap={np.mean(tr_auc_list)-np.mean(te_auc_list):.4f}")

    show_table("Table 5. RBF 核 gamma 扫描", ["gamma", "训练 AUC", "测试 AUC", "训练 − 测试"], [
        (f"{g:g}", f"{tr:.4f}", f"{te:.4f}", f"{tr - te:.4f}")
        for g, tr, te in zip(gammas_overfit, train_aucs, test_aucs)
    ])
    plt.figure(figsize=(7, 5))
    plt.plot(gammas_overfit, train_aucs, marker="o", lw=2, color="#d9534f", label="Train AUC (Fitted)")
    plt.plot(gammas_overfit, test_aucs, marker="s", lw=2, color="#0275d8", label="5-Fold CV Test AUC (Generalization)")
    plt.xscale("log")
    plt.xlabel("gamma (log scale)")
    plt.ylabel("ROC AUC")
    plt.title("Slide 15 Verification: Overfitting Induced by Increasing gamma (SVM RBF)")
    plt.axvline(x=0.0769, color="gray", linestyle="--", label="scale (~0.077)")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/gamma_overfitting.png", dpi=180)
    plt.close()
    print("过拟合验证曲线已保存至 figures/gamma_overfitting.png")

    # -------------------------------------------------------------
    # 4. 线性核 C 扫描与敏感度分析 (Slide 10)
    # -------------------------------------------------------------
    print("\n--- 4. 线性核 C 扫描 ---")
    C_linear_vals = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
    lin_c_metrics = []
    sensitivity_rows = []
    
    best_lin_auc = -1.0
    best_lin_c = None
    
    for c_val in C_linear_vals:
        pipe = build_svm_pipeline("linear", C=c_val)
        avg_m, _, _, _ = evaluate_cv(pipe, X, y, cv)
        lin_c_metrics.append(avg_m)
        lin_train = mean_train_auc(pipe, X, y, cv)
        rbf = build_svm_pipeline("rbf", C=c_val)
        rbf_avg, _, _, _ = evaluate_cv(rbf, X, y, cv)
        rbf_train = mean_train_auc(rbf, X, y, cv)
        sensitivity_rows.append((f"{c_val:g}", f"{avg_m['recall']:.3f}", f"{lin_train:.4f}", f"{avg_m['auc']:.4f}",
                                 f"{rbf_train:.4f}", f"{rbf_avg['auc']:.4f}"))
        print(f"Linear C={c_val:<6} | Acc: {avg_m['accuracy']:.3f} | Prec: {avg_m['precision']:.3f} | Rec: {avg_m['recall']:.3f} | F1: {avg_m['f1']:.3f} | AUC: {avg_m['auc']:.3f}")
        if avg_m["auc"] > best_lin_auc:
            best_lin_auc = avg_m["auc"]
            best_lin_c = c_val
            
    show_table("Table 5a. 两种核的 C 敏感性", ["C", "线性 Recall", "线性训练 AUC", "线性测试 AUC", "RBF 训练 AUC", "RBF 测试 AUC"],
               sensitivity_rows)
    plt.figure(figsize=(7, 5))
    plt.plot(C_linear_vals, [m["accuracy"] for m in lin_c_metrics], marker="o", label="Accuracy")
    plt.plot(C_linear_vals, [m["auc"] for m in lin_c_metrics], marker="s", label="AUC")
    plt.plot(C_linear_vals, [m["f1"] for m in lin_c_metrics], marker="^", label="F1 Score")
    plt.xscale("log")
    plt.xlabel("C (log scale)")
    plt.ylabel("Score")
    plt.title("SVM (Linear Kernel) Performance vs Penalty Parameter C")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/svm_linear_c_scan.png", dpi=180)
    plt.close()
    print("线性核 C 扫描曲线已保存至 figures/svm_linear_c_scan.png")

    # -------------------------------------------------------------
    # 6. 最优模型混淆矩阵与逐类评估
    # -------------------------------------------------------------
    print("\n--- 6. 最优模型评估与混淆矩阵 ---")
    best_pipe = build_svm_pipeline("linear", C=best_lin_c)
    best_avg, best_pool, best_scores, best_preds = evaluate_cv(best_pipe, X, y, cv)
    
    cm = best_pool["confusion_matrix"]
    tn, fp, fn, tp = cm.ravel()
    print(f"最优分类模型: SVM (Linear, C={best_lin_c})")
    print(f"5折平均指标: Acc={best_avg['accuracy']:.3f}, Prec={best_avg['precision']:.3f}, Rec={best_avg['recall']:.3f}, F1={best_avg['f1']:.3f}, AUC={best_avg['auc']:.3f}")
    print(f"全表合并混淆矩阵 (n=303): TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"敏感性 (Sensitivity / Recall): {tp/(tp+fn):.3f}")
    print(f"特异性 (Specificity / TNR):    {tn/(tn+fp):.3f}")
    print(f"阴性预测值 (NPV):              {tn/(tn+fn):.3f}")
    print(f"阳性预测值 (PPV / Precision):  {tp/(tp+fp):.3f}")

    show_table("Table 6. 最优线性核模型逐类指标", ["类别", "样本数", "逐类准确率（类内正确比例）", "精确率", "召回率", "F1", "ROC AUC"], [
        (label, count, f"{m['recall']:.3f}", f"{m['precision']:.3f}", f"{m['recall']:.3f}", f"{m['f1']:.3f}", f"{best_pool['auc']:.3f}")
        for label, count, m in [("阴性", tn + fp, best_pool["class_0"]), ("阳性", tp + fn, best_pool["class_1"])]
    ])

    # 绘制混淆矩阵
    plt.figure(figsize=(5, 4.5))
    plt.imshow(cm, cmap="Blues", interpolation="nearest")
    plt.colorbar()
    plt.xticks([0, 1], ["Predicted Neg (0)", "Predicted Pos (1)"])
    plt.yticks([0, 1], ["Actual Neg (0)", "Actual Pos (1)"])
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > 100 else "black"
            plt.text(j, i, f"{cm[i, j]}", ha="center", va="center", color=color, fontsize=14, fontweight="bold")
    plt.title(f"Confusion Matrix: SVM Linear (C={best_lin_c})")
    plt.tight_layout()
    plt.savefig("figures/confusion_matrix.png", dpi=180)
    plt.close()
    print("混淆矩阵图已保存至 figures/confusion_matrix.png")

    # -------------------------------------------------------------
    # 7. 分类结果总表
    # -------------------------------------------------------------
    rbf_opt_pipe = build_svm_pipeline("rbf", C=best_rbf_param[0], gamma=best_rbf_param[1])
    rbf_opt_avg, _, _, _ = evaluate_cv(rbf_opt_pipe, X, y, cv)
    majority, _, _, _ = evaluate_cv(DummyClassifier(strategy="most_frequent"), X, y, cv)
    metrics = ["accuracy", "precision", "recall", "f1", "auc"]
    def summary(m):
        return " / ".join(f"{m[k]:.3f}" for k in metrics)

    show_table("Table 8. Task A 分类总表", ["模型", "基线（固定超参）", "扫描最优（按 AUC）", "ΔAUC"], [
        ("线性 SVM", f"C=1，{summary(lin_base_avg)}", f"C={best_lin_c:g}，{summary(best_avg)}", f"{best_avg['auc'] - lin_base_avg['auc']:+.4f}"),
        ("RBF SVM", f"C=1, gamma=scale，{summary(rbf_base_avg)}", f"C={best_rbf_param[0]:g}, gamma={best_rbf_param[1]}，{summary(rbf_opt_avg)}", f"{rbf_opt_avg['auc'] - rbf_base_avg['auc']:+.4f}"),
        ("朴素参考（各折训练集多数类）", summary(majority), "—", "—"),
    ])
    run_clinical_threshold_analysis(y, best_scores, best_lin_c)
    return best_lin_c

def run_clinical_threshold_analysis(y, all_scores, C_opt):
    print("\n--- 8. 临床决策阈值权衡分析 (Sensitivity vs Specificity) ---")

    thresholds = [-0.8, -0.5, -0.3, -0.1, 0.0, 0.2, 0.5]
    print(f"{'阈值 tau':<10}{'Accuracy':>10}{'Sensitivity(Rec)':>18}{'Specificity':>14}{'PPV(Prec)':>12}{'F1':>8}")
    
    th_grid = np.linspace(-1.2, 1.2, 49)
    sens_list, spec_list, f1_list, acc_list = [], [], [], []
    
    for th in th_grid:
        preds = (all_scores >= th).astype(int)
        cm = confusion_matrix(y, preds)
        tn, fp, fn, tp = cm.ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        acc = (tp + tn) / len(y)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = 2 * prec * sens / (prec + sens) if (prec + sens) > 0 else 0.0
        sens_list.append(sens)
        spec_list.append(spec)
        f1_list.append(f1)
        acc_list.append(acc)

    rows = []
    for th in thresholds:
        preds = (all_scores >= th).astype(int)
        cm = confusion_matrix(y, preds)
        tn, fp, fn, tp = cm.ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        acc = (tp + tn) / len(y)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = 2 * prec * sens / (prec + sens) if (prec + sens) > 0 else 0.0
        rows.append((f"{th:+.1f}", f"{acc:.3f}", f"{sens:.3f}", f"{spec:.3f}", f"{prec:.3f}", f"{f1:.3f}", fn))
    show_table("Table 7. SVM 决策阈值对照", ["阈值", "Accuracy", "敏感性", "特异性", "PPV", "F1", "FN"], rows)

    plt.figure(figsize=(7.5, 5))
    plt.plot(th_grid, sens_list, lw=2, color="#d9534f", label="Sensitivity (Recall / True Positive Rate)")
    plt.plot(th_grid, spec_list, lw=2, color="#0275d8", label="Specificity (True Negative Rate)")
    plt.plot(th_grid, f1_list, lw=1.8, linestyle="--", color="#5cb85c", label="F1 Score")
    plt.axvline(x=0.0, color="gray", linestyle=":", lw=1.5, label="Default Threshold (tau = 0.0)")
    plt.axvline(x=-0.5, color="#f0ad4e", linestyle="-.", lw=1.5, label="Example Lower Threshold (tau = -0.5)")
    plt.xlabel("Decision Function Threshold (tau)")
    plt.ylabel("Metric Value")
    plt.title(f"Clinical Decision Trade-off: SVM Linear (C={C_opt})")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower left", fontsize=8.5)
    plt.tight_layout()
    plt.savefig("figures/clinical_threshold_tradeoff.png", dpi=180)
    plt.close()
    print("临床阈值权衡图已保存至 figures/clinical_threshold_tradeoff.png")

if __name__ == "__main__":
    run_task_a()
