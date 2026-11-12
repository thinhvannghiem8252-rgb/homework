"""核对课程基线，并复现 4.6 的回归转分类实验。"""

import json
from pathlib import Path

from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from classify import build_svm_pipeline, evaluate_cv
from regress import build_reg_pipeline, evaluate_reg_cv
from utils import calc_classification_metrics, load_cv_splits, load_data, show_table


def verify_baselines(mine_json=None):
    _, X, binary, grades, _ = load_data()
    cv = load_cv_splits()
    classifiers = [
        ("KNN (k=5)", KNeighborsClassifier(n_neighbors=5), True),
        ("Naive Bayes", GaussianNB(), False),
        ("Logistic Regression", LogisticRegression(max_iter=3000), True),
        ("SVM (linear)", SVC(kernel="linear"), True),
        ("SVM (RBF)", SVC(), True),
        ("Decision Tree (d=3)", DecisionTreeClassifier(max_depth=3, random_state=42), False),
    ]
    regressors = [
        ("Linear Regression", LinearRegression(), False),
        ("Ridge (alpha=1)", Ridge(alpha=1.0), True),
        ("Lasso (alpha=0.01)", Lasso(alpha=0.01), True),
        ("SVR (RBF, C=1)", SVR(C=1.0), True),
        ("Regression Tree (d=3)", DecisionTreeRegressor(max_depth=3, random_state=42), False),
    ]
    mine = {}
    for name, model, scale in classifiers:
        metrics, _, _, _ = evaluate_cv(build_reg_pipeline(model, scale), X, binary, cv)
        mine[f"cleveland/cls/{name}"] = {
            key: round(float(metrics[key]), 6) for key in ("accuracy", "precision", "recall", "f1", "auc")
        }
    for name, model, scale in regressors:
        metrics, _, _ = evaluate_reg_cv(build_reg_pipeline(model, scale), X, grades, cv)
        mine[f"cleveland/reg/{name}"] = {key: round(float(value), 6) for key, value in metrics.items()}

    path = Path(__file__).with_name("baseline_reference.json")
    reference = json.loads(path.read_text(encoding="utf-8"))
    if mine.keys() != reference.keys() or any(mine[name].keys() != ref.keys() for name, ref in reference.items()):
        raise ValueError("复现结果与课程基线的模型或指标键不一致。")
    rows = []
    max_error = 0.0
    for name, ref in reference.items():
        obtained = mine[name]
        errors = [obtained[key] - value for key, value in ref.items()]
        max_error = max(max_error, *(abs(error) for error in errors))
        rows.append((name.split("/", 2)[2], " / ".join(ref), " / ".join(f"{v:.6f}" for v in ref.values()),
                     " / ".join(f"{obtained[k]:.6f}" for k in ref), " / ".join(f"{e:+.6f}" for e in errors)))
    show_table("Table 2. 课程基线独立复现核对", ["模型", "指标顺序", "课程基线", "项目复现", "差值"], rows)
    if max_error > 0.01:
        raise ValueError(f"最大基线差值 {max_error:.6f} 超出课程容差 0.01。")
    if mine_json:
        mine_json.write_text(json.dumps(mine, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def compare_regression_as_classifier(svm_c, ridge_alpha):
    _, X, binary, grades, _ = load_data()
    cv = load_cv_splits()
    svm_avg, svm_pool, _, _ = evaluate_cv(build_svm_pipeline("linear", C=svm_c), X, binary, cv)
    _, _, ridge_scores = evaluate_reg_cv(build_reg_pipeline(Ridge(alpha=ridge_alpha)), X, grades, cv)
    rows = [(f"线性 SVM（C={svm_c:g}）", "0（默认）", f"{svm_avg['auc']:.4f}", f"{svm_pool['auc']:.4f}",
             f"{svm_pool['accuracy']:.3f}", f"{svm_pool['f1']:.3f}")]
    ridge_auc = sum(roc_auc_score(binary[te], ridge_scores[te]) for _, te in cv) / len(cv)
    for threshold in (0.3, 0.5, 0.7, 1.0):
        pooled = calc_classification_metrics(binary, (ridge_scores >= threshold).astype(int), ridge_scores)
        rows.append((f"Ridge（alpha={ridge_alpha:g}）", threshold, f"{ridge_auc:.4f}", f"{pooled['auc']:.4f}",
                     f"{pooled['accuracy']:.3f}", f"{pooled['f1']:.3f}"))
    show_table("Table 14. 岭回归转分类与 SVM 对照", ["模型", "阈值", "五折 AUC 均值", "合并 AUC", "合并 Accuracy", "合并 F1"], rows)
