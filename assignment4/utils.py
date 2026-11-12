"""
Assignment 4 工具函数模块
包含数据加载、5折划分加载、评估指标计算与绘图辅助。
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd

# 数据与划分文件的多路径兼容查找
def find_file(filename):
    project = Path(__file__).resolve().parent
    for folder in (project / "assignment4-data", project.parent / "assignment4-data", project):
        path = folder / filename
        if path.is_file():
            return path
    raise FileNotFoundError(f"未找到 {filename}，请将课程数据放在 assignment4-data/ 中。")

def load_data():
    csv_path = find_file("heart_cleveland.csv")
    df = pd.read_csv(csv_path)
    feature_names = [c for c in df.columns if c != "num"]
    X = df[feature_names].to_numpy(dtype=float)
    y_reg = df["num"].to_numpy(dtype=float)
    y_cls = (y_reg > 0).astype(int)
    return df, X, y_cls, y_reg, feature_names

def load_cv_splits():
    splits_path = find_file("splits.json")
    with open(splits_path, encoding="utf-8") as f:
        split = json.load(f)["cleveland"]
    folds, n = split["folds"], split["n"]
    if len(folds) != 5 or sorted(i for fold in folds for i in fold) != list(range(n)):
        raise ValueError("splits.json 必须包含五个互不重叠且覆盖全表的测试折。")
    all_idx = np.arange(n)
    return [(np.setdiff1d(all_idx, test), np.asarray(test)) for test in folds]

def calc_classification_metrics(y_true, y_pred, y_score=None):
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label=1)
    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    auc = roc_auc_score(y_true, y_score) if y_score is not None else None
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0 # recall
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0 # true negative rate
    # per-class metrics
    prec_0 = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    rec_0 = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1_0 = 2 * prec_0 * rec_0 / (prec_0 + rec_0) if (prec_0 + rec_0) > 0 else 0.0
    return {
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "auc": auc,
        "sensitivity": sens, "specificity": spec, "confusion_matrix": cm,
        "class_0": {"precision": prec_0, "recall": rec_0, "f1": f1_0},
        "class_1": {"precision": prec, "recall": rec, "f1": f1}
    }

def calc_regression_metrics(y_true, y_pred):
    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    return {"r2": r2, "mae": mae, "rmse": rmse}


def show_table(title, columns, rows):
    """输出可直接放入报告的 Markdown 结果表。"""
    print(f"\n### {title}")
    for row in (columns, ["---"] * len(columns), *rows):
        print("| " + " | ".join(map(str, row)) + " |")
