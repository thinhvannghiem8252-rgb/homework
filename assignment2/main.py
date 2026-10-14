"""
Training, Evaluation, and Comparison Pipeline for Assignment 2.
Evaluates Naive Bayes and Small Bayesian Network Classifiers on MNIST.
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CURRENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CURRENT_DIR))
sys.path.insert(0, str(CURRENT_DIR.parent / "assignment2-data" / "mnist"))

try:
    from mnist_loader import load_mnist
except ImportError:
    from assignment2_data.mnist.mnist_loader import load_mnist

from naive_bayes import NaiveBayesClassifier
from bayes_net import BayesNetClassifier, FEATURE_NAMES, FEATURE_PARENTS, extract_features
from utils import deskew_image


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 10):
    y_true = np.asarray(y_true, dtype=np.int32)
    y_pred = np.asarray(y_pred, dtype=np.int32)

    cm = np.zeros((n_classes, n_classes), dtype=np.int32)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < n_classes and 0 <= p < n_classes:
            cm[t, p] += 1

    total_samples = len(y_true)
    correct_samples = int(np.trace(cm))
    accuracy = float(correct_samples / total_samples) if total_samples > 0 else 0.0

    precisions = np.zeros(n_classes, dtype=np.float64)
    recalls = np.zeros(n_classes, dtype=np.float64)
    f1s = np.zeros(n_classes, dtype=np.float64)

    for c in range(n_classes):
        tp = cm[c, c]
        fp = np.sum(cm[:, c]) - tp
        fn = np.sum(cm[c, :]) - tp

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        precisions[c] = float(prec)
        recalls[c] = float(rec)
        f1s[c] = float(f1)

    return {
        "accuracy": accuracy,
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "confusion_matrix": cm.tolist(),
        "per_class": {
            str(c): {
                "precision": float(precisions[c]),
                "recall": float(recalls[c]),
                "f1": float(f1s[c]),
                "support": int(np.sum(cm[c, :])),
            }
            for c in range(n_classes)
        },
    }


def find_top_confused_pairs(cm: list, top_k: int = 5):
    cm_arr = np.array(cm)
    pairs = []
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            if i != j:
                pairs.append((i, j, int(cm_arr[i, j])))
    pairs.sort(key=lambda x: x[2], reverse=True)
    return pairs[:top_k]


def plot_dag_structure(save_path: str):
    fig, ax = plt.subplots(figsize=(13, 9.5), dpi=300)
    ax.set_xlim(-0.5, 12.5)
    ax.set_ylim(-0.5, 9.5)
    ax.axis("off")

    ax.text(
        6.0, 9.0,
        "Optimized Small Bayesian Network DAG Architecture (12 Features)",
        ha="center", va="center", fontsize=15, fontweight="bold", color="#1A237E"
    )

    pos = {
        "Y": (6.0, 7.8),
        "F0": (1.0, 5.5),
        "F3": (3.0, 5.5),
        "F7": (5.0, 5.5),
        "F8": (7.0, 5.5),
        "F9": (9.0, 5.5),
        "F10": (11.0, 5.5),
        "F5": (1.0, 2.5),
        "F4": (3.0, 2.5),
        "F6": (7.0, 2.5),
        "F1": (9.0, 3.0),
        "F2": (11.0, 2.5),
        "F11": (9.0, 0.8),
    }

    labels = {
        "Y": "Digit Class Y\n(Root, 10 States)",
        "F0": "F0: Total Ink\n(5 States)",
        "F3": "F3: Left Density\n(5 States)",
        "F7": "F7: V-Symmetry\n(5 States)",
        "F8": "F8: Aspect Ratio\n(5 States)",
        "F9": "F9: Top Hole\n(2 States)",
        "F10": "F10: Bot Hole\n(2 States)",
        "F5": "F5: Center Density\n(5 States)",
        "F4": "F4: Right Density\n(5 States)",
        "F6": "F6: H-Symmetry\n(5 States)",
        "F1": "F1: Top Density\n(5 States)",
        "F2": "F2: Bot Density\n(5 States)",
        "F11": "F11: V-Centroid\n(5 States)",
    }

    for k, (x, y) in pos.items():
        if k == "Y":
            bbox = dict(boxstyle="round,pad=0.6", facecolor="#FFEBEE", edgecolor="#C62828", lw=2.2)
            ax.text(x, y, labels[k], ha="center", va="center", fontsize=11, fontweight="bold", color="#B71C1C", bbox=bbox)
        else:
            bbox = dict(boxstyle="round,pad=0.45", facecolor="#E3F2FD", edgecolor="#1565C0", lw=1.5)
            ax.text(x, y, labels[k], ha="center", va="center", fontsize=9.0, fontweight="bold", color="#0D47A1", bbox=bbox)

    edges = [
        # Y to all
        ("Y", "F0", False), ("Y", "F3", False), ("Y", "F7", False), ("Y", "F8", False),
        ("Y", "F9", False), ("Y", "F10", False), ("Y", "F5", False), ("Y", "F4", False),
        ("Y", "F6", False), ("Y", "F1", False), ("Y", "F2", False), ("Y", "F11", False),
        # Feature-to-feature
        ("F0", "F5", True),
        ("F3", "F4", True),
        ("F8", "F6", True),
        ("F9", "F1", True),
        ("F10", "F2", True),
        ("F1", "F11", True),
    ]

    for src, dst, is_feat in edges:
        x1, y1 = pos[src]
        x2, y2 = pos[dst]
        if is_feat:
            ax.annotate(
                "", xy=(x2, y2 + 0.45), xytext=(x1, y1 - 0.45),
                arrowprops=dict(arrowstyle="-|>", color="#E65100", lw=2.4, mutation_scale=18, ls="-")
            )
        else:
            ax.annotate(
                "", xy=(x2, y2 + 0.45), xytext=(x1, y1 - 0.5),
                arrowprops=dict(arrowstyle="-|>", color="#90A4AE", lw=1.2, mutation_scale=13, ls="--")
            )

    legend_elements = [
        plt.Line2D([0], [0], color="#90A4AE", lw=1.5, ls="--", label="Class Dependence (Y -> Fi)"),
        plt.Line2D([0], [0], color="#E65100", lw=2.5, ls="-", label="Feature-to-Feature Dependence (Fi -> Fj)"),
    ]
    ax.legend(handles=legend_elements, loc="lower left", fontsize=10, frameon=True)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(cm_nb: list, cm_bn: list, save_path: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7), dpi=300)

    for ax, cm, title in zip(
        [ax1, ax2],
        [np.array(cm_nb), np.array(cm_bn)],
        ["Naive Bayes Confusion Matrix", "Bayesian Network Confusion Matrix"]
    ):
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        tick_marks = np.arange(10)
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)
        ax.set_xlabel("Predicted Label", fontsize=12, labelpad=8)
        ax.set_ylabel("True Label", fontsize=12, labelpad=8)

        thresh = cm.max() / 2.0
        for i in range(10):
            for j in range(10):
                val = cm[i, j]
                color = "white" if val > thresh else "black"
                ax.text(j, i, f"{val}", ha="center", va="center", color=color, fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_error_examples(X_test: np.ndarray, y_test: np.ndarray, preds_nb: np.ndarray, preds_bn: np.ndarray, save_path: str, num_samples: int = 6):
    err_nb_idx = np.where(preds_nb != y_test)[0]
    err_bn_idx = np.where(preds_bn != y_test)[0]

    fig, axes = plt.subplots(2, num_samples, figsize=(14, 5.5), dpi=300)

    for i in range(num_samples):
        ax = axes[0, i]
        idx = err_nb_idx[i * 7 % len(err_nb_idx)]
        img = X_test[idx].reshape(28, 28)
        ax.imshow(img, cmap="gray")
        ax.set_title(f"True: {y_test[idx]}\nNB Pred: {preds_nb[idx]}", fontsize=10, color="red")
        ax.axis("off")

    for i in range(num_samples):
        ax = axes[1, i]
        idx = err_bn_idx[i * 11 % len(err_bn_idx)]
        img = X_test[idx].reshape(28, 28)
        ax.imshow(img, cmap="gray")
        ax.set_title(f"True: {y_test[idx]}\nBN Pred: {preds_bn[idx]}", fontsize=10, color="blue")
        ax.axis("off")

    fig.text(0.02, 0.73, "Naive Bayes\nErrors", va="center", ha="center", fontsize=12, fontweight="bold", color="red")
    fig.text(0.02, 0.28, "Bayesian Net\nErrors", va="center", ha="center", fontsize=12, fontweight="bold", color="blue")

    plt.tight_layout(rect=[0.05, 0.0, 1.0, 1.0])
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_comparison(metrics_nb: dict, metrics_bn: dict, save_path: str):
    labels = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]
    nb_scores = [metrics_nb["accuracy"], metrics_nb["macro_precision"], metrics_nb["macro_recall"], metrics_nb["macro_f1"]]
    bn_scores = [metrics_bn["accuracy"], metrics_bn["macro_precision"], metrics_bn["macro_recall"], metrics_bn["macro_f1"]]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    rects1 = ax.bar(x - width / 2, [s * 100 for s in nb_scores], width, label="Naive Bayes", color="#1976D2")
    rects2 = ax.bar(x + width / 2, [s * 100 for s in bn_scores], width, label="Bayesian Network", color="#388E3C")

    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_title("Performance Comparison on MNIST Test Set", fontsize=14, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 100)
    ax.legend(fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    def _autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height:.2f}%",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=9, fontweight="bold"
            )

    _autolabel(rects1)
    _autolabel(rects2)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_deskew_visualization(X: np.ndarray, y: np.ndarray, save_path: str, num_samples: int = 10):
    """可视化二阶中心矩倾斜校正（Deskewing）前后的对比图。"""
    # 尽可能挑选数字 0~9 各一个典型样本
    selected_indices = []
    y_arr = np.asarray(y)
    for digit in range(10):
        matches = np.where(y_arr == digit)[0]
        if len(matches) > 0:
            selected_indices.append(matches[min(3, len(matches) - 1)])
        else:
            selected_indices.append(digit)
    selected_indices = selected_indices[:num_samples]

    fig, axes = plt.subplots(2, num_samples, figsize=(14, 3.8), dpi=300)
    for col_idx, img_idx in enumerate(selected_indices):
        raw_img = X[img_idx].reshape(28, 28)
        deskewed_img = deskew_image(raw_img.astype(np.float32))

        # 上排：原始图像
        ax_top = axes[0, col_idx]
        ax_top.imshow(raw_img, cmap="gray")
        ax_top.set_title(f"Digit {y_arr[img_idx]}", fontsize=10, fontweight="bold")
        ax_top.axis("off")

        # 下排：校正后图像
        ax_bot = axes[1, col_idx]
        ax_bot.imshow(deskewed_img, cmap="gray")
        ax_bot.axis("off")

    fig.text(0.02, 0.73, "Original\nImages", va="center", ha="center", fontsize=11, fontweight="bold", color="#B71C1C")
    fig.text(0.02, 0.28, "Deskewed\nImages", va="center", ha="center", fontsize=11, fontweight="bold", color="#1B5E20")

    plt.suptitle("Slant Correction (Deskewing) via Second-Order Central Moments", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0.05, 0.0, 1.0, 0.95])
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_nb_learned_templates(nb_model: NaiveBayesClassifier, save_path: str):
    """可视化伯努利朴素贝叶斯学到的各类别像素似然概率模板 P(x_i=1 | Y=c)。"""
    theta_1 = np.exp(nb_model.feature_log_prob_1_)  # (10, 784)
    fig, axes = plt.subplots(2, 5, figsize=(11, 5), dpi=300)

    for c in range(10):
        ax = axes[c // 5, c % 5]
        template = theta_1[c].reshape(28, 28)
        im = ax.imshow(template, cmap="hot", interpolation="nearest", vmin=0.0, vmax=1.0)
        ax.set_title(f"Class {c} Template", fontsize=11, fontweight="bold")
        ax.axis("off")

    fig.subplots_adjust(right=0.88, top=0.88, wspace=0.15, hspace=0.25)
    cbar_ax = fig.add_axes([0.91, 0.15, 0.025, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Likelihood P(x_i = 1 | Y = c)", fontsize=10)

    plt.suptitle("Learned Bernoulli Likelihood Templates by Class", fontsize=14, fontweight="bold")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_feature_class_distributions(features: np.ndarray, y: np.ndarray, feature_names: list, save_path: str):
    """可视化 12 个提取特征在各类别下的平均离散状态分布热力图。"""
    n_classes = 10
    n_feats = len(feature_names)
    mean_matrix = np.zeros((n_classes, n_feats), dtype=np.float64)

    y_arr = np.asarray(y)
    for c in range(n_classes):
        c_mask = (y_arr == c)
        if np.any(c_mask):
            mean_matrix[c] = np.mean(features[c_mask], axis=0)

    fig, ax = plt.subplots(figsize=(12, 6.2), dpi=300)
    im = ax.imshow(mean_matrix, cmap="YlGnBu", aspect="auto")

    ax.set_xticks(np.arange(n_feats))
    ax.set_yticks(np.arange(n_classes))
    clean_names = [f.split("_", 1)[1] if "_" in f else f for f in feature_names]
    ax.set_xticklabels(clean_names, rotation=35, ha="right", fontsize=9.5, fontweight="bold")
    ax.set_yticklabels([f"Digit {c}" for c in range(n_classes)], fontsize=10, fontweight="bold")

    ax.set_title("Mean Discretized Feature State per Digit Class", fontsize=13, fontweight="bold", pad=12)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03, label="Average Discrete State")

    for i in range(n_classes):
        for j in range(n_feats):
            val = mean_matrix[i, j]
            color = "white" if val > np.mean(mean_matrix) * 1.2 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_f1_comparison(metrics_nb: dict, metrics_bn: dict, save_path: str):
    """绘制朴素贝叶斯与贝叶斯网络在数字 0~9 上的逐类别 F1-Score 对比柱状图。"""
    classes = [str(c) for c in range(10)]
    f1_nb = [metrics_nb["per_class"][c]["f1"] * 100 for c in classes]
    f1_bn = [metrics_bn["per_class"][c]["f1"] * 100 for c in classes]

    x = np.arange(10)
    width = 0.38

    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=300)
    rects1 = ax.bar(x - width / 2, f1_nb, width, label="Naive Bayes", color="#1976D2")
    rects2 = ax.bar(x + width / 2, f1_bn, width, label="Bayesian Network", color="#388E3C")

    ax.set_xlabel("Digit Class", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("F1 Score (%)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title("Per-Class F1-Score Comparison: Naive Bayes vs. Bayesian Network", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Digit {c}" for c in range(10)], fontsize=9.5)
    ax.set_ylim(0, 105)
    ax.legend(fontsize=10.5, loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    def _autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height:.1f}%",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 2), textcoords="offset points",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold"
            )

    _autolabel(rects1)
    _autolabel(rects2)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)



def main():
    parser = argparse.ArgumentParser(description="Run MNIST Naive Bayes & Bayes Net Evaluation")
    parser.add_argument("--data_dir", type=str, default="assignment2-data/mnist", help="Path to MNIST directory")
    parser.add_argument("--alpha_nb", type=float, default=1.0, help="Laplace smoothing alpha for Naive Bayes")
    parser.add_argument("--alpha_bn", type=float, default=1.0, help="Laplace smoothing alpha for Bayes Net")
    parser.add_argument("--figures_dir", type=str, default="figures", help="Directory to save figures")
    parser.add_argument("--save_results", type=str, default="results_summary.json", help="Path to save results JSON")
    args = parser.parse_args()

    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("MNIST Classification: Naive Bayes vs. Small Bayesian Network")
    print("=" * 70)

    data_dir_candidates = [
        args.data_dir,
        str(CURRENT_DIR / args.data_dir),
        str(CURRENT_DIR / "assignment2-data" / "mnist"),
        str(CURRENT_DIR.parent / "assignment2-data" / "mnist"),
    ]
    resolved_data_dir = None
    for cand in data_dir_candidates:
        if os.path.isdir(cand) and (
            os.path.exists(os.path.join(cand, "train-images-idx3-ubyte.gz"))
            or os.path.exists(os.path.join(cand, "train-images-idx3-ubyte"))
        ):
            resolved_data_dir = cand
            break

    # 如果未找到解压目录，尝试自动从 assignment2-data.zip 解压
    if resolved_data_dir is None:
        zip_candidates = [
            CURRENT_DIR / "assignment2-data.zip",
            CURRENT_DIR.parent / "assignment2-data.zip",
        ]
        for zc in zip_candidates:
            if zc.exists():
                print(f"[!] Found compressed dataset '{zc}'. Automatically extracting...")
                import zipfile
                extract_target = CURRENT_DIR
                with zipfile.ZipFile(zc, 'r') as zf:
                    zf.extractall(extract_target)
                print(f"[✓] Extracted to '{extract_target}'.")
                break

        # 重新扫描
        for cand in data_dir_candidates:
            if os.path.isdir(cand) and (
                os.path.exists(os.path.join(cand, "train-images-idx3-ubyte.gz"))
                or os.path.exists(os.path.join(cand, "train-images-idx3-ubyte"))
            ):
                resolved_data_dir = cand
                break

    if resolved_data_dir is None:
        raise FileNotFoundError(f"Could not find MNIST dataset in candidate paths: {data_dir_candidates}.")

    print(f"[1/5] Loading MNIST data from '{resolved_data_dir}'...")
    X_train, y_train, X_test, y_test = load_mnist(resolved_data_dir)

    X_train_flat = X_train.reshape(-1, 784)
    X_test_flat = X_test.reshape(-1, 784)

    print("\n[2/5] Training Naive Bayes Classifier (alpha=%.2f)..." % args.alpha_nb)
    nb = NaiveBayesClassifier(alpha=args.alpha_nb)
    t0 = time.time()
    nb.fit(X_train_flat, y_train)
    time_nb_fit = time.time() - t0

    t0 = time.time()
    preds_nb = nb.predict(X_test_flat)
    time_nb_pred = time.time() - t0
    metrics_nb = compute_metrics(y_test, preds_nb)

    print(f"      NB Fit Time:    {time_nb_fit:.2f} s")
    print(f"      NB Predict Time:{time_nb_pred:.2f} s")
    print(f"      Accuracy:       {metrics_nb['accuracy'] * 100:.2f}%")
    print(f"      Macro Precision:{metrics_nb['macro_precision'] * 100:.2f}%")
    print(f"      Macro Recall:   {metrics_nb['macro_recall'] * 100:.2f}%")
    print(f"      Macro F1:       {metrics_nb['macro_f1'] * 100:.2f}%")

    print("\n[3/5] Training Small Bayesian Network Classifier (alpha=%.2f)..." % args.alpha_bn)
    bn = BayesNetClassifier(alpha=args.alpha_bn)
    t0 = time.time()
    bn.fit(X_train_flat, y_train)
    time_bn_fit = time.time() - t0

    t0 = time.time()
    preds_bn = bn.predict(X_test_flat)
    time_bn_pred = time.time() - t0
    metrics_bn = compute_metrics(y_test, preds_bn)

    print(f"      BN Fit Time:    {time_bn_fit:.2f} s")
    print(f"      BN Predict Time:{time_bn_pred:.2f} s")
    print(f"      Accuracy:       {metrics_bn['accuracy'] * 100:.2f}%")
    print(f"      Macro Precision:{metrics_bn['macro_precision'] * 100:.2f}%")
    print(f"      Macro Recall:   {metrics_bn['macro_recall'] * 100:.2f}%")
    print(f"      Macro F1:       {metrics_bn['macro_f1'] * 100:.2f}%")

    print("\n[4/5] Analyzing Top Confused Digit Pairs...")
    top_pairs_nb = find_top_confused_pairs(metrics_nb["confusion_matrix"], top_k=5)
    top_pairs_bn = find_top_confused_pairs(metrics_bn["confusion_matrix"], top_k=5)

    print("      Naive Bayes Top Confused Pairs (True -> Pred: Count):")
    for t, p, cnt in top_pairs_nb:
        print(f"        {t} -> {p}: {cnt} errors")

    print("      Bayesian Network Top Confused Pairs (True -> Pred: Count):")
    for t, p, cnt in top_pairs_bn:
        print(f"        {t} -> {p}: {cnt} errors")

    print("\n[5/5] Generating Visualization Figures in '%s'..." % figures_dir)
    dag_path = str(figures_dir / "bayes_net_structure.png")
    cm_path = str(figures_dir / "confusion_matrices.png")
    err_path = str(figures_dir / "error_examples.png")
    bar_path = str(figures_dir / "metrics_comparison.png")
    deskew_path = str(figures_dir / "deskew_visualization.png")
    tmpl_path = str(figures_dir / "nb_learned_templates.png")
    dist_path = str(figures_dir / "feature_class_distributions.png")
    f1_path = str(figures_dir / "per_class_f1_comparison.png")

    print("      - Generating DAG structure diagram...")
    plot_dag_structure(dag_path)
    print("      - Generating confusion matrices...")
    plot_confusion_matrices(metrics_nb["confusion_matrix"], metrics_bn["confusion_matrix"], cm_path)
    print("      - Generating error examples...")
    plot_error_examples(X_test, y_test, preds_nb, preds_bn, err_path, num_samples=6)
    print("      - Generating overall metrics comparison...")
    plot_metrics_comparison(metrics_nb, metrics_bn, bar_path)
    print("      - Generating deskew visualization...")
    plot_deskew_visualization(X_test, y_test, deskew_path, num_samples=10)
    print("      - Generating Naive Bayes learned templates...")
    plot_nb_learned_templates(nb, tmpl_path)
    print("      - Generating feature distributions across classes...")
    bn_feats = getattr(bn, "train_features_", None)
    if bn_feats is not None:
        plot_feature_class_distributions(bn_feats, y_train, FEATURE_NAMES, dist_path)
    else:
        sample_feats = extract_features(X_test_flat[:3000])
        plot_feature_class_distributions(sample_feats, y_test[:3000], FEATURE_NAMES, dist_path)
    print("      - Generating per-class F1 score comparison...")
    plot_per_class_f1_comparison(metrics_nb, metrics_bn, f1_path)

    summary = {
        "dataset": {"n_train": len(X_train), "n_test": len(X_test)},
        "naive_bayes": {
            "alpha": args.alpha_nb,
            "fit_time_seconds": time_nb_fit,
            "predict_time_seconds": time_nb_pred,
            "metrics": metrics_nb,
            "top_confused_pairs": top_pairs_nb,
        },
        "bayes_net": {
            "alpha": args.alpha_bn,
            "fit_time_seconds": time_bn_fit,
            "predict_time_seconds": time_bn_pred,
            "feature_names": FEATURE_NAMES,
            "feature_parents": {str(k): v for k, v in FEATURE_PARENTS.items()},
            "metrics": metrics_bn,
            "top_confused_pairs": top_pairs_bn,
        },
    }

    results_path = CURRENT_DIR / args.save_results
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("Summary of Evaluation Results:")
    print("=" * 70)
    print(f"{'Metric':<20} | {'Naive Bayes':<15} | {'Bayesian Network':<15}")
    print("-" * 56)
    print(f"{'Accuracy':<20} | {metrics_nb['accuracy']*100:>13.2f}% | {metrics_bn['accuracy']*100:>13.2f}%")
    print(f"{'Macro Precision':<20} | {metrics_nb['macro_precision']*100:>13.2f}% | {metrics_bn['macro_precision']*100:>13.2f}%")
    print(f"{'Macro Recall':<20} | {metrics_nb['macro_recall']*100:>13.2f}% | {metrics_bn['macro_recall']*100:>13.2f}%")
    print(f"{'Macro F1':<20} | {metrics_nb['macro_f1']*100:>13.2f}% | {metrics_bn['macro_f1']*100:>13.2f}%")
    print(f"{'Training Time':<20} | {time_nb_fit:>13.2f}s | {time_bn_fit:>13.2f}s")
    print(f"{'Inference Time':<20} | {time_nb_pred:>13.2f}s | {time_bn_pred:>13.2f}s")
    print("=" * 70)


if __name__ == "__main__":
    main()
