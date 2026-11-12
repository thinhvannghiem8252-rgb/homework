"""
Assignment 4: 医学数据的分类与回归 (UCI Cleveland Heart Disease)
一键复现脚本：重新生成报告中全部表格与图表

使用 Python 3.13 复现，固定依赖见 requirements.txt。
"""

import argparse
from contextlib import chdir
import os
from pathlib import Path
import time

import classify
import regress
import ablations
import diagrams
from verification import compare_regression_as_classifier, verify_baselines
from utils import load_cv_splits, load_data, show_table
import matplotlib.pyplot as plt
import pandas as pd

def generate_eda_figures():
    print("\n" + "=" * 80)
    print("生成数据探索 (EDA) 可视化图表...")
    print("=" * 80)
    os.makedirs("figures", exist_ok=True)
    df, X, y_cls, y_reg, feature_names = load_data()

    # 1. 标签分布
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    counts = df["num"].value_counts().sort_index()
    axes[0].bar(counts.index, counts.values, color=["#5cb85c", "#5bc0de", "#f0ad4e", "#d9534f", "#b52b27"], edgecolor="black", alpha=0.85)
    for x, y in zip(counts.index, counts.values):
        axes[0].text(x, y + 2, f"{y} ({y/len(df):.1%})", ha="center", fontweight="bold")
    axes[0].set_xlabel("Angiographic Narrowing Grade (num: 0-4)")
    axes[0].set_ylabel("Patient Count")
    axes[0].set_title("Severity Grade Distribution (Task B Target)")
    axes[0].grid(axis="y", linestyle=":", alpha=0.6)

    cls_counts = pd.Series(y_cls).value_counts().sort_index()
    axes[1].bar(["Negative (num=0)", "Positive (num>0)"], cls_counts.values, color=["#5cb85c", "#d9534f"], edgecolor="black", alpha=0.85)
    for i, y in enumerate(cls_counts.values):
        axes[1].text(i, y + 2, f"{y} ({y/len(df):.1%})", ha="center", fontweight="bold")
    axes[1].set_xlabel("Clinical Decision Target")
    axes[1].set_ylabel("Patient Count")
    axes[1].set_title("Binary Screening Target Distribution (Task A)")
    axes[1].grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig("figures/eda_label_dist.png", dpi=180)
    plt.close()

    # 2. 关键特征与标签的关系
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    ca_clean = df.dropna(subset=["ca"])
    ca_num = pd.crosstab(ca_clean["ca"], ca_clean["num"], normalize="index")
    ca_num.plot(kind="bar", stacked=True, ax=axes[0], colormap="Reds", edgecolor="black", alpha=0.85)
    axes[0].set_title("Fluoroscopy ca vs Disease Severity num")
    axes[0].set_xlabel("ca (Major Vessels Colored: 0-3)")
    axes[0].set_ylabel("Proportion")
    axes[0].legend(title="num", fontsize=8)

    for grade in range(5):
        subset = df[df["num"] == grade]["oldpeak"]
        axes[1].boxplot(subset, positions=[grade], widths=0.5, patch_artist=True,
                        boxprops=dict(facecolor="#f0ad4e", alpha=0.7),
                        medianprops=dict(color="black", lw=1.5))
    axes[1].set_title("Exercise ST Depression (oldpeak) vs num")
    axes[1].set_xlabel("Severity Grade num (0-4)")
    axes[1].set_ylabel("ST Depression (oldpeak)")
    axes[1].grid(axis="y", linestyle=":", alpha=0.6)

    for grade in range(5):
        subset = df[df["num"] == grade]["thalach"]
        axes[2].boxplot(subset, positions=[grade], widths=0.5, patch_artist=True,
                        boxprops=dict(facecolor="#5bc0de", alpha=0.7),
                        medianprops=dict(color="black", lw=1.5))
    axes[2].set_title("Max Heart Rate (thalach) vs num")
    axes[2].set_xlabel("Severity Grade num (0-4)")
    axes[2].set_ylabel("Max Heart Rate bpm (thalach)")
    axes[2].grid(axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig("figures/eda_feature_vs_label.png", dpi=180)
    plt.close()
    rows = []
    for c in feature_names:
        s = df[c]
        rows.append((c, f"{s.min():g}", f"{s.max():g}", f"{s.mean():.2f}", f"{s.std(ddof=0):.2f}", f"{s.median():g}", s.isna().sum()))
    show_table("Table 1. Cleveland 特征统计", ["特征", "最小", "最大", "均值", "标准差", "中位数", "缺失"], rows)
    print("各折样本数及正例比例:", [(len(te), round(y_cls[te].mean(), 4)) for _, te in load_cv_splits()])
    paired = df.dropna(subset=["ca"])
    print(f"ca 与 num 相等的样本数: {(paired['ca'] == paired['num']).sum()}/{len(paired)}")

def main():
    parser = argparse.ArgumentParser(description="复现 Assignment 4 的结果表与图")
    parser.add_argument("--mine-json", type=Path, help="保存用于课程基线脚本核对的本项目指标 JSON")
    args = parser.parse_args()
    mine_json = args.mine_json.resolve() if args.mine_json else None
    started = time.monotonic()
    with chdir(Path(__file__).resolve().parent):
        generate_eda_figures()
        verify_baselines(mine_json)
        diagrams.generate_all_diagrams()
        svm_c = classify.run_task_a()
        ridge_alpha = regress.run_task_b()
        ablations.run_ablations()
        ablations.run_extended_ablations_and_consistency()
        compare_regression_as_classifier(svm_c, ridge_alpha)
    print(f"已重新生成结果表与 figures/ 中的图表，耗时 {time.monotonic() - started:.1f} 秒。")

if __name__ == "__main__":
    main()
