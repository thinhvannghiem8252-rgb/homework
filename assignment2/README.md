# 手写数字识别：朴素贝叶斯与小型贝叶斯网络 (Assignment 2)

**提交人**：杨炳欣 / 2023521006  
**对应课程**：人工智能（第 5 章 概率推理与贝叶斯准则；第 6 章 贝叶斯网络）  
**实验报告**：详见 [`report.md`](report.md)  

---

## 项目简介

本项目针对标准 MNIST 手写数字 0–9 进行十分类，纯自主实现了两种生成式概率图模型：
1. **伯努利朴素贝叶斯分类器（Bernoulli Naive Bayes）**：基于 784 维像素特征，结合二阶中心矩倾斜校正与 Log-Odds 线性推断，测试集准确率达到 **87.34%**；
2. **小型手工贝叶斯网络分类器（Small Handcrafted Bayesian Network）**：提取 12 维强语义几何与拓扑特征，手工构建因果 DAG 拓扑网络，测试集准确率达到 **69.75%**，并在数字 9 的分类 F1 上取得突破（80.71% 优于朴素贝叶斯）。

两个模型的核心概率建模、参数统计与预测逻辑均为纯原生 Python 与 NumPy 实现，无任何第三方现成贝叶斯库调用。

---

## 文件结构

```
assignment2/
├── naive_bayes.py       # Naive Bayes 统一协议模型类 (NaiveBayesClassifier)
├── bayes_net.py         # Small Bayesian Network 统一协议模型类 (BayesNetClassifier) 与特征提取器
├── utils.py             # 公共几何与图像处理工具库 (二阶中心矩倾斜校正 deskew_image)
├── main.py              # 全流程训练、评测与可视化图表生成主程序
├── mnist_loader.py      # 标准 MNIST IDX 二进制数据流解析器
├── test_protocol.py     # 统一协议接口与 DAG 拓扑硬性约束自动化测试脚本
├── requirements.txt     # Python 环境依赖清单 (numpy, scipy, matplotlib)
├── results_summary.json # 评测指标与混淆矩阵完整持久化数据
├── report.md            # 学术级详细实验报告 (含实验原理推导与准确度计算确定机制)
├── figures/             # 存放全套 8 幅高清科研可视化图表
└── .gitignore           # Git 过滤规则，确保 MNIST 原始大文件不入库
```

---

## 快速复现与评测

### 1. 运行协议合规性单元测试
```bash
python test_protocol.py
```

### 2. 运行端到端训练与全指标评测
```bash
python main.py
```
*注：评测主程序支持自动检测并加载 MNIST 数据集，执行两模型拟合评测，并将全套 8 幅可视化图表自动保存至 `figures/` 目录。*

---

## 核心评测结果概览

| 评测指标 (10,000 测试集) | 伯努利朴素贝叶斯 (Naive Bayes) | 小型贝叶斯网络 (Bayesian Network) |
| :--- | :---: | :---: |
| **Accuracy (总准确率)** | **87.34%** | **69.75%** |
| **Macro Precision (宏查准率)** | **87.34%** | **68.41%** |
| **Macro Recall (宏查全率)** | **87.15%** | **69.15%** |
| **Macro F1 (宏 F1 分数)** | **87.19%** | **68.53%** |
| **训练耗时 (60,000 样本)** | 5.77 秒 | 10.67 秒 |
| **推理耗时 (10,000 样本)** | 0.98 秒 | 1.57 秒 |
