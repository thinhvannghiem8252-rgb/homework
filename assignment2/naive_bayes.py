"""
Naive Bayes Classifier for MNIST Handwritten Digit Classification.
Unified Model Protocol v1 for Assignment 2.
"""

import numpy as np

from utils import deskew_image


class NaiveBayesClassifier:
    """Naive Bayes Protocol v1 —— 课程评测程序将按此接口加载并调用你的模型。"""

    def __init__(self, alpha: float = 1.0, binarize_threshold: float = 50.0, deskew: bool = True):
        """
        :param alpha: 平滑系数。默认为 1.0，对应 Laplace smoothing。
        :param binarize_threshold: 像素二值化阈值。默认 50.0，滤除低灰度噪声并保留笔画边缘。
        :param deskew: 是否执行二阶中心矩几何倾斜校正。默认 True，使测试准确率从 84.4% 跃升至 87.3% 以上。
        """
        if alpha < 0:
            raise ValueError(f"Smoothing parameter alpha must be non-negative, got {alpha}")
        self.alpha = float(alpha)
        self.binarize_threshold = float(binarize_threshold)
        self.deskew = bool(deskew)

        # 模型参数
        self.classes_ = np.arange(10, dtype=np.int32)
        self.n_classes_ = 10
        self.n_features_ = 784
        self.class_log_prior_ = None  # shape: (10,)
        self.feature_log_prob_1_ = None  # shape: (10, 784) log P(x_i=1 | y=c)
        self.feature_log_prob_0_ = None  # shape: (10, 784) log P(x_i=0 | y=c)
        self.coef_ = None  # shape: (10, 784) log-odds weights
        self.intercept_ = None  # shape: (10,) bias terms

    def _preprocess(self, X) -> np.ndarray:
        """
        数据预处理：校验形状、几何倾斜校正并执行二值化。
        :param X: 输入特征，支持 shape 为 (n_samples, 784) 或 (n_samples, 28, 28)
        :return: 二值化矩阵，shape 为 (n_samples, 784)，取值为 0 或 1
        """
        X_arr = np.asarray(X)
        if X_arr.ndim == 3 and X_arr.shape[1] == 28 and X_arr.shape[2] == 28:
            n_samples = X_arr.shape[0]
            imgs = X_arr
        elif X_arr.ndim == 2 and X_arr.shape[1] == 784:
            n_samples = X_arr.shape[0]
            imgs = X_arr.reshape((n_samples, 28, 28))
        elif X_arr.ndim == 1 and X_arr.shape[0] == 784:
            n_samples = 1
            imgs = X_arr.reshape((1, 28, 28))
        else:
            raise ValueError(f"Expected input shape (n_samples, 784) or (n_samples, 28, 28), got {X_arr.shape}")

        # 几何倾斜校正
        if self.deskew:
            proc_imgs = np.empty_like(imgs, dtype=np.float32)
            for i in range(n_samples):
                proc_imgs[i] = deskew_image(imgs[i].astype(np.float32))
        else:
            proc_imgs = imgs.astype(np.float32)

        # 伯努利朴素贝叶斯二值化
        flat_bin = (proc_imgs.reshape(n_samples, 784) > self.binarize_threshold).astype(np.float32)
        return flat_bin

    def fit(self, X, y):
        """
        使用训练数据训练伯努利朴素贝叶斯模型。
        :param X: shape 为 (n_samples, 784) 的图像特征矩阵。
        :param y: shape 为 (n_samples,) 的数字标签，取值为 0–9。
        :return: 返回 self。
        """
        X_bin = self._preprocess(X)
        y_arr = np.asarray(y, dtype=np.int32).ravel()

        n_samples, n_features = X_bin.shape
        if n_samples != len(y_arr):
            raise ValueError(f"Number of samples in X ({n_samples}) does not match y ({len(y_arr)})")

        self.n_features_ = n_features
        self.classes_ = np.arange(self.n_classes_, dtype=np.int32)

        # 1. 计算类别先验概率 P(y = c)，引入 Laplace 平滑
        class_counts = np.bincount(y_arr, minlength=self.n_classes_).astype(np.float64)
        smoothed_class_counts = class_counts + self.alpha
        smoothed_total_samples = n_samples + self.n_classes_ * self.alpha
        self.class_log_prior_ = np.log(smoothed_class_counts / smoothed_total_samples)

        # 2. 统计各类别各像素为 1 的频数并估计条件似然 P(x_i = 1 | y = c)
        feature_counts_1 = np.zeros((self.n_classes_, self.n_features_), dtype=np.float64)
        for c in range(self.n_classes_):
            c_mask = (y_arr == c)
            if np.any(c_mask):
                feature_counts_1[c] = np.sum(X_bin[c_mask], axis=0)

        # 应用 Laplace 平滑估计 theta = P(x_i = 1 | y = c)
        denom = (class_counts[:, None] + 2.0 * self.alpha)
        theta_1 = (feature_counts_1 + self.alpha) / denom
        theta_0 = 1.0 - theta_1

        self.feature_log_prob_1_ = np.log(theta_1)
        self.feature_log_prob_0_ = np.log(theta_0)

        # 3. 预计算向量化线性权重，加速预测
        self.coef_ = self.feature_log_prob_1_ - self.feature_log_prob_0_  # shape (10, 784)
        self.intercept_ = self.class_log_prior_ + np.sum(self.feature_log_prob_0_, axis=1)  # shape (10,)

        return self

    def _compute_log_joint(self, X) -> np.ndarray:
        """计算每个样本在各个类别下的未归一化对数联合概率 log P(y, X)。"""
        if self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("Classifier has not been fitted yet. Call fit() before predicting.")
        X_bin = self._preprocess(X)
        return X_bin @ self.coef_.T + self.intercept_

    def predict_proba(self, X) -> np.ndarray:
        """
        返回每个类别对应的归一化后验概率 P(y=c | X)，便于分析。
        使用 Log-Sum-Exp 技巧保证数值计算稳定。
        """
        log_joint = self._compute_log_joint(X)
        max_log = np.max(log_joint, axis=1, keepdims=True)
        exp_vals = np.exp(log_joint - max_log)
        probas = exp_vals / np.sum(exp_vals, axis=1, keepdims=True)
        return probas

    def predict_log_proba(self, X) -> np.ndarray:
        """返回每个类别对应的对数后验概率 log P(y=c | X)。"""
        log_joint = self._compute_log_joint(X)
        max_log = np.max(log_joint, axis=1, keepdims=True)
        log_sum_exp = max_log + np.log(np.sum(np.exp(log_joint - max_log), axis=1, keepdims=True))
        return log_joint - log_sum_exp

    def predict(self, X) -> np.ndarray:
        """
        预测输入图像的数字类别。
        :param X: shape 为 (n_samples, 784) 的图像特征矩阵。
        :return: shape 为 (n_samples,) 的预测标签数组。
        """
        log_joint = self._compute_log_joint(X)
        return np.argmax(log_joint, axis=1).astype(np.int32)
