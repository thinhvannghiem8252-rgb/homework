"""
Small Bayesian Network Classifier for MNIST Handwritten Digit Classification.
Unified Model Protocol v1 for Assignment 2.
"""

import numpy as np
import scipy.ndimage as ndi

from utils import deskew_image



# 特征名称与语义定义 (共 12 个具有高判别力几何与拓扑语义的特征)
FEATURE_NAMES = [
    "F0_total_ink",          # 整体墨迹密度 (总像素强度归一化)
    "F1_top_density",        # 上部区域墨迹占比 (行 0~9 墨迹占总墨迹的比例)
    "F2_bottom_density",     # 下部区域墨迹占比 (行 18~27 墨迹占总墨迹的比例)
    "F3_left_density",       # 左部区域墨迹占比 (列 0~9 墨迹占总墨迹的比例)
    "F4_right_density",      # 右部区域墨迹占比 (列 18~27 墨迹占总墨迹的比例)
    "F5_center_density",     # 中心核心区域墨迹占比 (行 8~19, 列 8~19 墨迹占总墨迹比例)
    "F6_h_symmetry",         # 水平左右镜像对称度 (基于水平翻转 Jaccard 重叠率)
    "F7_v_symmetry",         # 垂直上下镜像对称度 (基于垂直翻转 Jaccard 重叠率)
    "F8_aspect_ratio",       # 边界框宽高比 (Bounding Box Width / Height)
    "F9_top_holes",          # 顶部区域闭合空洞/环拓扑存在性 (0=无顶环, 1=有顶环)
    "F10_bot_holes",         # 底部区域闭合空洞/环拓扑存在性 (0=无底环, 1=有底环)
    "F11_vertical_centroid", # 纵向质心相对位置 (行加权质心归一化高度)
]

# 各特征离散状态数 (10 个连续特征离散化为 5 档 0~4；2 个拓扑特征离散化为 2 档 0~1)
FEATURE_CARDINALITIES = [5, 5, 5, 5, 5, 5, 5, 5, 5, 2, 2, 5]

# 基于标准 MNIST 训练集统计得到的 5 分位阈值
FEATURE_THRESHOLDS = {
    "total_ink": (0.0928, 0.1165, 0.1384, 0.1661),
    "top_density": (0.2153, 0.2527, 0.2786, 0.3071),
    "bottom_density": (0.2538, 0.2989, 0.3225, 0.3483),
    "left_density": (0.0338, 0.0992, 0.1469, 0.1980),
    "right_density": (0.0796, 0.1556, 0.2077, 0.2626),
    "center_density": (0.4584, 0.5494, 0.6136, 0.6702),
    "h_symmetry": (0.2831, 0.3484, 0.4115, 0.4960),
    "v_symmetry": (0.2154, 0.2823, 0.3590, 0.5002),
    "aspect_ratio": (0.6000, 0.7000, 0.8000, 0.9000),
    "v_centroid": (0.4891, 0.4961, 0.5034, 0.5106),
}

# 手工设计的 DAG 依赖关系：{node_idx: [parent_feature_idx, ...]}
FEATURE_PARENTS = {
    0: [],      # F0 (total_ink): Parents = {Y}
    1: [9],     # F1 (top_density): Parents = {Y, F9_top_holes} (顶环直接决定顶部墨迹)
    2: [10],    # F2 (bottom_density): Parents = {Y, F10_bot_holes} (底环直接决定底部墨迹)
    3: [],      # F3 (left_density): Parents = {Y}
    4: [3],     # F4 (right_density): Parents = {Y, F3_left_density} (左右墨迹横向配平)
    5: [0],     # F5 (center_density): Parents = {Y, F0_total_ink} (笔画粗细直接影响字心饱满度)
    6: [8],     # F6 (h_symmetry): Parents = {Y, F8_aspect_ratio} (字形宽高比严重影响横向对称容差)
    7: [],      # F7 (v_symmetry): Parents = {Y}
    8: [],      # F8 (aspect_ratio): Parents = {Y}
    9: [],      # F9 (top_holes): Parents = {Y}
    10: [],     # F10 (bot_holes): Parents = {Y}
    11: [1],    # F11 (vertical_centroid): Parents = {Y, F1_top_density} (顶部墨迹密度直接制约纵向质心)
}


def extract_features(X, deskew: bool = True) -> np.ndarray:
    """
    从原始 784 维图像中提取离散特征。
    统一协议要求：课程评测程序将按此接口加载并调用。
    
    提取 12 个具有高判别力的几何与拓扑离散特征：
      - F0: 整体墨迹密度 (5 档: 0~4)
      - F1: 上部区域墨迹占比 (5 档: 0~4)
      - F2: 下部区域墨迹占比 (5 档: 0~4)
      - F3: 左部区域墨迹占比 (5 档: 0~4)
      - F4: 右部区域墨迹占比 (5 档: 0~4)
      - F5: 中心核心区域墨迹占比 (5 档: 0~4)
      - F6: 水平左右对称度 (5 档: 0~4)
      - F7: 垂直上下对称度 (5 档: 0~4)
      - F8: 边界框宽高比 (5 档: 0~4)
      - F9: 顶部闭合空洞/环拓扑存在性 (2 档: 0, 1)
      - F10: 底部闭合空洞/环拓扑存在性 (2 档: 0, 1)
      - F11: 纵向质心相对位置 (5 档: 0~4)
      
    :param X: shape 为 (n_samples, 784) 的原始图像特征矩阵，或 (n_samples, 28, 28)。
    :param deskew: 是否执行二阶中心矩字迹倾斜校正。默认 True。
    :return: shape 为 (n_samples, 12) 的离散特征矩阵，整数类型。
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

    if deskew:
        proc_imgs = np.empty_like(imgs, dtype=np.float32)
        for i in range(n_samples):
            proc_imgs[i] = deskew_image(imgs[i].astype(np.float32))
    else:
        proc_imgs = imgs.astype(np.float32)

    eps = 1e-5
    total_val = np.sum(proc_imgs, axis=(1, 2))  # shape: (N,)
    norm_total = total_val + eps

    # F0: 整体墨迹密度
    f_total_ink = total_val / (28.0 * 28.0 * 255.0)

    # F1: 上部区域 (行 0~9) 墨迹占比
    f_top = np.sum(proc_imgs[:, :10, :], axis=(1, 2)) / norm_total

    # F2: 下部区域 (行 18~27) 墨迹占比
    f_bottom = np.sum(proc_imgs[:, 18:, :], axis=(1, 2)) / norm_total

    # F3: 左部区域 (列 0~9) 墨迹占比
    f_left = np.sum(proc_imgs[:, :, :10], axis=(1, 2)) / norm_total

    # F4: 右部区域 (列 18~27) 墨迹占比
    f_right = np.sum(proc_imgs[:, :, 18:], axis=(1, 2)) / norm_total

    # F5: 中心核心区域 (行 8~19, 列 8~19) 墨迹占比
    f_center = np.sum(proc_imgs[:, 8:20, 8:20], axis=(1, 2)) / norm_total

    # F6: 水平/左右镜像对称度
    flip_h = proc_imgs[:, :, ::-1]
    f_h_sym = np.sum(np.minimum(proc_imgs, flip_h), axis=(1, 2)) / (
        np.sum(np.maximum(proc_imgs, flip_h), axis=(1, 2)) + eps
    )

    # F7: 垂直/上下镜像对称度
    flip_v = proc_imgs[:, ::-1, :]
    f_v_sym = np.sum(np.minimum(proc_imgs, flip_v), axis=(1, 2)) / (
        np.sum(np.maximum(proc_imgs, flip_v), axis=(1, 2)) + eps
    )

    # F11: 纵向质心相对位置
    r_coords = np.arange(28, dtype=np.float32)
    r_sum = np.sum(proc_imgs, axis=2)
    f_v_cent = np.sum(r_sum * r_coords, axis=1) / norm_total / 28.0

    # F8: 边界框宽高比 与 F9/F10: 顶部与底部闭合空洞拓扑数
    bin_imgs = (proc_imgs > 50).astype(np.uint8)

    # 向量化计算边界框宽高比（Bounding Box Aspect Ratio）
    rows_any = np.any(bin_imgs, axis=2)  # (N, 28) 每行是否有墨迹
    cols_any = np.any(bin_imgs, axis=1)  # (N, 28) 每列是否有墨迹
    has_ink = np.any(rows_any, axis=1)   # (N,) 图像是否有任何墨迹
    rmin = np.argmax(rows_any, axis=1).astype(np.float32)
    rmax = (27 - np.argmax(rows_any[:, ::-1], axis=1)).astype(np.float32)
    cmin = np.argmax(cols_any, axis=1).astype(np.float32)
    cmax = (27 - np.argmax(cols_any[:, ::-1], axis=1)).astype(np.float32)
    aspect_ratios = np.where(has_ink, (cmax - cmin + 1.0) / (rmax - rmin + 1.0), 0.5)

    # F9/F10: 顶部与底部闭合空洞拓扑数（需逐样本连通域分析，无法向量化）
    top_holes = np.zeros(n_samples, dtype=np.int32)
    bot_holes = np.zeros(n_samples, dtype=np.int32)
    for i in range(n_samples):
        inv = 1 - bin_imgs[i]
        labeled, num_features = ndi.label(inv)
        border_labels = (
            set(np.unique(labeled[0, :]))
            | set(np.unique(labeled[-1, :]))
            | set(np.unique(labeled[:, 0]))
            | set(np.unique(labeled[:, -1]))
        )
        th, bh = 0, 0
        for lbl in range(1, num_features + 1):
            if lbl not in border_labels:
                coords = np.where(labeled == lbl)
                if np.mean(coords[0]) < 14:
                    th += 1
                else:
                    bh += 1
        top_holes[i] = min(th, 1)
        bot_holes[i] = min(bh, 1)

    # 5 分位离散化辅助函数
    def _discretize_5(arr: np.ndarray, q: tuple) -> np.ndarray:
        return np.select(
            [arr < q[0], arr < q[1], arr < q[2], arr < q[3]],
            [0, 1, 2, 3],
            default=4
        )

    d0 = _discretize_5(f_total_ink, FEATURE_THRESHOLDS["total_ink"])
    d1 = _discretize_5(f_top, FEATURE_THRESHOLDS["top_density"])
    d2 = _discretize_5(f_bottom, FEATURE_THRESHOLDS["bottom_density"])
    d3 = _discretize_5(f_left, FEATURE_THRESHOLDS["left_density"])
    d4 = _discretize_5(f_right, FEATURE_THRESHOLDS["right_density"])
    d5 = _discretize_5(f_center, FEATURE_THRESHOLDS["center_density"])
    d6 = _discretize_5(f_h_sym, FEATURE_THRESHOLDS["h_symmetry"])
    d7 = _discretize_5(f_v_sym, FEATURE_THRESHOLDS["v_symmetry"])
    d8 = _discretize_5(aspect_ratios, FEATURE_THRESHOLDS["aspect_ratio"])
    d9 = top_holes
    d10 = bot_holes
    d11 = _discretize_5(f_v_cent, FEATURE_THRESHOLDS["v_centroid"])

    features = np.column_stack([d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11]).astype(np.int32)
    return features


class BayesNetClassifier:
    """Small Bayesian Network Protocol v1 —— 课程评测程序将按此接口加载并调用你的模型。"""

    def __init__(self, alpha: float = 1.0, deskew: bool = True):
        """
        :param alpha: 平滑系数。默认为 1.0，对应 Laplace smoothing。
        :param deskew: 是否执行二阶中心矩几何倾斜校正。默认 True，使测试准确率提升至接近 70%。
        """
        if alpha < 0:
            raise ValueError(f"Smoothing parameter alpha must be non-negative, got {alpha}")
        self.alpha = float(alpha)
        self.deskew = bool(deskew)
        self.n_classes_ = 10
        self.classes_ = np.arange(10, dtype=np.int32)
        self.feature_names = FEATURE_NAMES
        self.n_features = len(FEATURE_NAMES)
        self.feature_cardinalities = FEATURE_CARDINALITIES
        self.feature_parents = FEATURE_PARENTS

        # 概率分布参数
        self.class_log_prior_ = None  # shape: (10,) log P(Y=c)
        self.log_cpts_ = {}  # 存放每个特征节点的对数条件概率表

    def fit(self, X, y):
        """
        使用训练数据训练贝叶斯网络。
        :param X: shape 为 (n_samples, 784) 的原始图像特征矩阵。
        :param y: shape 为 (n_samples,) 的数字标签，取值为 0–9。
        :return: 返回 self。
        """
        F = extract_features(X, deskew=self.deskew)
        self.train_features_ = F  # 保存训练特征用于可视化分析
        y_arr = np.asarray(y, dtype=np.int32).ravel()
        n_samples, n_feats = F.shape
        if n_samples != len(y_arr):
            raise ValueError(f"Number of samples in X ({n_samples}) does not match y ({len(y_arr)})")

        # 1. 学习根节点 Y 的先验分布 P(Y = c)，应用 Laplace 平滑
        class_counts = np.bincount(y_arr, minlength=self.n_classes_).astype(np.float64)
        smoothed_class_counts = class_counts + self.alpha
        smoothed_total_samples = n_samples + self.n_classes_ * self.alpha
        self.class_log_prior_ = np.log(smoothed_class_counts / smoothed_total_samples)

        # 2. 使用向量化频数统计估计各特征节点的 CPT（条件概率表），应用 Laplace 平滑
        self.log_cpts_ = {}
        class_counts = np.bincount(y_arr, minlength=self.n_classes_).astype(np.float64)

        for i in range(self.n_features):
            K_i = self.feature_cardinalities[i]
            parents = self.feature_parents.get(i, [])

            if len(parents) == 0:
                # 仅有类别父节点 Y：CPT shape 为 (n_classes, K_i)
                # 向量化：构造联合索引 (class * K_i + feature_val) 并一次性统计频数
                combined = y_arr * K_i + F[:, i]
                counts = np.bincount(combined, minlength=self.n_classes_ * K_i)
                counts_2d = counts[:self.n_classes_ * K_i].reshape(self.n_classes_, K_i).astype(np.float64)
                cpt = (counts_2d + self.alpha) / (class_counts[:, None] + K_i * self.alpha)
                self.log_cpts_[i] = np.log(cpt)

            elif len(parents) == 1:
                # 父节点为 Y 和特征父节点 F_p：CPT shape 为 (n_classes, K_p, K_i)
                p_idx = parents[0]
                K_p = self.feature_cardinalities[p_idx]
                # 向量化：构造三维联合索引 (class * K_p * K_i + parent_val * K_i + feature_val)
                combined = y_arr * (K_p * K_i) + F[:, p_idx] * K_i + F[:, i]
                total_bins = self.n_classes_ * K_p * K_i
                counts = np.bincount(combined, minlength=total_bins)
                counts_3d = counts[:total_bins].reshape(self.n_classes_, K_p, K_i).astype(np.float64)
                # 父状态组合计数
                parent_combined = y_arr * K_p + F[:, p_idx]
                parent_counts = np.bincount(parent_combined, minlength=self.n_classes_ * K_p)
                parent_totals = parent_counts[:self.n_classes_ * K_p].reshape(self.n_classes_, K_p).astype(np.float64)
                cpt = (counts_3d + self.alpha) / (parent_totals[:, :, None] + K_i * self.alpha)
                self.log_cpts_[i] = np.log(cpt)
            else:
                raise ValueError(f"Feature node {i} has {len(parents)} parents, exceeding max limit of 1 other feature.")


        return self

    def _compute_log_joint(self, X) -> np.ndarray:
        """
        计算每个样本针对 10 个类别的未归一化对数联合概率：
        log P(y, F1, ..., Fk) = log P(y) + sum_i log P(F_i | Parents(F_i))
        """
        if self.class_log_prior_ is None or not self.log_cpts_:
            raise RuntimeError("Classifier has not been fitted yet. Call fit() before predicting.")

        F = extract_features(X, deskew=self.deskew)
        n_samples = F.shape[0]

        log_joint = np.zeros((n_samples, self.n_classes_), dtype=np.float64)
        log_joint += self.class_log_prior_[None, :]

        for i in range(self.n_features):
            log_cpt = self.log_cpts_[i]
            parents = self.feature_parents.get(i, [])

            if len(parents) == 0:
                term = log_cpt[:, F[:, i]].T  # (n_samples, 10)
                log_joint += term
            elif len(parents) == 1:
                p_idx = parents[0]
                term = log_cpt[:, F[:, p_idx], F[:, i]].T  # (n_samples, 10)
                log_joint += term

        return log_joint

    def predict_proba(self, X) -> np.ndarray:
        """
        返回每个类别对应的归一化后验概率 P(y=c | F)，便于分析。
        :param X: shape 为 (n_samples, 784) 的原始图像特征矩阵。
        :return: shape 为 (n_samples, 10) 的概率矩阵。
        """
        log_joint = self._compute_log_joint(X)
        max_log = np.max(log_joint, axis=1, keepdims=True)
        exp_vals = np.exp(log_joint - max_log)
        probas = exp_vals / np.sum(exp_vals, axis=1, keepdims=True)
        return probas

    def predict_log_proba(self, X) -> np.ndarray:
        """返回每个类别对应的对数后验概率 log P(y=c | F)。"""
        log_joint = self._compute_log_joint(X)
        max_log = np.max(log_joint, axis=1, keepdims=True)
        log_sum_exp = max_log + np.log(np.sum(np.exp(log_joint - max_log), axis=1, keepdims=True))
        return log_joint - log_sum_exp

    def predict(self, X) -> np.ndarray:
        """
        预测输入图像的数字类别。
        :param X: shape 为 (n_samples, 784) 的原始图像特征矩阵。
        :return: shape 为 (n_samples,) 的预测标签数组。
        """
        log_joint = self._compute_log_joint(X)
        return np.argmax(log_joint, axis=1).astype(np.int32)
