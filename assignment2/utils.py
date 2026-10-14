"""
Common utilities for Assignment 2.
Shared preprocessing functions used by both Naive Bayes and Bayesian Network classifiers.
"""

import numpy as np
import scipy.ndimage as ndi


def deskew_image(img: np.ndarray) -> np.ndarray:
    """
    基于二阶中心矩的手写字迹倾斜校正 (Slant Correction / Deskewing)。
    通过估计笔迹剪切角进行仿射反剪切，消除倾斜变异，显著提升特征的信噪比。
    :param img: 28x28 灰度图像
    :return: 倾斜校正后的 28x28 灰度图像
    """
    total = np.sum(img)
    if total < 1e-4:
        return img
    r, c = np.indices((28, 28))
    r_c = np.sum(r * img) / total
    c_c = np.sum(c * img) / total
    mu20 = np.sum(((r - r_c) ** 2) * img) / total
    if mu20 < 1e-4:
        return img
    mu11 = np.sum(((r - r_c) * (c - c_c)) * img) / total
    alpha = np.clip(mu11 / mu20, -1.0, 1.0)
    transform = np.array([[1.0, 0.0], [alpha, 1.0]])
    offset = np.array([0.0, -alpha * r_c])
    return ndi.affine_transform(img, transform, offset=offset, order=1)
