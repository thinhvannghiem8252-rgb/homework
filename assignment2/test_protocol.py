"""
Unit Tests and Verification Suite for Assignment 2.
Verifies Protocol Compliance, Interface Signatures, and DAG Constraints.
"""

import os
import sys
import unittest
from pathlib import Path
import numpy as np

CURRENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CURRENT_DIR))

from naive_bayes import NaiveBayesClassifier
from bayes_net import (
    BayesNetClassifier,
    extract_features,
    FEATURE_NAMES,
    FEATURE_PARENTS,
    FEATURE_CARDINALITIES,
)
from utils import deskew_image


class TestAssignment2(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        self.n_samples = 20
        self.X_2d = np.random.randint(0, 256, (self.n_samples, 784), dtype=np.uint8)
        self.X_3d = np.random.randint(0, 256, (self.n_samples, 28, 28), dtype=np.uint8)
        self.y = np.random.randint(0, 10, self.n_samples, dtype=np.int64)

    def test_naive_bayes_protocol(self):
        """测试 NaiveBayesClassifier 严格遵循统一协议接口"""
        clf = NaiveBayesClassifier(alpha=1.0)
        # 1. fit 接口
        ret = clf.fit(self.X_2d, self.y)
        self.assertIs(ret, clf, "fit() must return self")

        # 2. predict 接口
        preds_2d = clf.predict(self.X_2d)
        self.assertEqual(preds_2d.shape, (self.n_samples,), "predict() output shape must be (n_samples,)")
        self.assertTrue(np.issubdtype(preds_2d.dtype, np.integer), "predict() labels must be integers")
        self.assertTrue(np.all((preds_2d >= 0) & (preds_2d <= 9)), "predict() labels must be in 0..9")

        # 3. 3D 输入自适应
        preds_3d = clf.predict(self.X_3d)
        self.assertEqual(preds_3d.shape, (self.n_samples,))

        # 4. predict_proba 接口
        proba = clf.predict_proba(self.X_2d)
        self.assertEqual(proba.shape, (self.n_samples, 10), "predict_proba shape must be (n_samples, 10)")
        self.assertTrue(np.all(proba >= 0.0), "Probabilities must be non-negative")
        self.assertTrue(np.allclose(np.sum(proba, axis=1), 1.0), "Probabilities must sum to 1.0")

    def test_extract_features_protocol(self):
        """测试 extract_features 函数规范与离散取值范围"""
        feats_2d = extract_features(self.X_2d)
        self.assertEqual(feats_2d.shape[0], self.n_samples)
        k = feats_2d.shape[1]
        self.assertTrue(6 <= k <= 12, f"Feature count k must be between 6 and 12, got {k}")

        feats_3d = extract_features(self.X_3d)
        self.assertEqual(feats_3d.shape, feats_2d.shape)

        # 检验每个特征状态数在 2-5 之间，且取值合法
        for col_idx in range(k):
            vals = feats_2d[:, col_idx]
            self.assertTrue(np.issubdtype(vals.dtype, np.integer), f"Feature {col_idx} must be integer")
            card = FEATURE_CARDINALITIES[col_idx]
            self.assertTrue(2 <= card <= 5, f"Feature {col_idx} cardinality must be in [2, 5], got {card}")
            self.assertTrue(np.all(vals >= 0), f"Feature {col_idx} values must be >= 0")
            self.assertTrue(np.all(vals < card), f"Feature {col_idx} values must be < {card}")

    def test_bayes_net_protocol(self):
        """测试 BayesNetClassifier 严格遵循统一协议接口"""
        clf = BayesNetClassifier(alpha=1.0)
        # 1. fit 接口
        ret = clf.fit(self.X_2d, self.y)
        self.assertIs(ret, clf, "fit() must return self")

        # 2. predict 接口
        preds = clf.predict(self.X_2d)
        self.assertEqual(preds.shape, (self.n_samples,), "predict() output shape must be (n_samples,)")
        self.assertTrue(np.issubdtype(preds.dtype, np.integer))
        self.assertTrue(np.all((preds >= 0) & (preds <= 9)))

        # 3. 3D 输入自适应
        preds_3d = clf.predict(self.X_3d)
        self.assertEqual(preds_3d.shape, (self.n_samples,))

        # 4. predict_proba 接口
        proba = clf.predict_proba(self.X_2d)
        self.assertEqual(proba.shape, (self.n_samples, 10))
        self.assertTrue(np.all(proba >= 0.0))
        self.assertTrue(np.allclose(np.sum(proba, axis=1), 1.0))

    def test_dag_constraints(self):
        """测试贝叶斯网络 DAG 结构硬性约束"""
        k = len(FEATURE_NAMES)
        self.assertTrue(6 <= k <= 12, f"Node count must be Class + 6-12 features, got {k} features")

        # 统计特征间有向边数
        feature_edge_count = sum(len(parents) for parents in FEATURE_PARENTS.values())
        self.assertGreaterEqual(
            feature_edge_count, 2,
            f"Must have at least 2 directed edges between features, found {feature_edge_count}"
        )

        # 检查每个特征节点的父节点数 <= 2 (包括隐式的类别父节点 Y)
        for node_idx, parents in FEATURE_PARENTS.items():
            total_parents = len(parents) + 1  # +1 for root class node Y
            self.assertLessEqual(
                total_parents, 2,
                f"Feature node {node_idx} has {total_parents} parents, exceeding limit of 2"
            )

        # 检查 DAG 无环性 (拓扑排序)
        in_degree = {i: 0 for i in range(k)}
        adj = {i: [] for i in range(k)}
        for child, parents in FEATURE_PARENTS.items():
            for p in parents:
                adj[p].append(child)
                in_degree[child] += 1

        queue = [i for i, deg in in_degree.items() if deg == 0]
        visited_count = 0
        while queue:
            curr = queue.pop(0)
            visited_count += 1
            for nxt in adj[curr]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    queue.append(nxt)

        self.assertEqual(visited_count, k, "Cycle detected in feature dependencies! Must be a DAG.")

    def test_deskew_utility(self):
        """测试 utils.deskew_image 函数对全零和普通图像的健壮性"""
        blank = np.zeros((28, 28), dtype=np.float32)
        out_blank = deskew_image(blank)
        self.assertEqual(out_blank.shape, (28, 28))

        img = np.random.randint(0, 256, (28, 28), dtype=np.uint8).astype(np.float32)
        out_img = deskew_image(img)
        self.assertEqual(out_img.shape, (28, 28))

    def test_no_prohibited_libraries(self):
        """测试代码中没有直接调用禁用的现成库"""
        with open(CURRENT_DIR / "naive_bayes.py", "r", encoding="utf-8") as f:
            nb_code = f.read()
        self.assertNotIn("sklearn.naive_bayes", nb_code, "Disallowed import: sklearn.naive_bayes")

        with open(CURRENT_DIR / "bayes_net.py", "r", encoding="utf-8") as f:
            bn_code = f.read()
        self.assertNotIn("pgmpy", bn_code, "Disallowed import: pgmpy")
        self.assertNotIn("bnlearn", bn_code, "Disallowed import: bnlearn")
        self.assertNotIn("sklearn", bn_code, "Disallowed import: sklearn in bayes_net")

        if (CURRENT_DIR / "utils.py").exists():
            with open(CURRENT_DIR / "utils.py", "r", encoding="utf-8") as f:
                utils_code = f.read()
            self.assertNotIn("sklearn", utils_code, "Disallowed import: sklearn in utils.py")
            self.assertNotIn("pgmpy", utils_code, "Disallowed import: pgmpy in utils.py")


if __name__ == "__main__":
    unittest.main()

