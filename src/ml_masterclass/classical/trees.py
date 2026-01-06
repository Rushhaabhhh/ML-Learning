"""CART Decision Tree Classifier (Gini / Entropy) & Regressor (Variance Reduction)."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from ml_masterclass.math_core.linalg import Matrix, Vector


@dataclass
class _TreeNode:
    feature: int | None = None
    threshold: float | None = None
    left: _TreeNode | None = None
    right: _TreeNode | None = None
    value: float | int | None = None


def _gini(labels: list[int]) -> float:
    n = len(labels)
    if n == 0:
        return 0.0
    counts = Counter(labels)
    return 1.0 - sum((c / n) ** 2 for c in counts.values())


def _entropy_labels(labels: list[int]) -> float:
    n = len(labels)
    if n == 0:
        return 0.0
    counts = Counter(labels)
    return -sum((c / n) * math.log2(c / n) for c in counts.values() if c > 0)


def _variance(vals: Vector) -> float:
    n = len(vals)
    if n == 0:
        return 0.0
    mu = sum(vals) / n
    return sum((v - mu) ** 2 for v in vals) / n


class DecisionTreeClassifier:
    def __init__(
        self,
        max_depth: int = 5,
        min_samples_split: int = 2,
        criterion: str = "gini",
        feature_subset: list[int] | None = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.criterion = criterion
        self.feature_subset = feature_subset
        self.root_: _TreeNode | None = None

    def _impurity(self, labels: list[int]) -> float:
        return _entropy_labels(labels) if self.criterion == "entropy" else _gini(labels)

    def fit(self, x: Matrix, y: list[int]) -> DecisionTreeClassifier:
        self.root_ = self._build(x, y, depth=0)
        return self

    def _build(self, x: Matrix, y: list[int], depth: int) -> _TreeNode:
        majority = Counter(y).most_common(1)[0][0]
        if depth >= self.max_depth or len(y) < self.min_samples_split or len(set(y)) == 1:
            return _TreeNode(value=majority)

        d = len(x[0])
        feats = self.feature_subset if self.feature_subset is not None else list(range(d))
        parent_imp = self._impurity(y)
        best_gain = 0.0
        best_split: tuple[int, float, list[int], list[int]] | None = None

        for j in feats:
            vals = sorted(set(row[j] for row in x))
            if len(vals) < 2:
                continue
            thresholds = [0.5 * (vals[k] + vals[k + 1]) for k in range(len(vals) - 1)]
            for thresh in thresholds:
                left_idx = [i for i, row in enumerate(x) if row[j] <= thresh]
                right_idx = [i for i, row in enumerate(x) if row[j] > thresh]
                if not left_idx or not right_idx:
                    continue
                gain = parent_imp - (
                    (len(left_idx) / len(y)) * self._impurity([y[i] for i in left_idx])
                    + (len(right_idx) / len(y)) * self._impurity([y[i] for i in right_idx])
                )
                if gain > best_gain:
                    best_gain = gain
                    best_split = (j, thresh, left_idx, right_idx)

        if best_split is None:
            return _TreeNode(value=majority)

        feat, thresh, l_idx, r_idx = best_split
        return _TreeNode(
            feature=feat,
            threshold=thresh,
            left=self._build([x[i] for i in l_idx], [y[i] for i in l_idx], depth + 1),
            right=self._build([x[i] for i in r_idx], [y[i] for i in r_idx], depth + 1),
        )

    def _predict_one(self, node: _TreeNode, row: Vector) -> int:
        if node.value is not None:
            return int(node.value)
        assert node.feature is not None and node.threshold is not None
        if row[node.feature] <= node.threshold:
            assert node.left is not None
            return self._predict_one(node.left, row)
        assert node.right is not None
        return self._predict_one(node.right, row)

    def predict(self, x: Matrix) -> list[int]:
        assert self.root_ is not None
        return [self._predict_one(self.root_, row) for row in x]


class DecisionTreeRegressor:
    def __init__(self, max_depth: int = 4, min_samples_split: int = 2, min_impurity_decrease: float = 0.0) -> None:
        self.min_impurity_decrease = min_impurity_decrease
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root_: _TreeNode | None = None

    def fit(self, x: Matrix, y: Vector) -> DecisionTreeRegressor:
        self.root_ = self._build(x, y, depth=0)
        return self

    def _build(self, x: Matrix, y: Vector, depth: int) -> _TreeNode:
        leaf_val = sum(y) / len(y)
        if depth >= self.max_depth or len(y) < self.min_samples_split or _variance(y) < 1e-12:
            return _TreeNode(value=leaf_val)

        parent_var = _variance(y)
        best_gain = 0.0
        best_split: tuple[int, float, list[int], list[int]] | None = None

        for j in range(len(x[0])):
            vals = sorted(set(row[j] for row in x))
            if len(vals) < 2:
                continue
            for k in range(len(vals) - 1):
                thresh = 0.5 * (vals[k] + vals[k + 1])
                l_idx = [i for i, row in enumerate(x) if row[j] <= thresh]
                r_idx = [i for i, row in enumerate(x) if row[j] > thresh]
                if not l_idx or not r_idx:
                    continue
                gain = parent_var - (
                    (len(l_idx) / len(y)) * _variance([y[i] for i in l_idx])
                    + (len(r_idx) / len(y)) * _variance([y[i] for i in r_idx])
                )
                if gain > best_gain:
                    best_gain = gain
                    best_split = (j, thresh, l_idx, r_idx)

        if best_split is None or best_gain < self.min_impurity_decrease:
            return _TreeNode(value=leaf_val)
        feat, thresh, l_idx, r_idx = best_split
        return _TreeNode(
            feature=feat,
            threshold=thresh,
            left=self._build([x[i] for i in l_idx], [y[i] for i in l_idx], depth + 1),
            right=self._build([x[i] for i in r_idx], [y[i] for i in r_idx], depth + 1),
        )

    def _predict_one(self, node: _TreeNode, row: Vector) -> float:
        if node.value is not None:
            return float(node.value)
        assert node.feature is not None and node.threshold is not None
        if row[node.feature] <= node.threshold:
            assert node.left is not None
            return self._predict_one(node.left, row)
        assert node.right is not None
        return self._predict_one(node.right, row)

    def predict(self, x: Matrix) -> Vector:
        assert self.root_ is not None
        return [self._predict_one(self.root_, row) for row in x]
