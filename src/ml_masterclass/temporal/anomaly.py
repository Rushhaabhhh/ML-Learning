"""Anomaly detection: Isolation Forest (Liu et al., 2008) & Local Outlier Factor (LOF)."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from ml_masterclass.math_core.linalg import Matrix, Vector


def _c_factor(n: int) -> float:
    if n <= 1:
        return 0.0
    return 2.0 * (math.log(n - 1.0) + 0.5772156649) - (2.0 * (n - 1.0) / n)


@dataclass
class _IsoNode:
    feature: int | None = None
    split: float | None = None
    left: _IsoNode | None = None
    right: _IsoNode | None = None
    size: int = 0


class IsolationForest:
    def __init__(self, n_trees: int = 30, max_depth: int = 8, seed: int = 42) -> None:
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.seed = seed
        self.trees_: list[_IsoNode] = []
        self.n_train_: int = 0

    def _build(self, x: Matrix, depth: int, rng: random.Random) -> _IsoNode:
        if depth >= self.max_depth or len(x) <= 1:
            return _IsoNode(size=len(x))
        d = len(x[0])
        feat = rng.randrange(d)
        lo = min(row[feat] for row in x)
        hi = max(row[feat] for row in x)
        if hi - lo < 1e-12:
            return _IsoNode(size=len(x))
        split = rng.uniform(lo, hi)
        left = [row for row in x if row[feat] < split]
        right = [row for row in x if row[feat] >= split]
        return _IsoNode(
            feature=feat,
            split=split,
            left=self._build(left, depth + 1, rng),
            right=self._build(right, depth + 1, rng),
            size=len(x),
        )

    def _path_len(self, node: _IsoNode, pt: Vector, depth: int = 0) -> float:
        if node.feature is None or node.split is None:
            return depth + _c_factor(node.size)
        if pt[node.feature] < node.split:
            assert node.left is not None
            return self._path_len(node.left, pt, depth + 1)
        assert node.right is not None
        return self._path_len(node.right, pt, depth + 1)

    def fit(self, x: Matrix) -> IsolationForest:
        rng = random.Random(self.seed)
        self.n_train_ = len(x)
        self.trees_ = [self._build(x, 0, rng) for _ in range(self.n_trees)]
        return self

    def anomaly_scores(self, x: Matrix) -> Vector:
        """Scores closer to 1.0 indicate strong anomalies; <= 0.5 indicate normal points."""
        cn = _c_factor(self.n_train_) or 1.0
        return [
            2.0 ** (-(sum(self._path_len(t, pt) for t in self.trees_) / len(self.trees_)) / cn)
            for pt in x
        ]


def local_outlier_factor(x: Matrix, k: int = 3) -> Vector:
    """LOF scores (> 1.5 indicates local density outlier relative to k-nearest neighbors)."""
    n = len(x)
    dists = [[math.sqrt(sum((a - b) ** 2 for a, b in zip(x[i], x[j]))) for j in range(n)] for i in range(n)]
    neighbors = [sorted([j for j in range(n) if j != i], key=lambda j: dists[i][j])[:k] for i in range(n)]
    k_dist = [dists[i][neighbors[i][-1]] for i in range(n)]
    lrd = []
    for i in range(n):
        reach_sum = sum(max(k_dist[nb], dists[i][nb]) for nb in neighbors[i])
        lrd.append(k / max(reach_sum, 1e-12))
    return [sum(lrd[nb] for nb in neighbors[i]) / (k * max(lrd[i], 1e-12)) for i in range(n)]
