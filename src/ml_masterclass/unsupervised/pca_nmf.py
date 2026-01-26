"""PCA (via SVD), Kernel PCA (RBF centered Gram matrix), and Non-negative Matrix Factorization."""

from __future__ import annotations

import math

import random

from ml_masterclass.math_core.eigen_svd import jacobi_eigen_symmetric, svd_thin

from ml_masterclass.math_core.linalg import Matrix, Vector, dot, matmul, transpose

class PCA:
    def __init__(self, n_components: int = 2) -> None:
        self.n_components = n_components
        self.mean_: Vector = []
        self.components_: Matrix = []
        self.explained_variance_ratio_: Vector = []

    def fit(self, x: Matrix) -> PCA:
        n, d = len(x), len(x[0])
        self.mean_ = [sum(row[j] for row in x) / n for j in range(d)]
        centered = [[row[j] - self.mean_[j] for j in range(d)] for row in x]
        _, singular_vals, vt = svd_thin(centered)
        variances = [(s * s) / max(1, n - 1) for s in singular_vals]
        total_var = sum(variances) or 1.0
        k = min(self.n_components, len(vt))
        self.components_ = vt[:k]
        self.explained_variance_ratio_ = [v / total_var for v in variances[:k]]
        return self

    def transform(self, x: Matrix) -> Matrix:
        centered = [[row[j] - self.mean_[j] for j in range(len(row))] for row in x]
        return [[dot(row, comp) for comp in self.components_] for row in centered]

    def fit_transform(self, x: Matrix) -> Matrix:
        return self.fit(x).transform(x)
