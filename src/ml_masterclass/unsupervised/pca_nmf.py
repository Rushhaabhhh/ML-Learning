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


class KernelPCA:
    """RBF Kernel PCA via eigendecomposition of the double-centered Gram matrix."""

    def __init__(self, n_components: int = 2, gamma: float = 0.5) -> None:
        self.n_components = n_components
        self.gamma = gamma

    def fit_transform(self, x: Matrix) -> Matrix:
        n = len(x)
        k_mat = [
            [math.exp(-self.gamma * sum((a - b) ** 2 for a, b in zip(x[i], x[j]))) for j in range(n)]
            for i in range(n)
        ]
        row_means = [sum(row) / n for row in k_mat]
        grand_mean = sum(row_means) / n
        k_centered = [
            [k_mat[i][j] - row_means[i] - row_means[j] + grand_mean for j in range(n)]
            for i in range(n)
        ]
        eigvals, eigvecs = jacobi_eigen_symmetric(k_centered)
        k = min(self.n_components, n)
        return [
            [eigvecs[i][c] * math.sqrt(max(eigvals[c], 0.0)) for c in range(k)]
            for i in range(n)
        ]


class NMF:
    """Lee & Seung multiplicative updates for V ≈ W H (non-negative parts-based decomposition)."""

    def __init__(self, n_components: int = 2, max_iter: int = 200, seed: int = 42) -> None:
        self.n_components = n_components
        self.max_iter = max_iter
        self.seed = seed
        self.w_: Matrix = []
        self.h_: Matrix = []

    def fit_transform(self, v: Matrix) -> tuple[Matrix, Matrix]:
        rng = random.Random(self.seed)
        m, n = len(v), len(v[0])
        k = self.n_components
        w = [[rng.uniform(0.1, 1.0) for _ in range(k)] for _ in range(m)]
        h = [[rng.uniform(0.1, 1.0) for _ in range(n)] for _ in range(k)]
        eps = 1e-9

        for _ in range(self.max_iter):
            # Update H
            wtv = matmul(transpose(w), v)
            wtwh = matmul(matmul(transpose(w), w), h)
            h = [[h[i][j] * wtv[i][j] / (wtwh[i][j] + eps) for j in range(n)] for i in range(k)]
            # Update W
            vht = matmul(v, transpose(h))
            whht = matmul(w, matmul(h, transpose(h)))
            w = [[w[i][j] * vht[i][j] / (whht[i][j] + eps) for j in range(k)] for i in range(m)]

        self.w_, self.h_ = w, h
        return w, h
