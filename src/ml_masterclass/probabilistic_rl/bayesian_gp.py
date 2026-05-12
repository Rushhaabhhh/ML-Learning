"""Exact Bayesian Linear Regression & Gaussian Process Regression (RBF kernel) with uncertainty."""

from __future__ import annotations

import math

from ml_masterclass.math_core.decompositions import inverse, solve_linear
from ml_masterclass.math_core.linalg import Matrix, Vector, dot, eye, mat_add, mat_scale, matmul, matvec, transpose


class BayesianLinearRegression:
    """Exact conjugate Gaussian posterior over weights: w | D ~ N(m_N, S_N)."""

    def __init__(self, prior_precision: float = 1.0, noise_precision: float = 25.0) -> None:
        self.alpha = prior_precision
        self.beta = noise_precision
        self.posterior_mean_: Vector = []
        self.posterior_cov_: Matrix = []

    def fit(self, x: Matrix, y: Vector) -> BayesianLinearRegression:
        d = len(x[0])
        xt = transpose(x)
        s_n_inv = mat_add(mat_scale(eye(d), self.alpha), mat_scale(matmul(xt, x), self.beta))
        self.posterior_cov_ = inverse(s_n_inv)
        self.posterior_mean_ = matvec(self.posterior_cov_, [self.beta * v for v in matvec(xt, y)])
        return self

    def predict(self, x: Matrix) -> tuple[Vector, Vector]:
        """Return `(predictive_means, predictive_variances)` incorporating epistemic + aleatoric noise."""
        means, variances = [], []
        for row in x:
            mu = dot(row, self.posterior_mean_)
            epistemic = dot(row, matvec(self.posterior_cov_, row))
            means.append(mu)
            variances.append((1.0 / self.beta) + epistemic)
        return means, variances


class GaussianProcessRegressor:
    """Non-parametric Gaussian Process Regression with RBF (Squared Exponential) kernel."""

    def __init__(self, length_scale: float = 1.0, signal_var: float = 1.0, noise_var: float = 1e-4) -> None:
        self.length_scale = length_scale
        self.signal_var = signal_var
        self.noise_var = noise_var
        self.x_train_: Matrix = []
        self.k_mat_: Matrix = []
        self.alpha_: Vector = []

    def _rbf(self, u: Vector, v: Vector) -> float:
        sq = sum((a - b) ** 2 for a, b in zip(u, v))
        return self.signal_var * math.exp(-0.5 * sq / (self.length_scale**2))

    def fit(self, x: Matrix, y: Vector) -> GaussianProcessRegressor:
        n = len(x)
        self.x_train_ = [row[:] for row in x]
        k = [[self._rbf(x[i], x[j]) + (self.noise_var if i == j else 0.0) for j in range(n)] for i in range(n)]
        self.k_mat_ = k
        self.alpha_ = solve_linear(k, list(y))
        return self

    def predict(self, x_test: Matrix) -> tuple[Vector, Vector]:
        means, variances = [], []
        for xt in x_test:
            k_star = [self._rbf(xt, xtr) for xtr in self.x_train_]
            mu = dot(k_star, self.alpha_)
            v = solve_linear(self.k_mat_, k_star)
            var = max(0.0, self._rbf(xt, xt) - dot(k_star, v))
            means.append(mu)
            variances.append(var)
        return means, variances
