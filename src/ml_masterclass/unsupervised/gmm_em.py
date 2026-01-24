"""Diagonal-covariance Gaussian Mixture Model trained via Expectation-Maximization (EM)."""

from __future__ import annotations

import math

from ml_masterclass.math_core.linalg import Matrix, Vector


class GaussianMixtureEM:
    def __init__(self, n_components: int = 2, max_iter: int = 100, tol: float = 1e-6) -> None:
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.weights_: Vector = []
        self.means_: Matrix = []
        self.vars_: Matrix = []
        self.log_likelihoods_: list[float] = []

    @staticmethod
    def _log_diag_gaussian(x: Vector, mean: Vector, var: Vector) -> float:
        return -0.5 * sum(
            math.log(2.0 * math.pi * v) + ((xi - m) ** 2) / v for xi, m, v in zip(x, mean, var)
        )

    def fit(self, x: Matrix) -> GaussianMixtureEM:
        n, d = len(x), len(x[0])
        k = self.n_components
        step = max(1, n // k)
        means = [x[min(c * step, n - 1)][:] for c in range(k)]
        variances = [[1.0] * d for _ in range(k)]
        weights = [1.0 / k] * k
        self.log_likelihoods_ = []

        for _ in range(self.max_iter):
            # E-step: compute log-responsibilities stably via log-sum-exp
            resp: Matrix = []
            total_ll = 0.0
            for xi in x:
                log_p = [
                    math.log(max(weights[c], 1e-12)) + self._log_diag_gaussian(xi, means[c], variances[c])
                    for c in range(k)
                ]
                m = max(log_p)
                lse = m + math.log(sum(math.exp(lp - m) for lp in log_p))
                total_ll += lse
                resp.append([math.exp(lp - lse) for lp in log_p])

            self.log_likelihoods_.append(total_ll)
            if len(self.log_likelihoods_) > 1 and abs(total_ll - self.log_likelihoods_[-2]) < self.tol:
                break

            # M-step: update mixing weights, means, and diagonal variances
            for c in range(k):
                nk = sum(resp[i][c] for i in range(n))
                if nk < 1e-9:
                    continue
                weights[c] = nk / n
                means[c] = [sum(resp[i][c] * x[i][j] for i in range(n)) / nk for j in range(d)]
                variances[c] = [
                    sum(resp[i][c] * ((x[i][j] - means[c][j]) ** 2) for i in range(n)) / nk + 1e-4
                    for j in range(d)
                ]

        self.weights_, self.means_, self.vars_ = weights, means, variances
        return self

    def predict(self, x: Matrix) -> list[int]:
        out = []
        for xi in x:
            best = max(
                range(self.n_components),
                key=lambda c: math.log(max(self.weights_[c], 1e-12))
                + self._log_diag_gaussian(xi, self.means_[c], self.vars_[c]),
            )
            out.append(best)
        return out
