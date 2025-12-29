"""Gaussian, Multinomial (Laplace-smoothed), and Bernoulli Naive Bayes classifiers."""

from __future__ import annotations

import math
from collections import defaultdict

from ml_masterclass.math_core.linalg import Matrix


class GaussianNB:
    def __init__(self, var_smoothing: float = 1e-6) -> None:
        self.var_smoothing = var_smoothing
        self.classes_: list[int] = []
        self.log_priors_: dict[int, float] = {}
        self.means_: dict[int, list[float]] = {}
        self.vars_: dict[int, list[float]] = {}

    def fit(self, x: Matrix, y: list[int]) -> GaussianNB:
        n, d = len(x), len(x[0])
        grouped: dict[int, Matrix] = defaultdict(list)
        for xi, yi in zip(x, y):
            grouped[yi].append(xi)
        self.classes_ = sorted(grouped.keys())
        for c, rows in grouped.items():
            nc = len(rows)
            self.log_priors_[c] = math.log(nc / n)
            means = [sum(r[j] for r in rows) / nc for j in range(d)]
            variances = [
                sum((r[j] - means[j]) ** 2 for r in rows) / nc + self.var_smoothing
                for j in range(d)
            ]
            self.means_[c] = means
            self.vars_[c] = variances
        return self

    def predict(self, x: Matrix) -> list[int]:
        preds = []
        for row in x:
            best_c = self.classes_[0]
            best_score = -float("inf")
            for c in self.classes_:
                score = self.log_priors_[c]
                for xj, mu, var in zip(row, self.means_[c], self.vars_[c]):
                    score -= 0.5 * (math.log(2.0 * math.pi * var) + ((xj - mu) ** 2) / var)
                if score > best_score:
                    best_score = score
                    best_c = c
            preds.append(best_c)
        return preds


class MultinomialNB:
    """Discrete count Naive Bayes with Laplace/Lidstone smoothing `alpha` (classic text model)."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.classes_: list[int] = []
        self.log_priors_: dict[int, float] = {}
        self.log_feature_probs_: dict[int, list[float]] = {}

    def fit(self, x: Matrix, y: list[int]) -> MultinomialNB:
        n, d = len(x), len(x[0])
        grouped: dict[int, Matrix] = defaultdict(list)
        for xi, yi in zip(x, y):
            grouped[yi].append(xi)
        self.classes_ = sorted(grouped.keys())
        for c, rows in grouped.items():
            self.log_priors_[c] = math.log(len(rows) / n)
            col_sums = [sum(r[j] for r in rows) for j in range(d)]
            total = sum(col_sums) + self.alpha * d
            self.log_feature_probs_[c] = [math.log((s + self.alpha) / total) for s in col_sums]
        return self

    def predict(self, x: Matrix) -> list[int]:
        preds = []
        for row in x:
            best_c = max(
                self.classes_,
                key=lambda c: self.log_priors_[c]
                + sum(cnt * lp for cnt, lp in zip(row, self.log_feature_probs_[c])),
            )
            preds.append(best_c)
        return preds


class BernoulliNB:
    """Binary feature-presence Naive Bayes with Laplace smoothing."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.classes_: list[int] = []
        self.log_priors_: dict[int, float] = {}
        self.probs_: dict[int, list[float]] = {}

    def fit(self, x: Matrix, y: list[int]) -> BernoulliNB:
        n, d = len(x), len(x[0])
        grouped: dict[int, Matrix] = defaultdict(list)
        for xi, yi in zip(x, y):
            grouped[yi].append([1.0 if v > 0 else 0.0 for v in xi])
        self.classes_ = sorted(grouped.keys())
        for c, rows in grouped.items():
            nc = len(rows)
            self.log_priors_[c] = math.log(nc / n)
            self.probs_[c] = [
                (sum(r[j] for r in rows) + self.alpha) / (nc + 2.0 * self.alpha) for j in range(d)
            ]
        return self

    def predict(self, x: Matrix) -> list[int]:
        preds = []
        for row in x:
            bin_row = [1.0 if v > 0 else 0.0 for v in row]
            best_c = max(
                self.classes_,
                key=lambda c: self.log_priors_[c]
                + sum(
                    math.log(p) if b > 0 else math.log(1.0 - p)
                    for b, p in zip(bin_row, self.probs_[c])
                ),
            )
            preds.append(best_c)
        return preds
