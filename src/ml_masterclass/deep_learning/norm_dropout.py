"""Inverted Dropout, BatchNorm1D (with train/eval running stats), and LayerNorm."""

from __future__ import annotations

import math
import random

from ml_masterclass.math_core.linalg import Matrix, Vector


class InvertedDropout:
    """Scales surviving activations by 1/(1-p) at train time so eval is a pure identity pass."""

    def __init__(self, p: float = 0.2, seed: int = 42) -> None:
        if not (0.0 <= p < 1.0):
            raise ValueError("dropout p must be in [0, 1)")
        self.p = p
        self._rng = random.Random(seed)

    def forward(self, x: Vector, training: bool = True) -> Vector:
        if not training or self.p == 0.0:
            return list(x)
        scale = 1.0 / (1.0 - self.p)
        return [0.0 if self._rng.random() < self.p else v * scale for v in x]


class BatchNorm1D:
    """Ioffe & Szegedy (2015): normalizes across batch dim N, tracks exponential running stats."""

    def __init__(self, num_features: int, momentum: float = 0.1, eps: float = 1e-5) -> None:
        self.num_features = num_features
        self.momentum = momentum
        self.eps = eps
        self.gamma = [1.0] * num_features
        self.beta = [0.0] * num_features
        self.running_mean = [0.0] * num_features
        self.running_var = [1.0] * num_features

    def forward(self, batch: Matrix, training: bool = True) -> Matrix:
        n = len(batch)
        d = self.num_features
        if training:
            means = [sum(row[j] for row in batch) / n for j in range(d)]
            vars_ = [sum((row[j] - means[j]) ** 2 for row in batch) / n for j in range(d)]
            for j in range(d):
                self.running_mean[j] = (1.0 - self.momentum) * self.running_mean[j] + self.momentum * means[j]
                self.running_var[j] = (1.0 - self.momentum) * self.running_var[j] + self.momentum * vars_[j]
        else:
            means, vars_ = self.running_mean, self.running_var

        return [
            [
                self.gamma[j] * ((row[j] - means[j]) / math.sqrt(vars_[j] + self.eps)) + self.beta[j]
                for j in range(d)
            ]
            for row in batch
        ]


class LayerNorm:
    """Ba et al. (2016): normalizes across feature dim D independently per sample."""

    def __init__(self, num_features: int, eps: float = 1e-5) -> None:
        self.num_features = num_features
        self.eps = eps
        self.gamma = [1.0] * num_features
        self.beta = [0.0] * num_features

    def forward_vec(self, x: Vector) -> Vector:
        d = len(x)
        mu = sum(x) / d
        var = sum((v - mu) ** 2 for v in x) / d
        inv_std = 1.0 / math.sqrt(var + self.eps)
        return [self.gamma[j] * (x[j] - mu) * inv_std + self.beta[j] for j in range(d)]

    def forward(self, batch: Matrix) -> Matrix:
        return [self.forward_vec(row) for row in batch]
