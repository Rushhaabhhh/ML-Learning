"""Residual Skip-Connection block & tiny end-to-end synthetic pattern CNN classifier."""

from __future__ import annotations

import math

from ml_masterclass.deep_learning.activations import relu, sigmoid
from ml_masterclass.deep_learning.autograd import Value
from ml_masterclass.deep_learning.cnn import conv2d_forward, global_avg_pool2d
from ml_masterclass.math_core.linalg import Matrix


def residual_block_autograd(x: list[Value], w1: list[list[Value]], w2: list[list[Value]]) -> list[Value]:
    """ResNet identity skip block: y = ReLU(W2 * ReLU(W1 * x) + x)."""
    h = [sum((wij * xj for wij, xj in zip(row, x)), Value(0.0)).relu() for row in w1]
    fx = [sum((wij * hj for wij, hj in zip(row, h)), Value(0.0)) for row in w2]
    return [(fi + xi).relu() for fi, xi in zip(fx, x)]


class TinyPatternCNN:
    """Minimal 2-filter Conv2D -> ReLU -> GlobalAvgPool -> Linear binary classifier
    distinguishing horizontal vs vertical 4x4 bar patterns via direct gradient descent."""

    def __init__(self) -> None:
        # Two interpretable 3x3 edge filters + trainable linear classifier head
        self.filters: list[Matrix] = [
            [[-1.0, -1.0, -1.0], [2.0, 2.0, 2.0], [-1.0, -1.0, -1.0]],  # horizontal
            [[-1.0, 2.0, -1.0], [-1.0, 2.0, -1.0], [-1.0, 2.0, -1.0]],  # vertical
        ]
        self.w = [0.0, 0.0]
        self.b = 0.0

    def extract_features(self, img: Matrix) -> list[float]:
        feats = []
        for k in self.filters:
            fmap = conv2d_forward(img, k, pad=1)
            activated = [[relu(v) for v in row] for row in fmap]
            feats.append(global_avg_pool2d(activated))
        return feats

    def fit(self, images: list[Matrix], labels: list[int], lr: float = 0.2, epochs: int = 120) -> TinyPatternCNN:
        feats = [self.extract_features(img) for img in images]
        n = len(feats)
        for _ in range(epochs):
            gw = [0.0, 0.0]
            gb = 0.0
            for f, y in zip(feats, labels):
                p = sigmoid(self.w[0] * f[0] + self.w[1] * f[1] + self.b)
                err = p - y
                gb += err
                gw[0] += err * f[0]
                gw[1] += err * f[1]
            self.w[0] -= lr * gw[0] / n
            self.w[1] -= lr * gw[1] / n
            self.b -= lr * gb / n
        return self

    def predict(self, images: list[Matrix]) -> list[int]:
        out = []
        for img in images:
            f = self.extract_features(img)
            p = sigmoid(self.w[0] * f[0] + self.w[1] * f[1] + self.b)
            out.append(1 if p >= 0.5 else 0)
        return out
