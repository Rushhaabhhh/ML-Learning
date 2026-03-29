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
