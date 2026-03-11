"""Neural network activation functions (ReLU, LeakyReLU, GELU, Swish/SiLU, Sigmoid, Tanh, Softmax)."""

from __future__ import annotations

import math
from typing import Sequence


def relu(x: float) -> float:
    return x if x > 0.0 else 0.0


def leaky_relu(x: float, alpha: float = 0.01) -> float:
    return x if x > 0.0 else alpha * x


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


def tanh(x: float) -> float:
    return math.tanh(x)


def swish(x: float) -> float:
    """SiLU / Swish: x * sigmoid(x)."""
    return x * sigmoid(x)


def gelu(x: float) -> float:
    """Exact Gaussian Error Linear Unit: 0.5 * x * (1 + erf(x / sqrt(2)))."""
    return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))


def softmax(logits: Sequence[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(z - m) for z in logits]
    s = sum(exps)
    return [e / s for e in exps]
