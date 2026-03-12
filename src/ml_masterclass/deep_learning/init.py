"""Variance-preserving weight initializers: Xavier/Glorot (2010) & Kaiming/He (2015)."""

from __future__ import annotations

import math
import random

from ml_masterclass.math_core.linalg import Matrix


def xavier_uniform(fan_in: int, fan_out: int, seed: int = 42) -> Matrix:
    rng = random.Random(seed)
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    return [[rng.uniform(-limit, limit) for _ in range(fan_in)] for _ in range(fan_out)]


def xavier_normal(fan_in: int, fan_out: int, seed: int = 42) -> Matrix:
    rng = random.Random(seed)
    std = math.sqrt(2.0 / (fan_in + fan_out))
    return [[rng.gauss(0.0, std) for _ in range(fan_in)] for _ in range(fan_out)]


def kaiming_normal(fan_in: int, fan_out: int, seed: int = 42) -> Matrix:
    """He initialization for ReLU layers: std = sqrt(2 / fan_in)."""
    rng = random.Random(seed)
    std = math.sqrt(2.0 / fan_in)
    return [[rng.gauss(0.0, std) for _ in range(fan_in)] for _ in range(fan_out)]
