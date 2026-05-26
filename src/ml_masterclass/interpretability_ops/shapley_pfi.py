"""Permutation Feature Importance (PFI) & Exact Game-Theoretic Shapley Values (SHAP)."""

from __future__ import annotations

import itertools
import math
import random
from typing import Callable, Sequence

from ml_masterclass.math_core.linalg import Matrix, Vector


def permutation_feature_importance(
    predict_fn: Callable[[Matrix], Sequence[float]],
    score_fn: Callable[[Sequence[float], Sequence[float]], float],
    x: Matrix,
    y: Sequence[float],
    n_repeats: int = 10,
    seed: int = 42,
) -> list[float]:
    """Model-agnostic PFI: mean score drop when column j is randomly permuted."""
    rng = random.Random(seed)
    baseline = score_fn(y, predict_fn(x))
    d = len(x[0])
    importances: list[float] = []

    for j in range(d):
        drops = []
        for _ in range(n_repeats):
            col = [row[j] for row in x]
            rng.shuffle(col)
            x_perm = [[col[i] if c == j else x[i][c] for c in range(d)] for i in range(len(x))]
            drops.append(baseline - score_fn(y, predict_fn(x_perm)))
        importances.append(sum(drops) / len(drops))
    return importances


def exact_shapley_values(
    predict_one: Callable[[Vector], float],
    x_explain: Vector,
    background: Matrix,
) -> tuple[float, list[float]]:
    """Exact marginal Shapley attributions over all 2^d feature coalitions.

    Returns `(base_value, shapley_values)` satisfying Efficiency:
    `base_value + sum(shapley_values) == predict_one(x_explain)`.
    """
    d = len(x_explain)
    fact_d = math.factorial(d)

    def coalition_value(subset: frozenset[int]) -> float:
        total = 0.0
        for bg in background:
            hybrid = [x_explain[j] if j in subset else bg[j] for j in range(d)]
            total += predict_one(hybrid)
        return total / len(background)

    cache: dict[frozenset[int], float] = {}
    for size in range(d + 1):
        for comb in itertools.combinations(range(d), size):
            fs = frozenset(comb)
            cache[fs] = coalition_value(fs)

    base_value = cache[frozenset()]
    phi = [0.0] * d
    for i in range(d):
        others = [j for j in range(d) if j != i]
        for size in range(d):
            weight = (math.factorial(size) * math.factorial(d - size - 1)) / fact_d
            for comb in itertools.combinations(others, size):
                s = frozenset(comb)
                phi[i] += weight * (cache[s | {i}] - cache[s])
    return base_value, phi
