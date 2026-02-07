"""t-SNE (van der Maaten & Hinton, 2008): perplexity binary search & Student-t embedding."""

from __future__ import annotations

import math
import random

from ml_masterclass.math_core.linalg import Matrix


def _pairwise_sq_dists(x: Matrix) -> Matrix:
    n = len(x)
    return [[sum((a - b) ** 2 for a, b in zip(x[i], x[j])) for j in range(n)] for i in range(n)]


def compute_p_affinities(x: Matrix, perplexity: float = 5.0) -> Matrix:
    """Compute symmetric high-dimensional Gaussian affinities P_ij matching target perplexity."""
    n = len(x)
    d2 = _pairwise_sq_dists(x)
    target_h = math.log(perplexity)
    p_cond = [[0.0] * n for _ in range(n)]

    for i in range(n):
        lo, hi = 1e-4, 1e4
        beta = 1.0
        for _ in range(40):
            exps = [0.0 if j == i else math.exp(-d2[i][j] * beta) for j in range(n)]
            s = sum(exps) or 1e-12
            probs = [e / s for e in exps]
            h = -sum(p * math.log(p) for p in probs if p > 1e-12)
            if abs(h - target_h) < 1e-4:
                break
            if h > target_h:
                lo = beta
                beta = 0.5 * (lo + hi)
            else:
                hi = beta
                beta = 0.5 * (lo + hi)
        p_cond[i] = probs

    p_sym = [[(p_cond[i][j] + p_cond[j][i]) / (2.0 * n) for j in range(n)] for i in range(n)]
    return [[max(v, 1e-12) if i != j else 0.0 for j, v in enumerate(row)] for i, row in enumerate(p_sym)]


def tsne_embed(
    x: Matrix,
    n_components: int = 2,
    perplexity: float = 4.0,
    lr: float = 20.0,
    n_iter: int = 120,
    seed: int = 42,
) -> Matrix:
    """Embed high-dimensional points into low-dimensional space minimizing KL(P || Q)."""
    rng = random.Random(seed)
    n = len(x)
    p = compute_p_affinities(x, perplexity=min(perplexity, max(1.5, n - 1.0)))
    y = [[rng.gauss(0.0, 1e-2) for _ in range(n_components)] for _ in range(n)]

    for _ in range(n_iter):
        d2 = _pairwise_sq_dists(y)
        num = [[0.0 if i == j else 1.0 / (1.0 + d2[i][j]) for j in range(n)] for i in range(n)]
        sum_num = sum(v for row in num for v in row) or 1e-12
        q = [[max(num[i][j] / sum_num, 1e-12) if i != j else 0.0 for j in range(n)] for i in range(n)]

        for i in range(n):
            grad = [0.0] * n_components
            for j in range(n):
                if i == j:
                    continue
                mult = 4.0 * (p[i][j] - q[i][j]) * num[i][j]
                for dim in range(n_components):
                    grad[dim] += mult * (y[i][dim] - y[j][dim])
            for dim in range(n_components):
                y[i][dim] -= lr * grad[dim]
    return y
