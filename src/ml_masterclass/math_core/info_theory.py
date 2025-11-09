"""Information theory: Shannon entropy, cross-entropy, KL & JS divergence, mutual information."""

from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

EPS = 1e-12


def entropy(probs: Sequence[float], base: float = 2.0) -> float:
    return -sum(p * math.log(p, base) for p in probs if p > 0.0)


def cross_entropy(p: Sequence[float], q: Sequence[float], base: float = 2.0) -> float:
    return -sum(pi * math.log(max(qi, EPS), base) for pi, qi in zip(p, q) if pi > 0.0)


def kl_divergence(p: Sequence[float], q: Sequence[float], base: float = 2.0) -> float:
    return sum(pi * math.log(pi / max(qi, EPS), base) for pi, qi in zip(p, q) if pi > 0.0)


def js_divergence(p: Sequence[float], q: Sequence[float], base: float = 2.0) -> float:
    m = [0.5 * (pi + qi) for pi, qi in zip(p, q)]
    return 0.5 * kl_divergence(p, m, base=base) + 0.5 * kl_divergence(q, m, base=base)


def mutual_information(xs: Sequence[int], ys: Sequence[int], base: float = 2.0) -> float:
    """Empirical Mutual Information I(X; Y) = sum p(x,y) log(p(x,y) / (p(x)p(y)))."""
    n = len(xs)
    if n == 0 or n != len(ys):
        raise ValueError("xs and ys must have equal non-zero length")
    cx = Counter(xs)
    cy = Counter(ys)
    cxy = Counter(zip(xs, ys))
    mi = 0.0
    for (x, y), cnt in cxy.items():
        pxy = cnt / n
        px = cx[x] / n
        py = cy[y] / n
        mi += pxy * math.log(pxy / (px * py), base)
    return max(0.0, mi)
