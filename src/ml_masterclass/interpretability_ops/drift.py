"""Production data drift detectors: Population Stability Index (PSI) & 2-Sample KS Statistic."""

from __future__ import annotations

import math
from typing import Sequence


def population_stability_index(
    expected: Sequence[float], actual: Sequence[float], n_bins: int = 10
) -> float:
    """PSI = sum((p_i - q_i) * ln(p_i / q_i)) over quantile bins of `expected`."""
    sorted_exp = sorted(expected)
    n_e = len(sorted_exp)
    edges = [sorted_exp[min(n_e - 1, int(b * n_e / n_bins))] for b in range(n_bins)] + [float("inf")]
    edges[0] = -float("inf")

    def bin_props(vals: Sequence[float]) -> list[float]:
        counts = [0] * n_bins
        for v in vals:
            for b in range(n_bins):
                if edges[b] <= v < edges[b + 1]:
                    counts[b] += 1
                    break
        total = max(1, len(vals))
        return [max(c / total, 1e-6) for c in counts]

    p = bin_props(expected)
    q = bin_props(actual)
    return sum((pi - qi) * math.log(pi / qi) for pi, qi in zip(p, q))


def ks_two_sample_statistic(sample_a: Sequence[float], sample_b: Sequence[float]) -> float:
    """Exact Kolmogorov-Smirnov 2-sample statistic D = sup_x |F_a(x) - F_b(x)| in [0, 1]."""
    sa = sorted(sample_a)
    sb = sorted(sample_b)
    na, nb = len(sa), len(sb)
    ia = ib = 0
    max_diff = 0.0
    while ia < na and ib < nb:
        val = min(sa[ia], sb[ib])
        while ia < na and sa[ia] <= val:
            ia += 1
        while ib < nb and sb[ib] <= val:
            ib += 1
        max_diff = max(max_diff, abs(ia / na - ib / nb))
    return max_diff
