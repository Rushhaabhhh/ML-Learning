"""Hypothesis testing (two-sample z/t-test), confidence intervals, and bootstrap resampling."""

from __future__ import annotations

import math
import random
from typing import Callable, Sequence

from ml_masterclass.math_core.probability import normal_cdf


def sample_mean_std(data: Sequence[float]) -> tuple[float, float]:
    n = len(data)
    if n < 2:
        raise ValueError("need at least 2 samples for unbiased std")
    mean = sum(data) / n
    var = sum((x - mean) ** 2 for x in data) / (n - 1)
    return mean, math.sqrt(var)


def two_sample_z_test(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    """Large-sample two-sided Welch z-statistic and normal-approximation p-value."""
    ma, sa = sample_mean_std(a)
    mb, sb = sample_mean_std(b)
    se = math.sqrt((sa * sa) / len(a) + (sb * sb) / len(b))
    if se == 0.0:
        return 0.0, 1.0
    z = (ma - mb) / se
    p_value = 2.0 * (1.0 - normal_cdf(abs(z)))
    return z, p_value


def bootstrap_ci(
    data: Sequence[float],
    stat_fn: Callable[[Sequence[float]], float],
    n_resamples: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Non-parametric percentile bootstrap confidence interval."""
    rng = random.Random(seed)
    n = len(data)
    stats = sorted(stat_fn([data[rng.randrange(n)] for _ in range(n)]) for _ in range(n_resamples))
    lo = int((alpha / 2.0) * n_resamples)
    hi = min(n_resamples - 1, int((1.0 - alpha / 2.0) * n_resamples))
    return stats[lo], stats[hi]
