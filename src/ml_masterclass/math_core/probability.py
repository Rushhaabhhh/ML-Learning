"""Probability distributions (Normal, Bernoulli, Binomial, Poisson, Beta) & MLE/MAP estimators."""

from __future__ import annotations

import math
from typing import Sequence


def normal_pdf(x: float, mean: float = 0.0, std: float = 1.0) -> float:
    if std <= 0:
        raise ValueError("std must be positive")
    z = (x - mean) / std
    return math.exp(-0.5 * z * z) / (std * math.sqrt(2.0 * math.pi))


def normal_cdf(x: float, mean: float = 0.0, std: float = 1.0) -> float:
    if std <= 0:
        raise ValueError("std must be positive")
    return 0.5 * (1.0 + math.erf((x - mean) / (std * math.sqrt(2.0))))


def bernoulli_pmf(k: int, p: float) -> float:
    if k not in (0, 1) or not (0.0 <= p <= 1.0):
        raise ValueError("k must be 0 or 1 and p in [0, 1]")
    return p if k == 1 else (1.0 - p)


def binomial_pmf(k: int, n: int, p: float) -> float:
    if not (0 <= k <= n) or not (0.0 <= p <= 1.0):
        raise ValueError("invalid binomial parameters")
    return math.comb(n, k) * (p**k) * ((1.0 - p) ** (n - k))


def poisson_pmf(k: int, lam: float) -> float:
    if k < 0 or lam <= 0.0:
        raise ValueError("k >= 0 and lam > 0 required")
    return (lam**k) * math.exp(-lam) / math.factorial(k)


def bayes_posterior(prior: float, likelihood: float, marginal: float) -> float:
    if marginal <= 0.0:
        raise ValueError("marginal evidence must be positive")
    return (likelihood * prior) / marginal


def gaussian_mle(samples: Sequence[float]) -> tuple[float, float]:
    """Return (mean_mle, variance_mle) for Gaussian samples."""
    if not samples:
        raise ValueError("samples cannot be empty")
    n = len(samples)
    mu = sum(samples) / n
    var = sum((x - mu) ** 2 for x in samples) / n
    return mu, var


def beta_bernoulli_map(heads: int, tails: int, alpha: float = 2.0, beta: float = 2.0) -> float:
    """MAP estimate for coin bias p under Beta(alpha, beta) conjugate prior (alpha, beta > 1)."""
    if alpha <= 1.0 or beta <= 1.0:
        raise ValueError("MAP mode for Beta requires alpha > 1 and beta > 1")
    return (heads + alpha - 1.0) / (heads + tails + alpha + beta - 2.0)
