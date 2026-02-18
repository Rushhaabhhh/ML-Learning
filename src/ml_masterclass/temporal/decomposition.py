"""Time-series moving averages, additive seasonal decomposition, ACF, and PACF."""

from __future__ import annotations

from typing import Sequence

from ml_masterclass.math_core.decompositions import solve_linear


def moving_average(series: Sequence[float], window: int) -> list[float]:
    if window < 1 or window > len(series):
        raise ValueError("invalid moving average window")
    return [sum(series[i : i + window]) / window for i in range(len(series) - window + 1)]


def seasonal_decompose_additive(
    series: Sequence[float], period: int
) -> tuple[list[float], list[float], list[float]]:
    """Additive decomposition y_t = trend_t + seasonal_t + residual_t."""
    n = len(series)
    half = period // 2
    trend = [0.0] * n
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        trend[i] = sum(series[lo:hi]) / (hi - lo)

    detrended = [series[i] - trend[i] for i in range(n)]
    season_avg = [
        sum(detrended[i] for i in range(p, n, period)) / len(range(p, n, period))
        for p in range(period)
    ]
    season_mean = sum(season_avg) / period
    season_avg = [s - season_mean for s in season_avg]
    seasonal = [season_avg[i % period] for i in range(n)]
    residual = [series[i] - trend[i] - seasonal[i] for i in range(n)]
    return trend, seasonal, residual


def autocorrelation(series: Sequence[float], max_lag: int) -> list[float]:
    """Sample Autocorrelation Function (ACF) for lags 0..max_lag."""
    n = len(series)
    mu = sum(series) / n
    denom = sum((x - mu) ** 2 for x in series) or 1e-12
    return [
        sum((series[t] - mu) * (series[t - lag] - mu) for t in range(lag, n)) / denom
        for lag in range(max_lag + 1)
    ]


def partial_autocorrelation(series: Sequence[float], max_lag: int) -> list[float]:
    """Sample Partial Autocorrelation Function (PACF) via Yule-Walker equations."""
    acf = autocorrelation(series, max_lag)
    pacf = [1.0]
    for k in range(1, max_lag + 1):
        toeplitz = [[acf[abs(i - j)] for j in range(k)] for i in range(k)]
        rhs = [acf[i] for i in range(1, k + 1)]
        phi = solve_linear(toeplitz, rhs)
        pacf.append(phi[-1])
    return pacf
