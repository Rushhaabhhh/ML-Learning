"""Simple, Holt Linear Trend, and Holt-Winters Additive Exponential Smoothing."""

from __future__ import annotations

from typing import Sequence


def simple_exponential_smoothing(series: Sequence[float], alpha: float = 0.3) -> list[float]:
    level = series[0]
    fitted = [level]
    for y in series[1:]:
        level = alpha * y + (1.0 - alpha) * level
        fitted.append(level)
    return fitted


def holt_linear_forecast(
    series: Sequence[float], alpha: float = 0.4, beta: float = 0.2, horizon: int = 3
) -> list[float]:
    level = series[0]
    trend = series[1] - series[0]
    for y in series[1:]:
        prev_level = level
        level = alpha * y + (1.0 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1.0 - beta) * trend
    return [level + h * trend for h in range(1, horizon + 1)]


def holt_winters_additive_forecast(
    series: Sequence[float],
    period: int,
    alpha: float = 0.3,
    beta: float = 0.1,
    gamma: float = 0.2,
    horizon: int = 4,
) -> list[float]:
    level = sum(series[:period]) / period
    trend = sum((series[i + period] - series[i]) / period for i in range(period)) / period
    seasonals = [series[i] - level for i in range(period)]

    for t in range(period, len(series)):
        y = series[t]
        s_idx = t % period
        prev_level = level
        level = alpha * (y - seasonals[s_idx]) + (1.0 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1.0 - beta) * trend
        seasonals[s_idx] = gamma * (y - level) + (1.0 - gamma) * seasonals[s_idx]

    n = len(series)
    return [level + h * trend + seasonals[(n + h - 1) % period] for h in range(1, horizon + 1)]
