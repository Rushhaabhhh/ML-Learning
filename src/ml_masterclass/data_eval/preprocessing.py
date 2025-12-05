"""Feature scalers, imputers, one-hot encoding, and polynomial feature expansion."""

from __future__ import annotations

import math

from typing import Any

from ml_masterclass.math_core.linalg import Matrix

class StandardScaler:
    def __init__(self) -> None:
        self.means_: list[float] = []
        self.stds_: list[float] = []

    def fit(self, x: Matrix, _y: Any = None) -> StandardScaler:
        n, d = len(x), len(x[0])
        self.means_ = [sum(row[j] for row in x) / n for j in range(d)]
        self.stds_ = [
            math.sqrt(sum((row[j] - self.means_[j]) ** 2 for row in x) / n) or 1.0
            for j in range(d)
        ]
        return self

    def transform(self, x: Matrix) -> Matrix:
        return [[(row[j] - self.means_[j]) / self.stds_[j] for j in range(len(row))] for row in x]

    def fit_transform(self, x: Matrix, y: Any = None) -> Matrix:
        return self.fit(x, y).transform(x)

class MinMaxScaler:
    def __init__(self) -> None:
        self.mins_: list[float] = []
        self.ranges_: list[float] = []

    def fit(self, x: Matrix, _y: Any = None) -> MinMaxScaler:
        d = len(x[0])
        self.mins_ = [min(row[j] for row in x) for j in range(d)]
        self.ranges_ = [(max(row[j] for row in x) - self.mins_[j]) or 1.0 for j in range(d)]
        return self

    def transform(self, x: Matrix) -> Matrix:
        return [[(row[j] - self.mins_[j]) / self.ranges_[j] for j in range(len(row))] for row in x]

    def fit_transform(self, x: Matrix, y: Any = None) -> Matrix:
        return self.fit(x, y).transform(x)

class RobustScaler:
    """Scales using median and IQR (Q3 - Q1), resilient to extreme outliers."""

    def __init__(self) -> None:
        self.medians_: list[float] = []
        self.iqrs_: list[float] = []

    @staticmethod
    def _percentile(sorted_vals: list[float], p: float) -> float:
        idx = p * (len(sorted_vals) - 1)
        lo, hi = int(math.floor(idx)), int(math.ceil(idx))
        return sorted_vals[lo] + (idx - lo) * (sorted_vals[hi] - sorted_vals[lo])

    def fit(self, x: Matrix, _y: Any = None) -> RobustScaler:
        d = len(x[0])
        self.medians_, self.iqrs_ = [], []
        for j in range(d):
            col = sorted(row[j] for row in x)
            med = self._percentile(col, 0.5)
            iqr = (self._percentile(col, 0.75) - self._percentile(col, 0.25)) or 1.0
            self.medians_.append(med)
            self.iqrs_.append(iqr)
        return self

    def transform(self, x: Matrix) -> Matrix:
        return [[(row[j] - self.medians_[j]) / self.iqrs_[j] for j in range(len(row))] for row in x]

class OneHotEncoder:
    def __init__(self) -> None:
        self.categories_: list[Any] = []

    def fit(self, values: list[Any]) -> OneHotEncoder:
        self.categories_ = sorted(set(values))
        return self

    def transform(self, values: list[Any]) -> Matrix:
        idx_map = {cat: i for i, cat in enumerate(self.categories_)}
        out = []
        for v in values:
            row = [0.0] * len(self.categories_)
            if v in idx_map:
                row[idx_map[v]] = 1.0
            out.append(row)
        return out
