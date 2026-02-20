"""Differencing and Autoregressive Integrated (ARI / AR(p)) time-series forecaster."""

from __future__ import annotations

from typing import Sequence

from ml_masterclass.classical.linear import RidgeRegression


def difference(series: Sequence[float], order: int = 1) -> list[float]:
    curr = list(series)
    for _ in range(order):
        curr = [curr[i] - curr[i - 1] for i in range(1, len(curr))]
    return curr


class ARIMAForecaster:
    """Autoregressive Integrated ARIMA(p, d, 0) forecaster via lag-matrix OLS."""

    def __init__(self, p: int = 2, d: int = 1, q: int = 0) -> None:
        if p < 0 or d not in (0, 1, 2) or q < 0:
            raise ValueError("invalid ARIMA orders")
        self.p = p
        self.d = d
        self.q = q
        self._model = RidgeRegression(alpha=1e-4)
        self._history: list[float] = []
        self._diff_tail: list[float] = []

    def fit(self, series: Sequence[float]) -> ARIMAForecaster:
        self._history = list(series)
        diffed = difference(series, order=self.d)
        if self.q or self.p == 0:
            self._arma = ARMAForecaster(self.p, self.q).fit(diffed)
            return self
        x = [diffed[i - self.p : i][::-1] for i in range(self.p, len(diffed))]
        y = diffed[self.p :]
        self._model.fit(x, y)
        self._diff_tail = diffed[-self.p :]
        return self

    def forecast(self, steps: int = 3) -> list[float]:
        buf = list(self._diff_tail)
        diff_preds: list[float] = []
        for _ in range(0 if self.q or self.p == 0 else steps):
            lags = buf[-self.p :][::-1]
            pred = self._model.predict([lags])[0]
            diff_preds.append(pred)
            buf.append(pred)

        if self.q or self.p == 0:
            diff_preds = self._arma.forecast(steps)

        if self.d == 0:
            return diff_preds

        # Invert first-order differencing (and second-order if d == 2)
        if self.d == 1:
            last = self._history[-1]
            out = []
            for dp in diff_preds:
                last += dp
                out.append(last)
            return out

        d1_last = self._history[-1] - self._history[-2]
        val_last = self._history[-1]
        out = []
        for dp in diff_preds:
            d1_last += dp
            val_last += d1_last
            out.append(val_last)
        return out


class ARMAForecaster:
    """Conditional least-squares ARMA with iteratively estimated innovations."""

    def __init__(self, p=1, q=1, iterations=15):
        if p < 0 or q < 0 or iterations < 1:
            raise ValueError("orders must be nonnegative and iterations positive")
        self.p, self.q, self.iterations = p, q, iterations

    def fit(self, series):
        values = list(series)
        first = max(self.p,self.q)
        if len(values) <= first:
            raise ValueError("too few observations for the selected ARMA orders")
        residuals = [0.0]*len(values)
        for _ in range(self.iterations):
            rows = [self._lags(values,residuals,i) for i in range(first,len(values))]
            if rows[0]:
                model = RidgeRegression(alpha=1e-4).fit(rows,values[first:])
                self.bias_, self.weights_ = model.bias_, model.weights_
            else:
                self.bias_, self.weights_ = sum(values)/len(values), []
            next_residuals = [0.0]*first
            for i in range(first,len(values)):
                next_residuals.append(values[i]-self._predict(self._lags(values,next_residuals,i)))
            if max(abs(a-b) for a,b in zip(next_residuals,residuals)) < 1e-8:
                residuals = next_residuals
                break
            residuals = next_residuals
        self.history_, self.residuals_ = values,residuals
        return self

    def _lags(self, values, residuals, index):
        return [values[index-i] for i in range(1,self.p+1)] + [
            residuals[index-i] for i in range(1,self.q+1)
        ]

    def _predict(self,lags):
        return self.bias_ + sum(w*v for w,v in zip(self.weights_,lags))

    def forecast(self,steps=3):
        values, residuals = self.history_[:], self.residuals_[:]
        predictions = []
        for _ in range(steps):
            estimate = self._predict(self._lags(values,residuals,len(values)))
            predictions.append(estimate)
            values.append(estimate)
            residuals.append(0.0)
        return predictions
