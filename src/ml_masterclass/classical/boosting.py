"""Gradient Boosted Decision Trees (Regression & Binary Classification) + XGBoost 2nd-Order Gain."""

from __future__ import annotations

import math

from ml_masterclass.classical.trees import DecisionTreeRegressor

from ml_masterclass.math_core.linalg import Matrix, Vector

def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, z))))

class GradientBoostingRegressor:
    """Friedman (2001): stage-wise additive tree boosting on squared-error residuals."""

    def __init__(self, n_estimators: int = 30, learning_rate: float = 0.1, max_depth: int = 3) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.init_pred_: float = 0.0
        self.trees_: list[DecisionTreeRegressor] = []

    def fit(self, x: Matrix, y: Vector) -> GradientBoostingRegressor:
        self.init_pred_ = sum(y) / len(y)
        preds = [self.init_pred_] * len(y)
        self.trees_ = []

        for _ in range(self.n_estimators):
            residuals = [yi - pi for yi, pi in zip(y, preds)]
            tree = DecisionTreeRegressor(max_depth=self.max_depth)
            tree.fit(x, residuals)
            step = tree.predict(x)
            preds = [pi + self.learning_rate * si for pi, si in zip(preds, step)]
            self.trees_.append(tree)
        return self

    def predict(self, x: Matrix) -> Vector:
        preds = [self.init_pred_] * len(x)
        for tree in self.trees_:
            step = tree.predict(x)
            preds = [pi + self.learning_rate * si for pi, si in zip(preds, step)]
        return preds

class GradientBoostingClassifier:
    """Binary Gradient Boosting optimizing log-loss via pseudo-residuals r_i = y_i - p_i."""

    def __init__(self, n_estimators: int = 30, learning_rate: float = 0.1, max_depth: int = 2) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.init_logit_: float = 0.0
        self.trees_: list[DecisionTreeRegressor] = []

    def fit(self, x: Matrix, y: list[int]) -> GradientBoostingClassifier:
        p_pos = min(1.0 - 1e-6, max(1e-6, sum(y) / len(y)))
        self.init_logit_ = math.log(p_pos / (1.0 - p_pos))
        logits = [self.init_logit_] * len(y)
        self.trees_ = []

        for _ in range(self.n_estimators):
            residuals = [yi - _sigmoid(f) for yi, f in zip(y, logits)]
            tree = DecisionTreeRegressor(max_depth=self.max_depth)
            tree.fit(x, residuals)
            step = tree.predict(x)
            logits = [f + self.learning_rate * s for f, s in zip(logits, step)]
            self.trees_.append(tree)
        return self

    def predict_proba(self, x: Matrix) -> Vector:
        logits = [self.init_logit_] * len(x)
        for tree in self.trees_:
            step = tree.predict(x)
            logits = [f + self.learning_rate * s for f, s in zip(logits, step)]
        return [_sigmoid(f) for f in logits]

    def predict(self, x: Matrix) -> list[int]:
        return [1 if p >= 0.5 else 0 for p in self.predict_proba(x)]


def xgboost_split_gain(
    grad_left: float,
    hess_left: float,
    grad_right: float,
    hess_right: float,
    reg_lambda: float = 1.0,
    gamma: float = 0.0,
) -> float:
    """Exact XGBoost (Chen & Guestrin, 2016) 2nd-order Taylor split gain formula."""
    score_l = (grad_left**2) / (hess_left + reg_lambda)
    score_r = (grad_right**2) / (hess_right + reg_lambda)
    score_p = ((grad_left + grad_right) ** 2) / (hess_left + hess_right + reg_lambda)
    return 0.5 * (score_l + score_r - score_p) - gamma

def xgboost_leaf_weight(sum_grad: float, sum_hess: float, reg_lambda: float = 1.0) -> float:
    """Optimal regularized leaf weight w* = -G / (H + lambda)."""
    return -sum_grad / (sum_hess + reg_lambda)


def histogram_split_gain(gradients, hessians, bins, n_bins, reg_lambda=1.0, gamma=0.0):
    """Return the best occupied bin boundary and its positive second-order gain."""
    if not gradients or len(gradients) != len(hessians) or len(bins) != len(gradients):
        raise ValueError("provide aligned nonempty histograms")
    if n_bins < 2 or reg_lambda <= 0 or any(h < 0 for h in hessians):
        raise ValueError("need at least two bins, positive regularization and nonnegative Hessians")
    counts, g, h = [0]*n_bins, [0.]*n_bins, [0.]*n_bins
    for grad,hess,index in zip(gradients,hessians,bins):
        if not 0 <= index < n_bins:
            raise ValueError("bin index out of range")
        counts[index] += 1
        g[index] += grad
        h[index] += hess
    total_g, total_h = sum(g), sum(h)
    left_n, left_g, left_h = 0, 0., 0.
    best_bin, best_gain = None, 0.
    for index in range(n_bins-1):
        left_n += counts[index]
        left_g += g[index]
        left_h += h[index]
        if not 0 < left_n < len(bins):
            continue
        gain = xgboost_split_gain(left_g,left_h,total_g-left_g,total_h-left_h,reg_lambda,gamma)
        if gain > best_gain:
            best_bin, best_gain = index, gain
    return best_bin,best_gain
