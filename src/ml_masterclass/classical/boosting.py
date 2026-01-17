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
