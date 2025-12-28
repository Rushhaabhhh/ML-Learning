"""Binary Logistic Regression and Multiclass Softmax Regression trained via L2 gradient descent."""

from __future__ import annotations

import math

from ml_masterclass.math_core.linalg import Matrix, Vector, dot


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(z - m) for z in logits]
    s = sum(exps)
    return [e / s for e in exps]


class LogisticRegression:
    def __init__(self, lr: float = 0.1, l2: float = 0.01, epochs: int = 400) -> None:
        self.lr = lr
        self.l2 = l2
        self.epochs = epochs
        self.weights_: Vector = []
        self.bias_: float = 0.0

    def fit(self, x: Matrix, y: list[int]) -> LogisticRegression:
        n, d = len(x), len(x[0])
        w = [0.0] * d
        b = 0.0
        for _ in range(self.epochs):
            gw = [0.0] * d
            gb = 0.0
            for xi, yi in zip(x, y):
                err = _sigmoid(dot(xi, w) + b) - yi
                gb += err
                for j in range(d):
                    gw[j] += err * xi[j]
            b -= self.lr * (gb / n)
            for j in range(d):
                w[j] -= self.lr * (gw[j] / n + self.l2 * w[j])
        self.weights_, self.bias_ = w, b
        return self

    def predict_proba(self, x: Matrix) -> Vector:
        return [_sigmoid(dot(row, self.weights_) + self.bias_) for row in x]

    def predict(self, x: Matrix, threshold: float = 0.5) -> list[int]:
        return [1 if p >= threshold else 0 for p in self.predict_proba(x)]


class SoftmaxRegression:
    """Multiclass Multinomial Logistic Regression."""

    def __init__(self, lr: float = 0.1, l2: float = 0.01, epochs: int = 400) -> None:
        self.lr = lr
        self.l2 = l2
        self.epochs = epochs
        self.classes_: list[int] = []
        self.weights_: Matrix = []
        self.biases_: Vector = []

    def fit(self, x: Matrix, y: list[int]) -> SoftmaxRegression:
        self.classes_ = sorted(set(y))
        c_map = {c: idx for idx, c in enumerate(self.classes_)}
        k = len(self.classes_)
        n, d = len(x), len(x[0])
        w = [[0.0] * d for _ in range(k)]
        b = [0.0] * k

        for _ in range(self.epochs):
            gw = [[0.0] * d for _ in range(k)]
            gb = [0.0] * k
            for xi, yi in zip(x, y):
                probs = _softmax([dot(w[c], xi) + b[c] for c in range(k)])
                target = c_map[yi]
                for c in range(k):
                    err = probs[c] - (1.0 if c == target else 0.0)
                    gb[c] += err
                    for j in range(d):
                        gw[c][j] += err * xi[j]
            for c in range(k):
                b[c] -= self.lr * (gb[c] / n)
                for j in range(d):
                    w[c][j] -= self.lr * (gw[c][j] / n + self.l2 * w[c][j])

        self.weights_, self.biases_ = w, b
        return self

    def predict_proba(self, x: Matrix) -> Matrix:
        k = len(self.classes_)
        return [_softmax([dot(self.weights_[c], row) + self.biases_[c] for c in range(k)]) for row in x]

    def predict(self, x: Matrix) -> list[int]:
        return [self.classes_[max(range(len(p)), key=lambda c: p[c])] for p in self.predict_proba(x)]
