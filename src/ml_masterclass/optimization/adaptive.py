"""Adaptive first-order optimizers: AdaGrad, RMSProp, Adam, and AdamW (decoupled weight decay)."""

from __future__ import annotations

import math

from ml_masterclass.math_core.linalg import Vector


class AdaGrad:
    def __init__(self, lr: float = 0.1, eps: float = 1e-8) -> None:
        self.lr = lr
        self.eps = eps
        self._accum: Vector | None = None

    def step(self, params: Vector, grad: Vector) -> Vector:
        if self._accum is None:
            self._accum = [0.0] * len(params)
        out = list(params)
        for i, g in enumerate(grad):
            self._accum[i] += g * g
            out[i] -= self.lr * g / (math.sqrt(self._accum[i]) + self.eps)
        return out


class RMSProp:
    def __init__(self, lr: float = 0.01, alpha: float = 0.99, eps: float = 1e-8) -> None:
        self.lr = lr
        self.alpha = alpha
        self.eps = eps
        self._sq: Vector | None = None

    def step(self, params: Vector, grad: Vector) -> Vector:
        if self._sq is None:
            self._sq = [0.0] * len(params)
        out = list(params)
        for i, g in enumerate(grad):
            self._sq[i] = self.alpha * self._sq[i] + (1.0 - self.alpha) * g * g
            out[i] -= self.lr * g / (math.sqrt(self._sq[i]) + self.eps)
        return out


class Adam:
    """Kingma & Ba (2014): bias-corrected 1st and 2nd moment adaptive optimizer."""

    def __init__(
        self,
        lr: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        decoupled: bool = False,
    ) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.decoupled = decoupled
        self._m: Vector | None = None
        self._v: Vector | None = None
        self._t = 0

    def step(self, params: Vector, grad: Vector) -> Vector:
        if self._m is None or self._v is None:
            self._m = [0.0] * len(params)
            self._v = [0.0] * len(params)
        self._t += 1
        out = list(params)
        bc1 = 1.0 - self.beta1**self._t
        bc2 = 1.0 - self.beta2**self._t

        for i in range(len(params)):
            g = grad[i]
            if self.weight_decay > 0.0 and not self.decoupled:
                g += self.weight_decay * out[i]
            self._m[i] = self.beta1 * self._m[i] + (1.0 - self.beta1) * g
            self._v[i] = self.beta2 * self._v[i] + (1.0 - self.beta2) * g * g
            m_hat = self._m[i] / bc1
            v_hat = self._v[i] / bc2
            if self.weight_decay > 0.0 and self.decoupled:
                out[i] *= 1.0 - self.lr * self.weight_decay
            out[i] -= self.lr * m_hat / (math.sqrt(v_hat) + self.eps)
        return out


class AdamW(Adam):
    """Loshchilov & Hutter (2017): Adam with decoupled weight decay."""

    def __init__(
        self,
        lr: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        super().__init__(
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
            decoupled=True,
        )
