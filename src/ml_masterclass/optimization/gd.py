"""Gradient-descent update rules and data batching."""

from __future__ import annotations

from random import Random
from typing import Callable, Sequence, TypeVar

from ml_masterclass.math_core.linalg import Vector

Example = TypeVar("Example")


class SGD:
    """Gradient Descent with optional classical Momentum or Nesterov acceleration."""

    def __init__(self, lr: float = 0.01, momentum: float = 0.0, nesterov: bool = False) -> None:
        if lr <= 0 or not 0 <= momentum < 1:
            raise ValueError("invalid learning rate or momentum")
        self.lr = lr
        self.momentum = momentum
        self.nesterov = nesterov
        self._v: Vector | None = None

    def step(self, params: Vector, grad: Vector) -> Vector:
        if len(params) != len(grad) or (self._v is not None and len(self._v) != len(params)):
            raise ValueError("gradient and optimizer state must match the parameters")
        if self._v is None:
            self._v = [0.0] * len(params)
        out = list(params)
        for i in range(len(params)):
            v_prev = self._v[i]
            v_new = self.momentum * v_prev + grad[i]
            self._v[i] = v_new
            if self.nesterov:
                out[i] -= self.lr * (grad[i] + self.momentum * v_new)
            else:
                out[i] -= self.lr * v_new
        return out


def minimize_first_order(grad_fn, x0, optimizer, steps=500):
    x = list(x0)
    for _ in range(steps):
        x = optimizer.step(x, grad_fn(x))
    return x


def minimize_batches(
    sample_gradient: Callable[[Vector, Example], Vector],
    examples: Sequence[Example],
    x0: Vector,
    optimizer: SGD,
    epochs: int,
    batch_size: int | None = None,
    seed: int = 0,
) -> Vector:
    """Use full batches by default, samples with size 1, or minibatches."""
    if not examples or epochs < 0 or (batch_size is not None and batch_size < 1):
        raise ValueError("provide examples, a nonnegative epoch count, and a positive batch size")
    size = len(examples) if batch_size is None else batch_size
    rng = Random(seed)
    x = list(x0)
    indices = list(range(len(examples)))
    for _ in range(epochs):
        rng.shuffle(indices)
        for start in range(0, len(indices), size):
            batch = indices[start:start + size]
            gradient = [0.0] * len(x)
            for index in batch:
                sample = sample_gradient(x, examples[index])
                if len(sample) != len(x):
                    raise ValueError("sample gradient has the wrong dimension")
                for j, value in enumerate(sample):
                    gradient[j] += value / len(batch)
            x = optimizer.step(x, gradient)
    return x
