"""Gradient-descent update rules and data batching."""

from __future__ import annotations

from random import Random
from typing import Callable, Sequence, TypeVar

from ml_masterclass.math_core.linalg import Vector

Example = TypeVar("Example")


class SGD:
    def __init__(self, lr: float = 0.01) -> None:
        if lr <= 0:
            raise ValueError("learning rate must be positive")
        self.lr = lr

    def step(self, params: Vector, grad: Vector) -> Vector:
        if len(params) != len(grad):
            raise ValueError("gradient and parameters must have the same dimension")
        return [p - self.lr * g for p, g in zip(params, grad)]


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
