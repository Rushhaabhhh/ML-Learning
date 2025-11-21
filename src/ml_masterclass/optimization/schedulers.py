"""Learning-rate schedulers: Step decay, Exponential decay, and Linear Warmup + Cosine Annealing."""

from __future__ import annotations

import math


def step_lr(base_lr: float, epoch: int, step_size: int = 10, gamma: float = 0.5) -> float:
    return base_lr * (gamma ** (epoch // max(step_size, 1)))


def cosine_annealing_with_warmup(
    base_lr: float,
    step: int,
    warmup_steps: int,
    total_steps: int,
    min_lr: float = 0.0,
) -> float:
    if step < warmup_steps and warmup_steps > 0:
        return base_lr * (step + 1) / warmup_steps
    progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
