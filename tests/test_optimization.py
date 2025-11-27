"""Tests for Track 03: Numerical Optimization & Convergence Benchmarks."""

from __future__ import annotations

import math

from ml_masterclass.optimization.adaptive import AdaGrad, Adam, AdamW, RMSProp
from ml_masterclass.optimization.benchmarks import (
    quadratic_bowl,
    quadratic_bowl_grad,
    rosenbrock,
    rosenbrock_grad,
    rosenbrock_hess,
)
from ml_masterclass.optimization.gd import SGD, minimize_first_order
from ml_masterclass.optimization.schedulers import cosine_annealing_with_warmup, step_lr
from ml_masterclass.optimization.second_order import lbfgs, newton_raphson


def test_first_order_and_adaptive_optimizers_converge_on_bowl() -> None:
    x0 = [4.0, -3.0]
    for opt in [
        SGD(lr=0.05, momentum=0.8),
        SGD(lr=0.05, momentum=0.8, nesterov=True),
        AdaGrad(lr=0.5),
        RMSProp(lr=0.05),
        Adam(lr=0.1),
        AdamW(lr=0.1, weight_decay=0.01),
    ]:
        sol = minimize_first_order(quadratic_bowl_grad, x0, opt, steps=300)
        assert quadratic_bowl(sol) < 1e-3, f"Optimizer {type(opt).__name__} did not converge: {sol}"


def test_second_order_newton_and_lbfgs_solve_rosenbrock() -> None:
    x0 = [-1.2, 1.0]
    sol_newton = newton_raphson(rosenbrock, rosenbrock_grad, rosenbrock_hess, x0)
    assert rosenbrock(sol_newton) < 1e-8

    sol_lbfgs = lbfgs(rosenbrock, rosenbrock_grad, x0, max_iter=150)
    assert rosenbrock(sol_lbfgs) < 1e-6


def test_learning_rate_schedulers() -> None:
    assert math.isclose(step_lr(0.1, epoch=20, step_size=10, gamma=0.5), 0.025)
    assert math.isclose(cosine_annealing_with_warmup(0.1, step=0, warmup_steps=5, total_steps=20), 0.02)
    assert math.isclose(cosine_annealing_with_warmup(0.1, step=20, warmup_steps=5, total_steps=20, min_lr=0.001), 0.001)
