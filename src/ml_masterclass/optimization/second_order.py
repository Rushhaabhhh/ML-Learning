"""Second-order optimization: Newton-Raphson & Limited-Memory BFGS (L-BFGS) with Armijo line search."""

from __future__ import annotations

from collections import deque
from typing import Callable

from ml_masterclass.math_core.decompositions import solve_linear
from ml_masterclass.math_core.linalg import Matrix, Vector, dot, l2_norm, vec_add, vec_scale, vec_sub


def armijo_line_search(
    f: Callable[[Vector], float],
    x: Vector,
    grad: Vector,
    direction: Vector,
    c1: float = 1e-4,
    beta: float = 0.5,
    max_backtracks: int = 30,
) -> float:
    alpha = 1.0
    fx = f(x)
    slope = dot(grad, direction)
    if slope >= 0.0:
        return 1e-3
    for _ in range(max_backtracks):
        if f(vec_add(x, vec_scale(direction, alpha))) <= fx + c1 * alpha * slope:
            return alpha
        alpha *= beta
    return alpha


def newton_raphson(
    f: Callable[[Vector], float],
    grad_fn: Callable[[Vector], Vector],
    hess_fn: Callable[[Vector], Matrix],
    x0: Vector,
    max_iter: int = 50,
    tol: float = 1e-8,
) -> Vector:
    """Damped Newton's method solving H d = -g with Armijo backtracking line search."""
    x = list(x0)
    for _ in range(max_iter):
        g = grad_fn(x)
        if l2_norm(g) < tol:
            break
        h = hess_fn(x)
        direction = solve_linear(h, [-gi for gi in g])
        alpha = armijo_line_search(f, x, g, direction)
        x = vec_add(x, vec_scale(direction, alpha))
    return x


def lbfgs(
    f: Callable[[Vector], float],
    grad_fn: Callable[[Vector], Vector],
    x0: Vector,
    history: int = 7,
    max_iter: int = 100,
    tol: float = 1e-7,
) -> Vector:
    """Two-loop recursion L-BFGS quasi-Newton optimizer."""
    x = list(x0)
    g = grad_fn(x)
    s_hist: deque[Vector] = deque(maxlen=history)
    y_hist: deque[Vector] = deque(maxlen=history)
    rho_hist: deque[float] = deque(maxlen=history)

    for _ in range(max_iter):
        if l2_norm(g) < tol:
            break
        q = list(g)
        alphas: list[float] = []
        for s, y, rho in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
            a = rho * dot(s, q)
            alphas.append(a)
            q = vec_sub(q, vec_scale(y, a))

        if y_hist:
            sy = dot(s_hist[-1], y_hist[-1])
            yy = dot(y_hist[-1], y_hist[-1])
            gamma = sy / max(yy, 1e-12)
        else:
            gamma = 1.0 / max(l2_norm(g), 1.0)
        r = vec_scale(q, gamma)

        for s, y, rho, a in zip(s_hist, y_hist, rho_hist, reversed(alphas)):
            b = rho * dot(y, r)
            r = vec_add(r, vec_scale(s, a - b))

        direction = [-ri for ri in r]
        step_size = armijo_line_search(f, x, g, direction)
        x_next = vec_add(x, vec_scale(direction, step_size))
        g_next = grad_fn(x_next)

        s = vec_sub(x_next, x)
        y = vec_sub(g_next, g)
        sy = dot(s, y)
        if sy > 1e-12:
            s_hist.append(s)
            y_hist.append(y)
            rho_hist.append(1.0 / sy)

        x, g = x_next, g_next
    return x
