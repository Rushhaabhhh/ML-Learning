"""Numerical differentiation: central-difference gradients, Jacobians, Hessians & grad check."""

from __future__ import annotations

from typing import Callable, Sequence

from ml_masterclass.math_core.linalg import Matrix, Vector, l2_norm, vec_sub


def numerical_gradient(f: Callable[[Vector], float], x: Sequence[float], eps: float = 1e-5) -> Vector:
    """Central-difference gradient with O(eps^2) truncation error."""
    x_list = list(x)
    grad = [0.0] * len(x_list)
    for i in range(len(x_list)):
        orig = x_list[i]
        x_list[i] = orig + eps
        f_plus = f(x_list)
        x_list[i] = orig - eps
        f_minus = f(x_list)
        x_list[i] = orig
        grad[i] = (f_plus - f_minus) / (2.0 * eps)
    return grad


def numerical_jacobian(f: Callable[[Vector], Vector], x: Sequence[float], eps: float = 1e-5) -> Matrix:
    """Central-difference Jacobian J[i][j] = df_i / dx_j."""
    x_list = list(x)
    d = len(x_list)
    m = len(f(x_list))
    jac = [[0.0] * d for _ in range(m)]
    for j in range(d):
        orig = x_list[j]
        x_list[j] = orig + eps
        f_plus = f(x_list)
        x_list[j] = orig - eps
        f_minus = f(x_list)
        x_list[j] = orig
        for i in range(m):
            jac[i][j] = (f_plus[i] - f_minus[i]) / (2.0 * eps)
    return jac


def numerical_hessian(f: Callable[[Vector], float], x: Sequence[float], eps: float = 1e-4) -> Matrix:
    """Central-difference Hessian H[i][j] = d^2 f / (dx_i dx_j)."""
    return numerical_jacobian(lambda pt: numerical_gradient(f, pt, eps=eps), x, eps=eps)


def gradient_check(
    f: Callable[[Vector], float],
    analytic_grad: Sequence[float],
    x: Sequence[float],
    eps: float = 1e-5,
) -> float:
    """Return relative L2 error between analytic and numerical gradients (< 1e-6 is healthy)."""
    num = numerical_gradient(f, x, eps=eps)
    diff = l2_norm(vec_sub(analytic_grad, num))
    denom = max(l2_norm(analytic_grad) + l2_norm(num), 1e-12)
    return diff / denom
