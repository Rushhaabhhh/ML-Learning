"""Classic optimization benchmark surfaces: Ill-conditioned Quadratic & 2D Rosenbrock banana."""

from __future__ import annotations

from ml_masterclass.math_core.linalg import Matrix, Vector


def rosenbrock(x: Vector) -> float:
    """Global minimum at (1, 1) with f(1, 1) = 0; curved narrow valley challenges plain GD."""
    return (1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] * x[0]) ** 2


def rosenbrock_grad(x: Vector) -> Vector:
    dx = -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] * x[0])
    dy = 200.0 * (x[1] - x[0] * x[0])
    return [dx, dy]


def rosenbrock_hess(x: Vector) -> Matrix:
    h00 = 2.0 - 400.0 * x[1] + 1200.0 * x[0] * x[0]
    h01 = -400.0 * x[0]
    h11 = 200.0
    return [[h00, h01], [h01, h11]]


def quadratic_bowl(x: Vector) -> float:
    """Ill-conditioned convex bowl: f(x, y) = 0.5 * (x^2 + 20 * y^2)."""
    return 0.5 * (x[0] * x[0] + 20.0 * x[1] * x[1])


def quadratic_bowl_grad(x: Vector) -> Vector:
    return [x[0], 20.0 * x[1]]
