"""LU decomposition, Gaussian elimination with partial pivoting, inverse, QR & least-squares."""

from __future__ import annotations

import math

from ml_masterclass.math_core.linalg import Matrix, Vector, dot, eye, l2_norm, matvec, shape, transpose, zeros

def lu_decomposition(a: Matrix) -> tuple[Matrix, Matrix, list[int], int]:
    """Doolittle LU decomposition with partial pivoting: P A = L U.

    Returns (L, U, perm, num_swaps).
    """
    n, cols = shape(a)
    if n != cols:
        raise ValueError("LU decomposition requires a square matrix")
    u = [row[:] for row in a]
    l = eye(n)
    perm = list(range(n))
    swaps = 0

    for k in range(n):
        pivot = max(range(k, n), key=lambda r: abs(u[r][k]))
        if abs(u[pivot][k]) < 1e-12:
            raise ValueError("Matrix is singular or numerically rank-deficient")
        if pivot != k:
            u[k], u[pivot] = u[pivot], u[k]
            perm[k], perm[pivot] = perm[pivot], perm[k]
            for j in range(k):
                l[k][j], l[pivot][j] = l[pivot][j], l[k][j]
            swaps += 1
        for i in range(k + 1, n):
            factor = u[i][k] / u[k][k]
            l[i][k] = factor
            for j in range(k, n):
                u[i][j] -= factor * u[k][j]

    return l, u, perm, swaps

def solve_linear(a: Matrix, b: Vector) -> Vector:
    """Solve A x = b via pivoted LU decomposition."""
    l, u, perm, _ = lu_decomposition(a)
    n = len(a)
    if len(b) != n:
        raise ValueError("right-hand side must match the system size")
    pb = [b[p] for p in perm]

    # Forward substitution: L y = P b
    y = [0.0] * n
    for i in range(n):
        y[i] = pb[i] - sum(l[i][j] * y[j] for j in range(i))

    # Back substitution: U x = y
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(u[i][j] * x[j] for j in range(i + 1, n))) / u[i][i]
    return x

def determinant(a: Matrix) -> float:
    n, cols = shape(a)
    if n != cols:
        raise ValueError("determinant requires a square matrix")
    try:
        _, u, _, swaps = lu_decomposition(a)
    except ValueError:
        return 0.0
    det = -1.0 if swaps % 2 else 1.0
    for i in range(len(u)):
        det *= u[i][i]
    return det

def inverse(a: Matrix) -> Matrix:
    n, cols = shape(a)
    if n != cols:
        raise ValueError("Matrix inverse requires a square matrix")
    inv_cols = [solve_linear(a, [1.0 if i == j else 0.0 for i in range(n)]) for j in range(n)]
    return transpose(inv_cols)
