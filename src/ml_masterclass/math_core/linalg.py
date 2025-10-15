"""Pure-Python vector and matrix primitives (dot, norms, matmul, transpose, outer product)."""

from __future__ import annotations

import math
from typing import Sequence

Vector = list[float]
Matrix = list[list[float]]


def zeros(rows: int, cols: int) -> Matrix:
    return [[0.0] * cols for _ in range(rows)]


def eye(n: int) -> Matrix:
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def shape(a: Matrix) -> tuple[int, int]:
    return (len(a), len(a[0]) if a else 0)


def dot(u: Sequence[float], v: Sequence[float]) -> float:
    if len(u) != len(v):
        raise ValueError(f"Vector dimension mismatch: {len(u)} vs {len(v)}")
    return sum(x * y for x, y in zip(u, v))


def l1_norm(u: Sequence[float]) -> float:
    return sum(abs(x) for x in u)


def l2_norm(u: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in u))


def linf_norm(u: Sequence[float]) -> float:
    return max((abs(x) for x in u), default=0.0)


def cosine_similarity(u: Sequence[float], v: Sequence[float]) -> float:
    denom = l2_norm(u) * l2_norm(v)
    if denom == 0.0:
        raise ValueError("Cosine similarity is undefined for zero vectors")
    return dot(u, v) / denom


def vec_add(u: Sequence[float], v: Sequence[float]) -> Vector:
    return [x + y for x, y in zip(u, v)]


def vec_sub(u: Sequence[float], v: Sequence[float]) -> Vector:
    return [x - y for x, y in zip(u, v)]


def vec_scale(u: Sequence[float], scalar: float) -> Vector:
    return [x * scalar for x in u]


def outer(u: Sequence[float], v: Sequence[float]) -> Matrix:
    return [[x * y for y in v] for x in u]


def transpose(a: Matrix) -> Matrix:
    if not a:
        return []
    rows, cols = shape(a)
    return [[a[r][c] for r in range(rows)] for c in range(cols)]


def matvec(a: Matrix, x: Sequence[float]) -> Vector:
    return [dot(row, x) for row in a]


def matmul(a: Matrix, b: Matrix) -> Matrix:
    m, k1 = shape(a)
    k2, n = shape(b)
    if k1 != k2:
        raise ValueError(f"Incompatible shapes for matmul: {(m, k1)} and {(k2, n)}")
    bt = transpose(b)
    return [[dot(a[i], bt[j]) for j in range(n)] for i in range(m)]


def mat_add(a: Matrix, b: Matrix) -> Matrix:
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def mat_scale(a: Matrix, scalar: float) -> Matrix:
    return [[x * scalar for x in row] for row in a]


def frobenius_norm(a: Matrix) -> float:
    return math.sqrt(sum(x * x for row in a for x in row))
