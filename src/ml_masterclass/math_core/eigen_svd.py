"""Power iteration, Jacobi symmetric eigendecomposition, and thin SVD / low-rank approximation."""

from __future__ import annotations

import math

from ml_masterclass.math_core.linalg import Matrix, Vector, dot, eye, l2_norm, matmul, matvec, shape, transpose, zeros

def power_iteration(a: Matrix, max_iter: int = 500, tol: float = 1e-10) -> tuple[float, Vector]:
    """Compute dominant eigenvalue and unit eigenvector via Power Iteration."""
    n, cols = shape(a)
    if n == 0 or n != cols:
        raise ValueError("Power iteration requires a nonempty square matrix")
    v = [1.0 / math.sqrt(n)] * n
    eigenvalue = 0.0
    for _ in range(max_iter):
        av = matvec(a, v)
        norm_av = l2_norm(av)
        if norm_av < 1e-15:
            return 0.0, v
        v_next = [x / norm_av for x in av]
        new_val = dot(v_next, matvec(a, v_next))
        if abs(new_val - eigenvalue) < tol and l2_norm([x - y for x, y in zip(v_next, v)]) < tol:
            return new_val, v_next
        v, eigenvalue = v_next, new_val
    return eigenvalue, v

def jacobi_eigen_symmetric(
    a: Matrix, max_iter: int = 1000, tol: float = 1e-11
) -> tuple[Vector, Matrix]:
    """Compute all eigenvalues and orthonormal eigenvectors of a symmetric matrix via Jacobi rotations.

    Returns `(eigenvalues_desc, Q)` where columns of `Q` are eigenvectors ordered by descending eigenvalue.
    """
    n, cols = shape(a)
    if n != cols:
        raise ValueError("Jacobi eigendecomposition requires a square symmetric matrix")
    if any(
        not math.isclose(a[i][j], a[j][i], abs_tol=tol)
        for i in range(n) for j in range(i)
    ):
        raise ValueError("Jacobi eigendecomposition requires a symmetric matrix")
    s = [row[:] for row in a]
    v = eye(n)

    for _ in range(max_iter):
        # Find largest off-diagonal entry
        p, q, max_val = 0, 1, 0.0
        for i in range(n):
            for j in range(i + 1, n):
                if abs(s[i][j]) > max_val:
                    max_val = abs(s[i][j])
                    p, q = i, j
        if max_val < tol:
            break

        diff = s[q][q] - s[p][p]
        if abs(diff) < 1e-15:
            theta = math.pi / 4.0
        else:
            theta = 0.5 * math.atan2(2.0 * s[p][q], diff)
        c, sn = math.cos(theta), math.sin(theta)

        app, aqq, apq = s[p][p], s[q][q], s[p][q]
        s[p][p] = c * c * app - 2.0 * sn * c * apq + sn * sn * aqq
        s[q][q] = sn * sn * app + 2.0 * sn * c * apq + c * c * aqq
        s[p][q] = 0.0
        s[q][p] = 0.0

        for k in range(n):
            if k != p and k != q:
                akp, akq = s[k][p], s[k][q]
                s[k][p] = s[p][k] = c * akp - sn * akq
                s[k][q] = s[q][k] = sn * akp + c * akq

        for k in range(n):
            vkp, vkq = v[k][p], v[k][q]
            v[k][p] = c * vkp - sn * vkq
            v[k][q] = sn * vkp + c * vkq

    eigenpairs = sorted(
        [(s[i][i], [v[r][i] for r in range(n)]) for i in range(n)],
        key=lambda pair: pair[0],
        reverse=True,
    )
    vals = [ep[0] for ep in eigenpairs]
    vecs = transpose([ep[1] for ep in eigenpairs])
    return vals, vecs
