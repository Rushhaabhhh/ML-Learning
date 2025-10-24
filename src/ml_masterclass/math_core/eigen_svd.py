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


def svd_thin(a: Matrix) -> tuple[Matrix, Vector, Matrix]:
    """Compute thin SVD `A = U diag(S) V^T` using Jacobi eigendecomposition of `A^T A` (or `A A^T`)."""
    m, n = shape(a)
    if m >= n:
        ata = matmul(transpose(a), a)
        eigvals, v = jacobi_eigen_symmetric(ata)
        singular_values = [math.sqrt(max(0.0, ev)) for ev in eigvals]
        v_cols = transpose(v)
        u_cols: list[Vector] = []
        for idx, sigma in enumerate(singular_values):
            if sigma > 1e-10:
                av = matvec(a, v_cols[idx])
                u_cols.append([x / sigma for x in av])
            else:
                # Complete orthonormal basis vector if singular value is zero
                for axis in range(m):
                    cand = [float(i == axis) for i in range(m)]
                    for prev in u_cols:
                        proj = dot(prev, cand)
                        cand = [x - proj * y for x, y in zip(cand, prev)]
                    norm_c = l2_norm(cand)
                    if norm_c > 1e-10:
                        u_cols.append([x / norm_c for x in cand])
                        break
                else:
                    raise ArithmeticError("could not complete the orthonormal SVD basis")
        return transpose(u_cols), singular_values, transpose(v)
    else:
        u_t, s_vals, vt_t = svd_thin(transpose(a))
        return transpose(vt_t), s_vals, transpose(u_t)


def low_rank_approx(a: Matrix, k: int) -> Matrix:
    """Optimal rank-k approximation `U_k diag(S_k) V_k^T` (Eckart-Young-Mirsky theorem)."""
    u, s, vt = svd_thin(a)
    r = min(k, len(s))
    m, _ = shape(u)
    _, n = shape(vt)
    out = zeros(m, n)
    for idx in range(r):
        sigma = s[idx]
        for i in range(m):
            for j in range(n):
                out[i][j] += sigma * u[i][idx] * vt[idx][j]
    return out
