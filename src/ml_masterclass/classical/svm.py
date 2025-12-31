"""Support Vector Machine (Linear & RBF Kernel) trained via Simplified SMO dual optimization."""

from __future__ import annotations

import math
import random

from ml_masterclass.math_core.linalg import Matrix, Vector, dot


def linear_kernel(u: Vector, v: Vector) -> float:
    return dot(u, v)


def rbf_kernel(u: Vector, v: Vector, gamma: float = 0.5) -> float:
    sq_dist = sum((a - b) ** 2 for a, b in zip(u, v))
    return math.exp(-gamma * sq_dist)


class KernelSVM:
    """Binary Support Vector Machine (`y in {-1, +1}` or `{0, 1}`) with Simplified SMO."""

    def __init__(
        self,
        c: float = 1.0,
        kernel: str = "rbf",
        gamma: float = 0.5,
        tol: float = 1e-3,
        max_passes: int = 30,
        seed: int = 42,
    ) -> None:
        self.c = c
        self.kernel = kernel
        self.gamma = gamma
        self.tol = tol
        self.max_passes = max_passes
        self.seed = seed
        self.alphas_: Vector = []
        self.b_: float = 0.0
        self.support_x_: Matrix = []
        self.support_y_: list[int] = []
        self._zero_one_labels = False

    def _k(self, u: Vector, v: Vector) -> float:
        if self.kernel == "linear":
            return linear_kernel(u, v)
        return rbf_kernel(u, v, gamma=self.gamma)

    def fit(self, x: Matrix, y: list[int]) -> KernelSVM:
        rng = random.Random(self.seed)
        self._zero_one_labels = set(y) <= {0, 1}
        ys = [1 if v == 1 else -1 for v in y]
        n = len(x)
        k_mat = [[self._k(x[i], x[j]) for j in range(n)] for i in range(n)]

        alphas = [0.0] * n
        b = 0.0
        passes = 0

        def decision_idx(i: int) -> float:
            return sum(alphas[m] * ys[m] * k_mat[m][i] for m in range(n)) + b

        while passes < self.max_passes:
            changed = 0
            for i in range(n):
                ei = decision_idx(i) - ys[i]
                if (ys[i] * ei < -self.tol and alphas[i] < self.c) or (
                    ys[i] * ei > self.tol and alphas[i] > 0.0
                ):
                    j = rng.randrange(n - 1)
                    if j >= i:
                        j += 1
                    ej = decision_idx(j) - ys[j]
                    ai_old, aj_old = alphas[i], alphas[j]

                    if ys[i] != ys[j]:
                        lo = max(0.0, aj_old - ai_old)
                        hi = min(self.c, self.c + aj_old - ai_old)
                    else:
                        lo = max(0.0, ai_old + aj_old - self.c)
                        hi = min(self.c, ai_old + aj_old)
                    if abs(lo - hi) < 1e-12:
                        continue

                    eta = 2.0 * k_mat[i][j] - k_mat[i][i] - k_mat[j][j]
                    if eta >= 0.0:
                        continue

                    aj_new = aj_old - ys[j] * (ei - ej) / eta
                    aj_new = max(lo, min(hi, aj_new))
                    if abs(aj_new - aj_old) < 1e-5:
                        continue

                    ai_new = ai_old + ys[i] * ys[j] * (aj_old - aj_new)
                    b1 = (
                        b
                        - ei
                        - ys[i] * (ai_new - ai_old) * k_mat[i][i]
                        - ys[j] * (aj_new - aj_old) * k_mat[i][j]
                    )
                    b2 = (
                        b
                        - ej
                        - ys[i] * (ai_new - ai_old) * k_mat[i][j]
                        - ys[j] * (aj_new - aj_old) * k_mat[j][j]
                    )
                    if 0.0 < ai_new < self.c:
                        b = b1
                    elif 0.0 < aj_new < self.c:
                        b = b2
                    else:
                        b = 0.5 * (b1 + b2)

                    alphas[i], alphas[j] = ai_new, aj_new
                    changed += 1
            passes = passes + 1 if changed == 0 else 0

        sv_idxs = [i for i, a in enumerate(alphas) if a > 1e-6]
        self.alphas_ = [alphas[i] for i in sv_idxs]
        self.support_x_ = [x[i] for i in sv_idxs]
        self.support_y_ = [ys[i] for i in sv_idxs]
        self.b_ = b
        return self

    def decision_function(self, x: Matrix) -> Vector:
        return [
            sum(a * sy * self._k(sx, row) for a, sy, sx in zip(self.alphas_, self.support_y_, self.support_x_))
            + self.b_
            for row in x
        ]

    def predict(self, x: Matrix) -> list[int]:
        raw = [1 if score >= 0.0 else -1 for score in self.decision_function(x)]
        if self._zero_one_labels:
            return [1 if v == 1 else 0 for v in raw]
        return raw
