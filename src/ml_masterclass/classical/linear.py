"""OLS (QR), Ridge (L2 closed-form), Lasso (L1 coordinate descent), and ElasticNet regression."""

from __future__ import annotations

from ml_masterclass.math_core.decompositions import qr_least_squares, solve_linear

from ml_masterclass.math_core.linalg import Matrix, Vector, dot, matmul, matvec, transpose

def _add_bias(x: Matrix) -> Matrix:
    return [[1.0] + row for row in x]

class OLSRegression:
    """Ordinary Least Squares solved stably via QR decomposition."""

    def __init__(self, solver: str = "qr") -> None:
        if solver not in {"qr", "normal"}:
            raise ValueError("solver must be qr or normal")
        self.solver = solver
        self.weights_: Vector = []
        self.bias_: float = 0.0

    def fit(self, x: Matrix, y: Vector) -> OLSRegression:
        design = _add_bias(x)
        if self.solver == "normal":
            transposed = transpose(design)
            params = solve_linear(matmul(transposed, design), matvec(transposed, y))
        else:
            params = qr_least_squares(design, y)
        self.bias_ = params[0]
        self.weights_ = params[1:]
        return self

    def predict(self, x: Matrix) -> Vector:
        return [dot(row, self.weights_) + self.bias_ for row in x]


class RidgeRegression:
    """L2-regularized regression: (X^T X + alpha I) w = X^T y (bias unpenalized)."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.weights_: Vector = []
        self.bias_: float = 0.0

    def fit(self, x: Matrix, y: Vector) -> RidgeRegression:
        xb = _add_bias(x)
        xbt = transpose(xb)
        gram = matmul(xbt, xb)
        for j in range(1, len(gram)):
            gram[j][j] += self.alpha
        rhs = matvec(xbt, y)
        params = solve_linear(gram, rhs)
        self.bias_ = params[0]
        self.weights_ = params[1:]
        return self

    def predict(self, x: Matrix) -> Vector:
        return [dot(row, self.weights_) + self.bias_ for row in x]

def _soft_threshold(rho: float, lam: float) -> float:
    if rho > lam:
        return rho - lam
    if rho < -lam:
        return rho + lam
    return 0.0

class ElasticNetRegression:
    """Coordinate descent solver for L1 (Lasso) + L2 (Ridge) regularized regression."""

    def __init__(
        self,
        alpha: float = 0.1,
        l1_ratio: float = 0.5,
        max_iter: int = 500,
        tol: float = 1e-6,
    ) -> None:
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.max_iter = max_iter
        self.tol = tol
        self.weights_: Vector = []
        self.bias_: float = 0.0

    def fit(self, x: Matrix, y: Vector) -> ElasticNetRegression:
        n, d = len(x), len(x[0])
        w = [0.0] * d
        b = sum(y) / n
        l1 = self.alpha * self.l1_ratio
        l2 = self.alpha * (1.0 - self.l1_ratio)

        for _ in range(self.max_iter):
            max_delta = 0.0
            b_new = sum(y[i] - dot(x[i], w) for i in range(n)) / n
            max_delta = max(max_delta, abs(b_new - b))
            b = b_new

            for j in range(d):
                xj_sq = sum(x[i][j] ** 2 for i in range(n)) / n
                if xj_sq < 1e-12:
                    continue
                rho = sum(
                    x[i][j] * (y[i] - b - (dot(x[i], w) - w[j] * x[i][j])) for i in range(n)
                ) / n
                w_new = _soft_threshold(rho, l1) / (xj_sq + l2)
                max_delta = max(max_delta, abs(w_new - w[j]))
                w[j] = w_new
            if max_delta < self.tol:
                break

        self.weights_ = w
        self.bias_ = b
        return self

    def predict(self, x: Matrix) -> Vector:
        return [dot(row, self.weights_) + self.bias_ for row in x]

class LassoRegression(ElasticNetRegression):
    """L1-regularized Lasso regression via coordinate descent (`l1_ratio = 1.0`)."""

    def __init__(self, alpha: float = 0.1, max_iter: int = 500, tol: float = 1e-6) -> None:
        super().__init__(alpha=alpha, l1_ratio=1.0, max_iter=max_iter, tol=tol)
