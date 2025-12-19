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
