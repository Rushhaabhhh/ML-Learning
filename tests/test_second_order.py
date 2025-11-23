import pytest
from ml_masterclass.optimization.second_order import lbfgs, newton_raphson

def test_newton_and_lbfgs_find_quadratic_minimum():
    def f(x): return (x[0]-3)**2
    def gradient(x): return [2*(x[0]-3)]
    assert newton_raphson(f, gradient, lambda _: [[2.]], [0.]) == pytest.approx([3.])
    assert lbfgs(f, gradient, [0.]) == pytest.approx([3.])
