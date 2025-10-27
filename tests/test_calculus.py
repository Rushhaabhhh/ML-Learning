import pytest
from ml_masterclass.math_core.calculus import numerical_gradient, numerical_hessian, numerical_jacobian

def test_finite_differences_match_analytic_derivatives():
    def f(v):
        return v[0]**2 + 3*v[0]*v[1] + 2*v[1]**2
    assert numerical_gradient(f, [2., -1.]) == pytest.approx([1., 2.])
    h = numerical_hessian(f, [2., -1.])
    assert h[0] == pytest.approx([2., 3.], abs=1e-4)
    j = numerical_jacobian(lambda v: [v[0]*v[1], v[0]+v[1]], [3., 4.])
    assert j[0] == pytest.approx([4., 3.])
