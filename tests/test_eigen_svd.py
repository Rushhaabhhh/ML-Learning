import pytest
from ml_masterclass.math_core.eigen_svd import jacobi_eigen_symmetric, power_iteration
from ml_masterclass.math_core.linalg import matvec

def test_eigenpairs_satisfy_the_eigenvector_equation():
    a = [[4., 1.], [1., 3.]]
    top, v = power_iteration(a)
    assert matvec(a, v) == pytest.approx([top * x for x in v])
    values, vectors = jacobi_eigen_symmetric(a)
    assert values[0] == pytest.approx(top)
    for index, value in enumerate(values):
        column = [row[index] for row in vectors]
        assert matvec(a, column) == pytest.approx([value * x for x in column])
    with pytest.raises(ValueError):
        jacobi_eigen_symmetric([[1., 2.], [0., 1.]])
