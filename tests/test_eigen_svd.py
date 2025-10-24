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


def test_svd_reconstructs_rectangular_and_rank_deficient_inputs():
    from ml_masterclass.math_core.decompositions import is_orthogonal
    from ml_masterclass.math_core.eigen_svd import low_rank_approx, svd_thin

    for a in ([[3., 2., 2.], [2., 3., -2.]], [[0., 1.], [0., 0.], [0., 0.]]):
        u, values, _ = svd_thin(a)
        assert is_orthogonal(u)
        for actual, expected in zip(low_rank_approx(a, len(values)), a):
            assert actual == pytest.approx(expected)
