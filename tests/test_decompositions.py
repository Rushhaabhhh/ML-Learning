import pytest
from ml_masterclass.math_core.decompositions import determinant, inverse, lu_decomposition, solve_linear
from ml_masterclass.math_core.linalg import matmul

def test_pivoted_lu_reconstructs_permuted_matrix():
    a = [[0., 2.], [3., 4.]]
    l, u, permutation, swaps = lu_decomposition(a)
    assert matmul(l, u) == [a[i] for i in permutation]
    assert swaps == 1
    assert determinant(a) == -6
    assert solve_linear(a, [4., 11.]) == pytest.approx([1., 2.])
    for result, expected in zip(matmul(a, inverse(a)), [[1, 0], [0, 1]]):
        assert result == pytest.approx(expected)

def test_lu_validates_rhs_and_singular_matrix():
    with pytest.raises(ValueError):
        solve_linear([[1.]], [])
    assert determinant([[1., 1.], [1., 1.]]) == 0
