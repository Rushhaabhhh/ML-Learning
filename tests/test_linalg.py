import pytest
from ml_masterclass.math_core.linalg import dot, l1_norm, l2_norm, matmul, matvec

def test_dot_norms_and_matrix_products():
    assert dot([1, 2], [3, 4]) == 11
    assert l1_norm([3, -4]) == 7
    assert l2_norm([3, -4]) == 5
    assert matvec([[1, 2]], [3, 4]) == [11]
    assert matmul([[1, 2]], [[3], [4]]) == [[11]]

def test_dot_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        dot([1], [2, 3])
