import pytest
from ml_masterclass.optimization.gd import SGD, minimize_batches

@pytest.mark.parametrize("size", [None, 1, 2])
def test_full_stochastic_and_mini_batch_descent(size):
    result = minimize_batches(lambda x, y: [x[0]-y], [3., 3., 3.], [0.], SGD(0.2), 100, size)
    assert result == pytest.approx([3.], abs=1e-6)
