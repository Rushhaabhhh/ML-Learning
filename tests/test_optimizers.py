import pytest
from ml_masterclass.optimization.gd import SGD, minimize_batches

@pytest.mark.parametrize("size", [None, 1, 2])
def test_full_stochastic_and_mini_batch_descent(size):
    result = minimize_batches(lambda x, y: [x[0]-y], [3., 3., 3.], [0.], SGD(0.2), 100, size)
    assert result == pytest.approx([3.], abs=1e-6)


def test_momentum_accumulates_previous_gradients():
    opt = SGD(lr=1, momentum=0.5)
    assert opt.step([0.], [2.]) == [-2.]
    assert opt.step([-2.], [1.]) == [-4.]
    assert SGD(lr=1, momentum=0.5, nesterov=True).step([0.], [2.]) == [-3.]
