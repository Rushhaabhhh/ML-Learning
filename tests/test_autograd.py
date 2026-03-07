import pytest
from ml_masterclass.deep_learning.autograd import Value

def test_backward_accumulates_leaves_without_reusing_intermediate_gradients():
    x = Value(2.)
    y = (x*x)*3
    y.backward()
    assert x.grad == pytest.approx(12)
    y.backward()
    assert x.grad == pytest.approx(24)
