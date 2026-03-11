import pytest
from ml_masterclass.deep_learning.activations import relu, leaky_relu, gelu, swish, softmax

def test_activations_and_shift_invariant_softmax():
    assert relu(-2.) == 0
    assert leaky_relu(-2.,.1) == -.2
    assert gelu(0) == swish(0) == 0
    assert softmax([1000,1001]) == pytest.approx(softmax([0,1]))
