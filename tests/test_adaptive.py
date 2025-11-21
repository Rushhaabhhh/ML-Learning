import pytest
from ml_masterclass.optimization.adaptive import AdaGrad, Adam, AdamW, RMSProp
from ml_masterclass.optimization.gd import minimize_first_order

@pytest.mark.parametrize("optimizer", [AdaGrad(0.5), Adam(0.1), AdamW(0.1), RMSProp(0.05)])
def test_adaptive_optimizers_reduce_a_scalar_quadratic(optimizer):
    x = minimize_first_order(lambda x: [2*x[0]], [2.], optimizer, steps=200)
    assert abs(x[0]) < 0.12
