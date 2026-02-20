import pytest
from ml_masterclass.temporal.smoothing import simple_exponential_smoothing, holt_linear_forecast, holt_winters_additive_forecast

def test_constant_series_forecasts_stay_constant():
    assert simple_exponential_smoothing([3.]*5) == pytest.approx([3.]*5)
    assert holt_linear_forecast([3.]*5, horizon=2) == pytest.approx([3.,3.])
    assert holt_winters_additive_forecast([3.]*12,period=3,horizon=2) == pytest.approx([3.,3.])
