import pytest
from ml_masterclass.temporal.arima import ARIMAForecaster, ARMAForecaster

def test_arma_orders_and_integrated_forecasts():
    for p,q in [(1,0), (0,1), (1,1)]:
        assert ARMAForecaster(p,q).fit([5.]*12).forecast(3) == pytest.approx([5.]*3)
    line = [5.+2*i for i in range(12)]
    assert ARIMAForecaster(p=1,d=1,q=1).fit(line).forecast(2) == pytest.approx([29.,31.])
