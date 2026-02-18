import pytest
from ml_masterclass.temporal.decomposition import autocorrelation, moving_average, partial_autocorrelation

def test_moving_average_and_lag_zero():
    x = [1., 2., 4., 3., 6., 8.]
    assert moving_average(x, 2) == pytest.approx([1.5,3.,3.5,4.5,7.])
    assert autocorrelation(x,2)[0] == pytest.approx(1)
    assert partial_autocorrelation(x,2)[0] == pytest.approx(1)
