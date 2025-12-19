import pytest
from ml_masterclass.classical.linear import OLSRegression

@pytest.mark.parametrize("solver", ["qr", "normal"])
def test_regression_solvers_recover_line(solver):
    model = OLSRegression(solver).fit([[0.], [1.], [2.], [3.]], [2., 5., 8., 11.])
    assert model.predict([[4.]]) == pytest.approx([14.])
