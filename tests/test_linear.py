import pytest
from ml_masterclass.classical.linear import OLSRegression

@pytest.mark.parametrize("solver", ["qr", "normal"])
def test_regression_solvers_recover_line(solver):
    model = OLSRegression(solver).fit([[0.], [1.], [2.], [3.]], [2., 5., 8., 11.])
    assert model.predict([[4.]]) == pytest.approx([14.])


def test_regularizers_fit_a_linear_signal():
    from ml_masterclass.classical.linear import RidgeRegression, LassoRegression, ElasticNetRegression
    x = [[float(i)] for i in range(10)]
    y = [3*row[0]+2 for row in x]
    for model in (RidgeRegression(0.01), LassoRegression(0.01), ElasticNetRegression(0.01)):
        assert model.fit(x, y).predict([[4.]]) == pytest.approx([14.], abs=0.1)
