import pytest
from ml_masterclass.probabilistic_rl.bayesian_gp import BayesianLinearRegression, GaussianProcessRegressor

def test_posterior_predictive_variance_grows_away_from_observations():
    linear = BayesianLinearRegression().fit([[1.],[2.],[3.],[4.]], [2.,4.,6.,8.])
    means, vars_ = linear.predict([[2.],[20.]])
    assert means[0] == pytest.approx(4.,abs=.2)
    assert vars_[1] > vars_[0]
    gp = GaussianProcessRegressor().fit([[0.],[2.],[4.]],[0.,1.,0.])
    means, vars_ = gp.predict([[2.],[10.]])
    assert means[0] == pytest.approx(1.,abs=.01)
    assert vars_[1] > vars_[0]
