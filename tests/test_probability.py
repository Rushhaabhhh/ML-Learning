import math
import pytest
from ml_masterclass.math_core.probability import bayes_posterior, binomial_pmf, normal_cdf, normal_pdf, poisson_pmf

def test_probabilities_match_closed_form_examples():
    assert normal_cdf(0) == pytest.approx(0.5)
    assert normal_pdf(0) == pytest.approx(1 / math.sqrt(2 * math.pi))
    assert sum(binomial_pmf(k, 4, 0.3) for k in range(5)) == pytest.approx(1)
    assert poisson_pmf(0, 1) == pytest.approx(math.exp(-1))
    assert bayes_posterior(0.01, 0.9, 0.05) == pytest.approx(0.18)


def test_likelihood_and_map_estimators():
    from ml_masterclass.math_core.probability import beta_bernoulli_map, gaussian_mle
    assert gaussian_mle([2., 4., 6.]) == pytest.approx((4., 8 / 3))
    assert beta_bernoulli_map(7, 3, alpha=2., beta=2.) == pytest.approx(2 / 3)
