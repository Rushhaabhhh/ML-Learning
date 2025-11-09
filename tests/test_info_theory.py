import pytest
from ml_masterclass.math_core.info_theory import cross_entropy, entropy, js_divergence, kl_divergence, mutual_information

def test_information_theory_identities():
    p, q = [0.5, 0.5], [0.25, 0.75]
    assert entropy(p) == pytest.approx(1)
    assert cross_entropy(p, q) == pytest.approx(entropy(p) + kl_divergence(p, q))
    assert js_divergence(p, q) == pytest.approx(js_divergence(q, p))
    assert mutual_information([0, 0, 1, 1], [0, 0, 1, 1]) == pytest.approx(1)
