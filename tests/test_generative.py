import pytest
from ml_masterclass.probabilistic_rl.generative import vae_reparameterize, vae_kl_gaussian, vae_elbo_loss

def test_gaussian_prior_kl_and_elbo_components():
    assert vae_kl_gaussian([0.,0.],[0.,0.]) == pytest.approx(0)
    assert vae_kl_gaussian([2.],[0.]) == pytest.approx(2)
    assert vae_elbo_loss([1.],[0.],[0.],[0.]) == pytest.approx(1)
    assert vae_reparameterize([1.],[0.],seed=17) == vae_reparameterize([1.],[0.],seed=17)
