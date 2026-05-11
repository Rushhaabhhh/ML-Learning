import pytest
from ml_masterclass.probabilistic_rl.generative import vae_reparameterize, vae_kl_gaussian, vae_elbo_loss

def test_gaussian_prior_kl_and_elbo_components():
    assert vae_kl_gaussian([0.,0.],[0.,0.]) == pytest.approx(0)
    assert vae_kl_gaussian([2.],[0.]) == pytest.approx(2)
    assert vae_elbo_loss([1.],[0.],[0.],[0.]) == pytest.approx(1)
    assert vae_reparameterize([1.],[0.],seed=17) == vae_reparameterize([1.],[0.],seed=17)


def test_gan_probability_losses_and_gradient_penalty():
    from ml_masterclass.probabilistic_rl.generative import gan_minimax_losses, wasserstein_gradient_penalty
    d,g = gan_minimax_losses([.9,.8],[.1])
    assert d > 0 and g > 0
    assert wasserstein_gradient_penalty([[1.,0.]]) == 0
    assert wasserstein_gradient_penalty([[0.,0.]]) == 10


def test_forward_noise_and_terminal_reverse_step():
    from ml_masterclass.probabilistic_rl.generative import DDPMSchedule
    schedule = DDPMSchedule(timesteps=10)
    x0, noise = [1.,-2.], [.1,.4]
    xt = schedule.q_sample(x0,0,noise)
    assert schedule.reverse_step(xt,0,noise,[100.,100.]) == pytest.approx(x0)
