# Track 12 — Generative & Probabilistic Deep Learning

| Family | Training Objective | Likelihood Exact? | Sampling Speed | Key Mechanism |
| --- | --- | :---: | --- | --- |
| **VAE** (Kingma & Welling, 2013) | Maximize ELBO | Lower Bound | Fast (1 pass) | Reparameterization trick $z = \mu + \sigma \odot \varepsilon$ |
| **GAN / WGAN-GP** (Goodfellow, 2014) | Minimax / Wasserstein | No | Fast (1 pass) | Adversarial Generator vs Discriminator game |
| **Diffusion / DDPM** (Ho et al., 2020) | Predict added noise $\varepsilon_\theta(x_t, t)$ | Lower Bound | Iterative ($T$ steps) | Forward Gaussian noising $q(x_t \mid x_0)$ + reverse denoising |
| **Gaussian Processes** | Exact marginal likelihood | Exact closed-form | Exact posterior | Non-parametric kernel distribution over functions |

## VAE Evidence Lower Bound (ELBO)
$$
\mathcal{L}_{\text{ELBO}}(\theta, \phi; x) = \underbrace{\mathbb{E}_{q_\phi(z \mid x)}[\log p_\theta(x \mid z)]}_{\text{Reconstruction Fidelity}} - \underbrace{D_{\text{KL}}\big(q_\phi(z \mid x) \,\|\, p(z)\big)}_{\text{Latent Prior Regularizer}}
$$

- Code: `src/ml_masterclass/probabilistic_rl/generative.py`, `bayesian_gp.py`


### Wasserstein gradient penalty

Interpolate between a real and a generated sample. Differentiate the
critic output with respect to that interpolation, then average the
squared deviation of its gradient norm from one. The helper accepts
these gradients and returns the weighted penalty for the critic objective.
