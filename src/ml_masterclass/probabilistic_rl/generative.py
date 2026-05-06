"""Generative modeling core math: VAE ELBO & reparameterization, GAN minimax, and DDPM diffusion schedule."""

from __future__ import annotations

import math

import random

from ml_masterclass.math_core.linalg import Vector

def vae_reparameterize(mu: Vector, log_var: Vector, seed: int = 42) -> Vector:
    """Reparameterization trick: z = mu + exp(0.5 * log_var) * eps, eps ~ N(0, I)."""
    rng = random.Random(seed)
    return [m + math.exp(0.5 * lv) * rng.gauss(0.0, 1.0) for m, lv in zip(mu, log_var)]

def vae_kl_gaussian(mu: Vector, log_var: Vector) -> float:
    """Exact closed-form KL(N(mu, diag(sigma^2)) || N(0, I))."""
    return -0.5 * sum(1.0 + lv - m * m - math.exp(lv) for m, lv in zip(mu, log_var))

def vae_elbo_loss(x: Vector, x_recon: Vector, mu: Vector, log_var: Vector, beta: float = 1.0) -> float:
    """Negative ELBO loss = Reconstruction MSE + beta * KL(q(z|x) || p(z))."""
    recon = sum((a - b) ** 2 for a, b in zip(x, x_recon))
    return recon + beta * vae_kl_gaussian(mu, log_var)


def gan_minimax_losses(d_real_probs: Vector, d_fake_probs: Vector) -> tuple[float, float]:
    """Goodfellow (2014) Discriminator & non-saturating Generator losses."""
    if not d_real_probs or not d_fake_probs:
        raise ValueError("real and generated scores must both be nonempty")
    if any(not 0 <= p <= 1 for p in (*d_real_probs, *d_fake_probs)):
        raise ValueError("discriminator scores must be probabilities")
    eps = 1e-12
    d_loss = -sum(
        math.log(max(pr, eps)) for pr in d_real_probs
    ) / len(d_real_probs) - sum(
        math.log(max(1.0 - pf, eps)) for pf in d_fake_probs
    ) / len(d_fake_probs)
    g_loss = -sum(math.log(max(pf, eps)) for pf in d_fake_probs) / len(d_fake_probs)
    return d_loss, g_loss


def wasserstein_gradient_penalty(gradients: list[Vector], weight: float = 10.0) -> float:
    """Penalize deviation of interpolated critic gradient norms from one."""
    if not gradients or weight < 0:
        raise ValueError("provide gradients and a nonnegative penalty weight")
    return weight * sum((math.sqrt(sum(value*value for value in grad))-1)**2 for grad in gradients) / len(gradients)
