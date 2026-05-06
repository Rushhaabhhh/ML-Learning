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
