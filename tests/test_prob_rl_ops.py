"""Tests for Tracks 12-14: Generative (VAE/GAN/DDPM), Bayesian/GP, Bandits/RL, Shapley & Drift."""

from __future__ import annotations

import math
import random

from ml_masterclass.classical.linear import OLSRegression
from ml_masterclass.data_eval.metrics import r2_score
from ml_masterclass.interpretability_ops.drift import ks_two_sample_statistic, population_stability_index
from ml_masterclass.interpretability_ops.shapley_pfi import exact_shapley_values, permutation_feature_importance
from ml_masterclass.probabilistic_rl.bandits import EpsilonGreedyBandit, ThompsonSamplingBandit, UCB1Bandit
from ml_masterclass.probabilistic_rl.bayesian_gp import BayesianLinearRegression, GaussianProcessRegressor
from ml_masterclass.probabilistic_rl.generative import (
    DDPMSchedule,
    gan_minimax_losses,
    vae_elbo_loss,
    vae_kl_gaussian,
    vae_reparameterize,
)
from ml_masterclass.probabilistic_rl.mdp_rl import GridWorldMDP, q_learning, sarsa, value_iteration


def test_vae_gan_ddpm_and_bayesian_gp() -> None:
    assert math.isclose(vae_kl_gaussian([0.0, 0.0], [0.0, 0.0]), 0.0, abs_tol=1e-12)
    z = vae_reparameterize([1.0, -1.0], [0.0, 0.0])
    assert len(z) == 2
    assert vae_elbo_loss([1.0, 2.0], [1.0, 2.0], [0.0, 0.0], [0.0, 0.0]) == 0.0

    d_loss, g_loss = gan_minimax_losses([0.9, 0.85], [0.1, 0.2])
    assert d_loss > 0.0 and g_loss > 0.0

    sched = DDPMSchedule(timesteps=50)
    x0 = [1.0, -2.0]
    eps = [0.5, -0.3]
    xt = sched.q_sample(x0, t=20, noise=eps)
    recovered = sched.predict_x0_from_eps(xt, t=20, eps_pred=eps)
    assert math.isclose(recovered[0], x0[0], abs_tol=1e-9)
    assert math.isclose(recovered[1], x0[1], abs_tol=1e-9)

    # Bayesian Linear Regression & Gaussian Process uncertainty grows away from training data!
    x_tr = [[float(i)] for i in range(1, 7)]
    y_tr = [2.0 * float(i) for i in range(1, 7)]
    blr = BayesianLinearRegression().fit(x_tr, y_tr)
    means, vars_ = blr.predict([[3.0], [20.0]])
    assert abs(means[0] - 6.0) < 0.2 and vars_[1] > vars_[0]

    gp = GaussianProcessRegressor(length_scale=1.5).fit([[0.0], [2.0], [4.0]], [0.0, 1.0, 0.0])
    gp_means, gp_vars = gp.predict([[2.0], [10.0]])
    assert abs(gp_means[0] - 1.0) < 0.01 and gp_vars[1] > gp_vars[0]


def test_bandits_and_gridworld_rl() -> None:
    probs = [0.1, 0.2, 0.85]
    rng = random.Random(42)
    for bandit in [EpsilonGreedyBandit(3, 0.1), UCB1Bandit(3), ThompsonSamplingBandit(3)]:
        for _ in range(200):
            arm = bandit.select_arm()
            reward = 1.0 if rng.random() < probs[arm] else 0.0
            bandit.update(arm, reward)
        best = max(range(3), key=lambda a: bandit.alphas[a] / (bandit.alphas[a] + bandit.betas[a]) if hasattr(bandit, "alphas") else bandit.values[a])
        assert best == 2

    env = GridWorldMDP()
    v_star = value_iteration(env)
    assert v_star[(2, 3)] > v_star[(0, 0)] > 0.0

    q_tab = q_learning(env, episodes=300)
    assert max(q_tab[(0, 0)]) > 0.0

    sarsa_tab = sarsa(env, episodes=300)
    assert max(sarsa_tab[(0, 0)]) > 0.0


def test_shapley_efficiency_pfi_and_drift_detectors() -> None:
    # Linear model f(x) = 3*x0 + 0*x1 + 5 -> x0 must dominate both PFI and exact Shapley!
    x = [[float(i), float((i * 3) % 5)] for i in range(1, 12)]
    y = [3.0 * row[0] + 5.0 for row in x]
    model = OLSRegression().fit(x, y)

    pfi = permutation_feature_importance(model.predict, r2_score, x, y, n_repeats=10)
    assert pfi[0] > 0.5 and abs(pfi[1]) < 0.05

    x_explain = [10.0, 2.0]
    base, shap = exact_shapley_values(lambda v: model.predict([v])[0], x_explain, x)
    # Shapley Efficiency Axiom: base + sum(phi) == f(x_explain)
    assert math.isclose(base + sum(shap), model.predict([x_explain])[0], abs_tol=1e-6)
    assert abs(shap[0]) > 10.0 and abs(shap[1]) < 1e-6

    ref = [float(i) / 100.0 for i in range(100)]
    same = [float(i) / 100.0 for i in range(100)]
    shifted = [5.0 + float(i) / 100.0 for i in range(100)]
    assert population_stability_index(ref, same) < 0.01
    assert population_stability_index(ref, shifted) > 1.0
    assert ks_two_sample_statistic(ref, same) == 0.0
    assert ks_two_sample_statistic(ref, shifted) == 1.0
