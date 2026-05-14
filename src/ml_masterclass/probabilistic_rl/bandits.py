"""Multi-Armed Bandits: Epsilon-Greedy, UCB1, and Bayesian Beta Thompson Sampling."""

from __future__ import annotations

import math
import random


class EpsilonGreedyBandit:
    def __init__(self, n_arms: int, epsilon: float = 0.1, seed: int = 42) -> None:
        self.n_arms = n_arms
        self.epsilon = epsilon
        self._rng = random.Random(seed)
        self.counts = [0] * n_arms
        self.values = [0.0] * n_arms

    def select_arm(self) -> int:
        if self._rng.random() < self.epsilon:
            return self._rng.randrange(self.n_arms)
        return max(range(self.n_arms), key=lambda a: self.values[a])

    def update(self, arm: int, reward: float) -> None:
        self.counts[arm] += 1
        n = self.counts[arm]
        self.values[arm] += (reward - self.values[arm]) / n


class UCB1Bandit:
    """Upper Confidence Bound: selects argmax(Q_a + sqrt(2 ln(t) / N_a))."""

    def __init__(self, n_arms: int) -> None:
        self.n_arms = n_arms
        self.counts = [0] * n_arms
        self.values = [0.0] * n_arms
        self.total_pulls = 0

    def select_arm(self) -> int:
        for a in range(self.n_arms):
            if self.counts[a] == 0:
                return a
        return max(
            range(self.n_arms),
            key=lambda a: self.values[a] + math.sqrt(2.0 * math.log(self.total_pulls) / self.counts[a]),
        )

    def update(self, arm: int, reward: float) -> None:
        self.total_pulls += 1
        self.counts[arm] += 1
        self.values[arm] += (reward - self.values[arm]) / self.counts[arm]


class ThompsonSamplingBandit:
    """Bernoulli Thompson Sampling maintaining conjugate Beta(alpha, beta) per arm."""

    def __init__(self, n_arms: int, seed: int = 42) -> None:
        self.n_arms = n_arms
        self._rng = random.Random(seed)
        self.alphas = [1.0] * n_arms
        self.betas = [1.0] * n_arms

    def select_arm(self) -> int:
        samples = [self._rng.betavariate(self.alphas[a], self.betas[a]) for a in range(self.n_arms)]
        return max(range(self.n_arms), key=lambda a: samples[a])

    def update(self, arm: int, reward: float) -> None:
        if reward > 0.5:
            self.alphas[arm] += 1.0
        else:
            self.betas[arm] += 1.0
