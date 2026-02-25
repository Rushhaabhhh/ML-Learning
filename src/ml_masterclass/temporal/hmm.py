"""Discrete Hidden Markov Model: Forward log-likelihood & Viterbi optimal state decoding."""

from __future__ import annotations

import math

from ml_masterclass.math_core.linalg import Matrix, Vector


class DiscreteHMM:
    def __init__(self, start_probs: Vector, trans_probs: Matrix, emit_probs: Matrix) -> None:
        self.pi = start_probs
        self.a = trans_probs
        self.b = emit_probs
        self.n_states = len(start_probs)

    def forward_log_likelihood(self, obs: list[int]) -> float:
        """Compute log P(obs | model) via scaled Forward dynamic programming."""
        alpha = [self.pi[s] * self.b[s][obs[0]] for s in range(self.n_states)]
        scale = sum(alpha) or 1e-300
        alpha = [v / scale for v in alpha]
        log_ll = math.log(scale)

        for t in range(1, len(obs)):
            next_alpha = [
                sum(alpha[prev] * self.a[prev][curr] for prev in range(self.n_states))
                * self.b[curr][obs[t]]
                for curr in range(self.n_states)
            ]
            scale = sum(next_alpha) or 1e-300
            alpha = [v / scale for v in next_alpha]
            log_ll += math.log(scale)
        return log_ll

    def viterbi_decode(self, obs: list[int]) -> list[int]:
        """Find the single most probable latent state sequence via log-space Viterbi DP."""
        eps = 1e-300
        dp = [math.log(max(self.pi[s], eps)) + math.log(max(self.b[s][obs[0]], eps)) for s in range(self.n_states)]
        backpointers: list[list[int]] = []

        for t in range(1, len(obs)):
            new_dp = []
            bp = []
            for curr in range(self.n_states):
                best_prev = max(
                    range(self.n_states),
                    key=lambda prev: dp[prev] + math.log(max(self.a[prev][curr], eps)),
                )
                score = (
                    dp[best_prev]
                    + math.log(max(self.a[best_prev][curr], eps))
                    + math.log(max(self.b[curr][obs[t]], eps))
                )
                new_dp.append(score)
                bp.append(best_prev)
            dp = new_dp
            backpointers.append(bp)

        best_last = max(range(self.n_states), key=lambda s: dp[s])
        path = [best_last]
        for bp in reversed(backpointers):
            path.append(bp[path[-1]])
        path.reverse()
        return path


    def posterior(self, observations):
        """State marginals from the scaled Forward–Backward recursion."""
        if not observations:
            return []
        n = self.n_states
        alpha, scales = [], []
        current = [self.pi[i]*self.b[i][observations[0]] for i in range(n)]
        for step, obs in enumerate(observations):
            if step:
                current = [
                    self.b[j][obs]*sum(alpha[-1][i]*self.a[i][j] for i in range(n))
                    for j in range(n)
                ]
            scale = sum(current)
            if not scale:
                raise ValueError("observations have zero probability")
            scales.append(scale)
            alpha.append([value/scale for value in current])
        beta = [1.0]*n
        result = [alpha[-1]]
        for step in range(len(observations)-2,-1,-1):
            obs = observations[step+1]
            beta = [
                sum(self.a[i][j]*self.b[j][obs]*beta[j] for j in range(n))/scales[step+1]
                for i in range(n)
            ]
            weight = [a*b for a,b in zip(alpha[step],beta)]
            scale = sum(weight)
            result.append([value/scale for value in weight])
        return result[::-1]
