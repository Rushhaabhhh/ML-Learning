# Track 12 — Reinforcement Learning (Bandits, MDPs, Bellman & TD Control)

```mermaid
flowchart LR
    AG["Learner / Policy π(a|s)"] -- "Action aₜ" --> ENV["Environment (MDP)\nTransition P(s'|s,a)"]
    ENV -- "Next State sₜ₊₁ + Reward rₜ₊₁" --> AG
```

## Bellman Optimality Equation
$$
V^*(s) = \max_a \sum_{s'} P(s' \mid s, a)\big[R(s, a, s') + \gamma V^*(s')\big]
$$

## On-Policy SARSA vs Off-Policy Q-Learning
- **Q-Learning (Off-Policy):** updates toward greedy $\max_{a'} Q(s', a')$ regardless of exploration policy:
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \big[r + \gamma \max_{a'} Q(s', a') - Q(s, a)\big]$$
- **SARSA (On-Policy):** updates using the actual next action $a'$ chosen by $\varepsilon$-greedy policy (safer near cliffs!).
- **Multi-Armed Bandits:** balance Exploration vs Exploitation via $\varepsilon$-Greedy, **UCB1** ($\hat{\mu}_a + \sqrt{\frac{2\ln t}{N_a}}$), or Bayesian **Thompson Sampling**.

- Book: [Sutton & Barto — Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html)
- Code: `src/ml_masterclass/probabilistic_rl/bandits.py`, `mdp_rl.py`
