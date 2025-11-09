# Track 02 — Information Theory for Machine Learning

Information theory quantifies uncertainty, surprise, and distribution mismatch — forming the foundation of Decision Tree splits, Cross-Entropy loss, VAEs, and Mutual Information feature selection.

## Core Quantities (Natural Log = nats; Base-2 Log = bits)

- **Shannon Entropy** (expected surprise of $P$):
  $$
  H(P) = -\sum_x P(x) \log P(x)
  $$
- **Cross-Entropy** (bits needed to encode samples from true $P$ using model $Q$):
  $$
  H(P, Q) = -\sum_x P(x) \log Q(x) = H(P) + D_{\text{KL}}(P \| Q)
  $$
  Because $H(P)$ is constant with respect to model parameters $\theta$, **minimizing cross-entropy is identical to minimizing KL divergence $D_{\text{KL}}(P \| Q)$**!
- **Kullback–Leibler (KL) Divergence** (asymmetric, $\ge 0$ by Gibbs' inequality):
  $$
  D_{\text{KL}}(P \| Q) = \sum_x P(x) \log \frac{P(x)}{Q(x)}
  $$
  - Forward KL $D_{\text{KL}}(P \| Q)$ is **mean-seeking** (mode-covering).
  - Reverse KL $D_{\text{KL}}(Q \| P)$ is **mode-seeking** (used in Variational Inference / VAEs).
- **Jensen–Shannon (JS) Divergence** (symmetric, bounded in $[0, \log 2]$):
  $$
  D_{\text{JS}}(P \| Q) = \frac{1}{2} D_{\text{KL}}(P \| M) + \frac{1}{2} D_{\text{KL}}(Q \| M), \qquad M = \frac{1}{2}(P + Q)
  $$
- **Mutual Information** (non-linear dependence between $X$ and $Y$; Information Gain in Trees!):
  $$
  I(X; Y) = D_{\text{KL}}\big(P(X, Y) \,\|\, P(X)P(Y)\big) = H(Y) - H(Y \mid X)
  $$

- Code: `src/ml_masterclass/math_core/info_theory.py`
