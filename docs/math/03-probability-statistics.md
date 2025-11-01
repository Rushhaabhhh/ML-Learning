# Track 02 — Probability, Bayes' Theorem, MLE & MAP

Machine learning is applied statistical inference under uncertainty.

## Bayes' Theorem & Regularization Duality

$$
\underbrace{P(\theta \mid \mathcal{D})}_{\text{Posterior}} = \frac{\overbrace{P(\mathcal{D} \mid \theta)}^{\text{Likelihood}} \cdot \overbrace{P(\theta)}^{\text{Prior}}}{\underbrace{P(\mathcal{D})}_{\text{Evidence}}}
$$

- **MLE (Maximum Likelihood):** $\hat{\theta}_{\text{MLE}} = \arg\max_\theta \sum_i \log P(x_i \mid \theta)$
  - Gaussian noise assumption $\implies$ **MSE loss**!
  - Bernoulli target assumption $\implies$ **Binary Cross-Entropy loss**!
  - Categorical target assumption $\implies$ **Categorical Cross-Entropy loss**!
- **MAP (Maximum A Posteriori):** $\hat{\theta}_{\text{MAP}} = \arg\max_\theta \big[\log P(\mathcal{D} \mid \theta) + \log P(\theta)\big]$
  - Zero-mean **Gaussian prior** $\mathcal{N}(0, \tau^2 I)$ $\implies$ **L2 Regularization (Ridge)**!
  - Zero-mean **Laplace prior** $\text{Laplace}(0, b)$ $\implies$ **L1 Regularization (Lasso)**!

```mermaid
flowchart LR
    G["Gaussian Likelihood"] --> MSE["MSE Loss"]
    B["Bernoulli Likelihood"] --> BCE["Binary Cross-Entropy"]
    GP["+ Gaussian Prior"] --> L2["L2 / Ridge Penalty"]
    LP["+ Laplace Prior"] --> L1["L1 / Lasso Penalty"]
```

- Code: `src/ml_masterclass/math_core/probability.py`, `statistics.py`
