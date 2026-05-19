# Track 13 — Model Interpretability & Data Drift Monitoring

## Feature Attribution Methods
- **Permutation Feature Importance (PFI):** shuffle feature $j$ on validation data and measure performance drop (model-agnostic, fast; beware correlated features).
- **Exact Shapley Values (SHAP, Lundberg & Lee 2017):** unique game-theoretic attribution satisfying Efficiency ($\sum_i \phi_i = f(x) - \mathbb{E}[f]$), Symmetry, Dummy, and Additivity:
  $$
  \phi_i = \sum_{S \subseteq N \setminus \{i\}} \frac{|S|!\,(|N| - |S| - 1)!}{|N|!}\big[v(S \cup \{i\}) - v(S)\big]
  $$

## Production Drift Monitoring
- **Population Stability Index (PSI):** $\text{PSI} = \sum_b (P_b - Q_b)\ln(P_b / Q_b)$
  - `< 0.10`: No significant shift | `0.10 – 0.25`: Moderate shift | `> 0.25`: Major covariate drift (retrain/alert!)
- **Kolmogorov–Smirnov (KS) 2-Sample Statistic:** $D = \sup_x |F_{\text{train}}(x) - F_{\text{prod}}(x)|$

- Code: `src/ml_masterclass/interpretability_ops/shapley_pfi.py`, `drift.py`
