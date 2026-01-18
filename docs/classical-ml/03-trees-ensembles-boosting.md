# Track 06 — Decision Trees, Random Forests, AdaBoost & XGBoost

```mermaid
flowchart TD
    TREE["CART Decision Tree\n(Low Bias, High Variance)"]
    TREE --> BAG["Bagging / Random Forest\nParallel Bootstrap + Feature Subsampling\n=> Reduces VARIANCE"]
    TREE --> BOOST["Boosting (AdaBoost / GBDT / XGBoost)\nSequential Additive Residual Fitting\n=> Reduces BIAS"]
```

## Tree Splitting Criteria
- **Gini Impurity:** $G = 1 - \sum_c p_c^2$ (fast default in CART)
- **Information Gain (Entropy):** $IG = H(\text{parent}) - \sum_k \frac{n_k}{n} H(\text{child}_k)$
- **Variance Reduction (Regression):** $\Delta = \text{Var}(\text{parent}) - \sum_k \frac{n_k}{n}\text{Var}(\text{child}_k)$

## XGBoost Second-Order Newton Gain (Chen & Guestrin, 2016)
Instead of only first-order pseudo-residuals $g_i = \partial_{\hat{y}} \ell(y_i, \hat{y}_i)$, XGBoost uses a second-order Taylor expansion with Hessian $h_i = \partial^2_{\hat{y}} \ell(y_i, \hat{y}_i)$ and L2 leaf penalty $\lambda$, split cost $\gamma$:

$$
w_j^* = -\frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda}, \qquad \text{Gain} = \frac{1}{2}\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma
$$

- Code: `src/ml_masterclass/classical/trees.py`, `ensembles.py`, `boosting.py`


### Histogram split search

Accumulate the first and second derivatives in each feature bin, then
scan cumulative left-bin sums. Right-bin sums follow by subtraction from
the totals. This compares the gain from grouped thresholds with the
exact per-threshold search, which can consider splits inside each bin.
