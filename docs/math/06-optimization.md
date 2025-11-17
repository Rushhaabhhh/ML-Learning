# Track 03 — Numerical Optimization & Convexity

```mermaid
flowchart TD
    OPT["Optimization Algorithm Families"]
    OPT --> FO["First-Order (∇f only)\nGD • SGD • Momentum • NAG"]
    OPT --> AD["Adaptive Per-Parameter\nAdaGrad • RMSProp • Adam • AdamW"]
    OPT --> SO["Second-Order (Curvature H)\nNewton-Raphson • Quasi-Newton (L-BFGS)"]
```

## Convexity & KKT Conditions
- **Convex Function:** $f(\lambda x + (1-\lambda)y) \le \lambda f(x) + (1-\lambda)f(y)$. Every local minimum is a **global minimum** (Linear Regression, Ridge, Lasso, Logistic Regression, SVM).
- **Non-Convex Landscapes (Deep Nets):** Dominated in high dimensions by **saddle points** (mixed positive & negative Hessian eigenvalues), not bad local minima.
- **KKT Conditions:** Necessary (and for convex problems with Slater's condition, sufficient) optimality conditions for constrained problems (primal feasibility, dual feasibility, stationarity, complementary slackness — directly yields SVM support vectors!).

## Adaptive Optimizers & Why AdamW Beat Adam
- **Momentum:** $v_t = \beta v_{t-1} + g_t$ accelerates down consistent ravines and damps oscillations.
- **Adam:** Tracks exponentially decayed first moment $m_t$ and second moment $v_t$ with bias corrections $\hat{m}_t = m_t / (1-\beta_1^t)$, $\hat{v}_t = v_t / (1-\beta_2^t)$.
- **AdamW (Loshchilov & Hutter, 2017):** Decouples weight decay $\theta \leftarrow (1 - \eta \lambda)\theta - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}$ instead of adding $\lambda\theta$ into the gradient $g_t$ (which broke L2 scaling inside Adam's adaptive denominator).

- Code: `src/ml_masterclass/optimization/` (`gd.py`, `adaptive.py`, `schedulers.py`, `second_order.py`, `benchmarks.py`)
