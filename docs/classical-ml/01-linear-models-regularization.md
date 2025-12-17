# Track 05 — Linear Models, Regularization Geometry & GLMs

## L1 (Lasso) vs L2 (Ridge) Regularization Geometry

| Model | Objective | Geometry | Effect on Weights |
| --- | --- | --- | --- |
| **OLS** | $\frac{1}{2n}\|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2$ | Unconstrained | Unbiased, high variance under collinearity |
| **Ridge (L2)** | $\text{OLS} + \frac{\lambda}{2}\|\mathbf{w}\|_2^2$ | Spherical ball | Shrinks weights smoothly toward 0; closed-form $(\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I})^{-1}\mathbf{X}^\top\mathbf{y}$ |
| **Lasso (L1)** | $\text{OLS} + \lambda\|\mathbf{w}\|_1$ | Diamond polytope (sharp corners on axes) | Drives irrelevant weights to **exact zero** (built-in feature selection via soft-thresholding) |
| **ElasticNet** | $\text{OLS} + \lambda_1\|\mathbf{w}\|_1 + \frac{\lambda_2}{2}\|\mathbf{w}\|_2^2$ | Rounded diamond | Sparsity + grouped selection for correlated features |

## Generalized Linear Models (GLMs)
Every GLM pairs an exponential-family distribution with a canonical link function $g(\mathbb{E}[y \mid \mathbf{x}]) = \mathbf{w}^\top \mathbf{x} + b$:
- Gaussian + Identity link $\to$ Linear Regression
- Bernoulli + Logit link $\to$ Binary Logistic Regression
- Categorical + Softmax link $\to$ Multinomial Softmax Regression

- Code: `src/ml_masterclass/classical/linear.py`, `logistic.py`, `naive_bayes.py`
