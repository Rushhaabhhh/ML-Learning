# Classical Machine Learning — Regression & Evaluation Metrics

## Supervised Learning Taxonomy

```mermaid
flowchart TD
    SL["Supervised Learning\n(Labeled pairs (xᵢ, yᵢ))"]
    SL --> REG["Regression\n(Continuous target y ∈ ℝ)\nOLS • Ridge • Lasso • Trees"]
    SL --> CLS["Classification\n(Discrete class y ∈ {0..K-1})\nLogistic • SVM • Naive Bayes • Ensembles"]
```

---

## Classification Metrics

| Metric | Formula | When to Prioritize |
| --- | --- | --- |
| **Accuracy** | $\frac{TP + TN}{TP + TN + FP + FN}$ | Balanced classes with equal error costs |
| **Precision** | $\frac{TP}{TP + FP}$ | False positives are costly (spam filter, fraud block) |
| **Recall (TPR)** | $\frac{TP}{TP + FN}$ | False negatives are costly (cancer screening, security alerts) |
| **F1-Score** | $\frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$ | Harmonic balance of precision & recall |
| **$F_\beta$-Score** | $(1 + \beta^2)\frac{\text{Precision}\cdot\text{Recall}}{\beta^2\text{Precision} + \text{Recall}}$ | Weight recall $\beta$ times more than precision |
| **ROC-AUC / PR-AUC** | Area under TPR–FPR / Precision–Recall curves | Threshold-independent ranking (use **PR-AUC** under heavy class imbalance!) |

---

## Regression Metrics

- **Mean Squared Error (MSE):** $\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2$ — penalizes large outliers quadratically.
- **Root Mean Squared Error (RMSE):** $\text{RMSE} = \sqrt{\text{MSE}}$ — same physical units as $y$.
- **Mean Absolute Error (MAE):** $\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|$ — robust to outliers (optimal predictor is conditional median).
- **Coefficient of Determination ($R^2$):** $R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$
- **Adjusted $R^2$:** $R^2_{\text{adj}} = 1 - (1 - R^2)\frac{n - 1}{n - p - 1}$ — penalizes adding uninformative predictors $p$.

---

## Linear & Logistic Regression

### Multiple Linear Regression (OLS)
$$
\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b, \qquad \mathbf{w}^* = (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{y}
$$
In practice, prefer **QR decomposition** or **SVD** over forming $(\mathbf{X}^\top\mathbf{X})^{-1}$ directly because squaring the condition number $\kappa(\mathbf{X}^\top\mathbf{X}) = \kappa(\mathbf{X})^2$ amplifies floating-point error.

### Binary Logistic Regression
Models log-odds as a linear function of features:
$$
\log \frac{P(y=1 \mid \mathbf{x})}{1 - P(y=1 \mid \mathbf{x})} = \mathbf{w}^\top \mathbf{x} + b \quad \Longleftrightarrow \quad P(y=1 \mid \mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^\top \mathbf{x} + b)}}
$$

See full from-scratch implementations and tests in `src/ml_masterclass/classical/linear.py` and `src/ml_masterclass/classical/logistic.py`.
