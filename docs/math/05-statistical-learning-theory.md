# Track 02 — Statistical Learning Theory (Bias–Variance & Generalization)

## The Bias–Variance Decomposition (Squared Loss)

For $y = f(x) + \varepsilon$ where $\mathbb{E}[\varepsilon] = 0$, $\text{Var}(\varepsilon) = \sigma^2$, the expected test error of a learned estimator $\hat{f}$ at point $x$ decomposes exactly into three terms:

$$
\mathbb{E}\big[(y - \hat{f}(x))^2\big] = \underbrace{\big(\mathbb{E}[\hat{f}(x)] - f(x)\big)^2}_{\text{Bias}^2 \text{ (underfitting)}} + \underbrace{\mathbb{E}\big[(\hat{f}(x) - \mathbb{E}[\hat{f}(x)])^2\big]}_{\text{Variance (overfitting)}} + \underbrace{\sigma^2}_{\text{Irreducible Noise}}
$$

```mermaid
flowchart LR
    S["Simple Model\n(High Bias, Low Variance)\nUnderfits"] --> OPT["Sweet Spot\n(Balanced Generalization)"]
    OPT --> C["Complex Unregularized Model\n(Low Bias, High Variance)\nOverfits"]
    C -. "Double Descent\n(Overparameterized Deep Nets)" .-> DD["Interpolation Regime\nImplicit Regularization"]
```

## Core Generalization Concepts
- **Empirical Risk Minimization (ERM):** $\hat{R}(h) = \frac{1}{n}\sum_{i=1}^n \ell(h(x_i), y_i)$ approximates true risk $R(h) = \mathbb{E}[\ell(h(x), y)]$.
- **PAC Learning & VC Dimension:** For a hypothesis class with VC dimension $d_{\text{VC}}$ (e.g., linear hyperplanes in $\mathbb{R}^p$ have $d_{\text{VC}} = p + 1$), generalization gap shrinks at $O(\sqrt{(d_{\text{VC}}\log(n/d_{\text{VC}}) + \log(1/\delta)) / n})$.
- **No Free Lunch Theorem:** Averaged over *all* possible data distributions, no single learner dominates — inductive bias matched to the data structure is what makes ML work.
- **Double Descent:** Beyond the interpolation threshold (parameters $\gg n$), minimum-norm / SGD-regularized deep networks can see test error decrease a second time.
