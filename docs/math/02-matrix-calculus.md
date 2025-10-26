# Track 01 — Matrix Calculus, Jacobians & Hessians

Training any parametric ML model means computing gradients $\nabla_\theta \mathcal{L}(\theta)$ through compositions of vector/matrix operations.

## Core Objects
- **Gradient** $\nabla f(\mathbf{x}) \in \mathbb{R}^d$ for $f: \mathbb{R}^d \to \mathbb{R}$: points in the direction of steepest ascent.
- **Jacobian** $\mathbf{J}_f(\mathbf{x}) \in \mathbb{R}^{m \times d}$ for $f: \mathbb{R}^d \to \mathbb{R}^m$: $J_{ij} = \frac{\partial f_i}{\partial x_j}$.
- **Hessian** $\mathbf{H}_f(\mathbf{x}) \in \mathbb{R}^{d \times d}$: $H_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}$. Positive semi-definite ($\mathbf{H} \succeq 0$) everywhere $\iff$ $f$ is convex!

## Essential Matrix Derivative Identities
- $\nabla_{\mathbf{x}}(\mathbf{a}^\top \mathbf{x}) = \mathbf{a}$
- $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ (equals $2\mathbf{A}\mathbf{x}$ when $\mathbf{A}$ is symmetric)
- **Linear Layer** $\mathbf{y} = \mathbf{W}\mathbf{x} + \mathbf{b}$ with upstream gradient $\bar{\mathbf{y}} = \frac{\partial \mathcal{L}}{\partial \mathbf{y}}$:
  $$
  \frac{\partial \mathcal{L}}{\partial \mathbf{W}} = \bar{\mathbf{y}} \mathbf{x}^\top, \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{b}} = \bar{\mathbf{y}}, \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{x}} = \mathbf{W}^\top \bar{\mathbf{y}}
  $$

## Numerical Gradient Checking (Central Differences)
Always validate hand-derived or autograd gradients against central differences ($O(\varepsilon^2)$ error):
$$
\frac{\partial f}{\partial x_i} \approx \frac{f(\mathbf{x} + \varepsilon \mathbf{e}_i) - f(\mathbf{x} - \varepsilon \mathbf{e}_i)}{2\varepsilon}, \qquad \varepsilon \approx 10^{-5}
$$
- Code: `src/ml_masterclass/math_core/calculus.py`
