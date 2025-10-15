# Track 01 — Linear Algebra for Machine Learning

Every dataset is a matrix $\mathbf{X} \in \mathbb{R}^{n \times d}$, every linear layer is a matrix transformation $\mathbf{y} = \mathbf{W}\mathbf{x} + \mathbf{b}$, and PCA/LSA/low-rank compression are all applications of **SVD**.

```mermaid
flowchart LR
    A["Matrix A (m×n)"] --> LU["LU Decomposition\nA = L U\n(Fast Linear Solves)"]
    A --> QR["QR Decomposition\nA = Q R\n(Numerically Stable OLS)"]
    A --> EIG["Symmetric Eigendecomp\nS = Q Λ Qᵀ\n(Covariance / PCA)"]
    A --> SVD["Singular Value Decomp\nA = U Σ Vᵀ\n(Low-Rank / Pseudoinverse)"]
```

## Key Geometric Intuitions
- **Dot Product** $\mathbf{u}^\top \mathbf{v} = \|\mathbf{u}\|_2 \|\mathbf{v}\|_2 \cos\theta$: measures alignment (basis of cosine similarity, linear classifiers, and attention scores).
- **Vector Norms:** $\|\mathbf{x}\|_1 = \sum |x_i|$ (sparse diamond ball → Lasso), $\|\mathbf{x}\|_2 = \sqrt{\sum x_i^2}$ (isotropic sphere → Ridge), $\|\mathbf{x}\|_\infty = \max |x_i|$.
- **Orthogonal Matrix** $\mathbf{Q}^\top \mathbf{Q} = \mathbf{I}$: pure rotation/reflection — preserves lengths and angles ($\|\mathbf{Q}\mathbf{x}\|_2 = \|\mathbf{x}\|_2$), condition number $\kappa(\mathbf{Q}) = 1$.
- **SVD** $\mathbf{A} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top$: **every** linear map is (1) rotate via $\mathbf{V}^\top$, (2) stretch axes by singular values $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$, (3) rotate via $\mathbf{U}$. Truncating to top-$k$ singular values gives the optimal rank-$k$ approximation in Frobenius norm (**Eckart–Young–Mirsky Theorem**).

## Study References
- [MIT 18.06 Linear Algebra (Gilbert Strang)](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/)
- [3Blue1Brown — Essence of Linear Algebra](https://www.youtube.com/@3blue1brown)
- [Mathematics for Machine Learning — Ch. 2–4](https://mml-book.github.io/)
- Code: `src/ml_masterclass/math_core/linalg.py`, `decompositions.py`, `eigen_svd.py`
