# Track 05 — Support Vector Machines, Duality & The Kernel Trick

## Maximum-Margin Primal & Wolfe Dual

For labels $y_i \in \{-1, +1\}$, soft-margin SVM maximizes geometric margin $\frac{2}{\|\mathbf{w}\|_2}$ while allowing slack $\xi_i \ge 0$:

$$
\min_{\mathbf{w}, b, \xi}\; \frac{1}{2}\|\mathbf{w}\|_2^2 + C \sum_{i=1}^{n} \xi_i \quad \text{s.t.}\quad y_i(\mathbf{w}^\top \mathbf{x}_i + b) \ge 1 - \xi_i,\; \xi_i \ge 0
$$

Forming the Lagrangian yields the **Dual Problem**, which depends ONLY on pairwise inner products $\langle \mathbf{x}_i, \mathbf{x}_j \rangle$:

$$
\max_{\alpha}\; \sum_{i=1}^{n}\alpha_i - \frac{1}{2}\sum_{i,j}\alpha_i \alpha_j y_i y_j K(\mathbf{x}_i, \mathbf{x}_j) \quad \text{s.t.}\quad 0 \le \alpha_i \le C,\; \sum_i \alpha_i y_i = 0
$$

- **Support Vectors:** Only training points with $\alpha_i > 0$ affect the decision boundary (by KKT complementary slackness).
- **Kernel Trick:** Replace $\langle \mathbf{x}_i, \mathbf{x}_j \rangle$ with any positive semi-definite Mercer kernel — e.g., **RBF Kernel** $K(\mathbf{x}, \mathbf{z}) = \exp(-\gamma \|\mathbf{x} - \mathbf{z}\|_2^2)$ — implicitly mapping inputs into an infinite-dimensional feature space!

- Paper: Cortes & Vapnik (1995), *Support-Vector Networks*
- Code: `src/ml_masterclass/classical/svm.py` (Simplified SMO dual solver)
