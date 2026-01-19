# Track 07 — Unsupervised Learning, Clustering & Manifolds

```mermaid
flowchart TD
    U["Unsupervised Learning (No Labels y)"]
    U --> CL["Clustering\nK-Means++ • DBSCAN • Hierarchical • GMM (EM)"]
    U --> DR["Linear Dimensionality Reduction\nPCA (SVD) • NMF (Parts-Based)"]
    U --> NL["Non-Linear Manifolds\nKernel PCA • t-SNE (Perplexity + Student-t)"]
```

- **K-Means++** selects initial centroids with probability proportional to $D(x)^2$, guaranteeing $O(\log k)$-competitive clustering.
- **DBSCAN** discovers arbitrary non-convex clusters and labels sparse outliers `-1` without specifying $k$.
- **GMM via Expectation-Maximization (EM):** soft probabilistic clustering alternating **E-step** (posterior responsibilities $\gamma_{ik}$) and **M-step** (weighted means, variances, mixing weights $\pi_k$), monotonically increasing log-likelihood.
- **PCA via SVD:** centers $\mathbf{X}$ and projects onto top-$k$ right singular vectors $\mathbf{V}_k$, maximizing captured variance.
- **t-SNE (van der Maaten & Hinton, 2008):** matches Gaussian pairwise affinities $P_{ij}$ in high-D to heavy-tailed Student-t affinities $Q_{ij}$ in 2D by minimizing $D_{\text{KL}}(P \| Q)$, solving the crowding problem.

- Code: `src/ml_masterclass/unsupervised/`
