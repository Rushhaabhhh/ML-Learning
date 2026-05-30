# ML-Learning — Complete Deep Machine Learning Masterclass

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![Dependencies](https://img.shields.io/badge/runtime%20dependencies-zero%20(pure%20Python%20from%20scratch)-brightgreen)
![Scope](https://img.shields.io/badge/scope-Pure%20ML%20%26%20Deep%20Learning-purple)
![License](https://img.shields.io/badge/license-MIT-green)

A comprehensive, end-to-end **Machine Learning & Deep Learning Masterclass** — combining first-principles mathematics, Mermaid visual architecture maps, curated textbooks & university lectures, seminal arXiv research papers, applied case-study notebooks, and a roadmap of from-scratch Python implementations and offline pytest checks.

---

## 14-Track Learning Architecture

```mermaid
flowchart TD
    M["Tracks 01-03: Mathematical Core\nLinear Algebra • Probability • Info Theory • Optimization"]
    M --> P["Track 04: Data & Evaluation\nPipelines • Stratified/TS CV • ROC/PR-AUC • Calibration"]
    P --> C1["Tracks 05-06: Supervised Classical ML\nOLS/Ridge/Lasso • Logistic/NB • SVM SMO • CART/RF/AdaBoost/GBDT/XGBoost"]
    P --> C2["Tracks 07-08: Unsupervised & Temporal ML\nK-Means++ • DBSCAN • GMM-EM • PCA/KPCA/NMF/t-SNE • ARIMA • Isolation Forest • HMM"]
    C1 --> DL["Track 09: Deep Learning Core\nReverse-Mode Autograd • Activations • Init • MLP • BatchNorm/LayerNorm/Dropout"]
    C2 --> DL
    DL --> CV["Track 10: Vision & CNNs\nConv2D Forward/Backward • Pooling • Depthwise • ResNet Skip Blocks"]
    DL --> SEQ["Track 11: Sequences & Transformers\nRNN/BPTT • LSTM/GRU • Bahdanau/Luong • Positional Encoding • Pre-LN Transformer"]
    DL --> GEN["Track 12: Generative, Bayesian & RL\nVAE ELBO • GAN/WGAN • DDPM • Gaussian Processes • Bandits • Q-Learning/SARSA"]
    CV --> SYS["Tracks 13-14: Interpretability, Drift & Systems\nPermutation Importance • Exact Shapley Values • PSI/KS Drift • ML System Design"]
    SEQ --> SYS
    GEN --> SYS
```

---

## Quick Start

```bash
# With pytest installed, run the available tests offline
python -m pytest -q
```

---

## Curriculum roadmap

Track links are added as the relevant lessons land.

| Track | Study Guide | From-Scratch Implementation | Key Concepts |
| --- | --- | --- | --- |
| **Atlas** | [`docs/resources.md`](docs/resources.md) & [`docs/papers.md`](docs/papers.md) | — | Textbooks, Stanford/MIT courses, YouTube lectures, 25+ seminal arXiv papers |
| **01** | [`docs/math/01-linear-algebra.md`](docs/math/01-linear-algebra.md), [`02-matrix-calculus.md`](docs/math/02-matrix-calculus.md) | `src/ml_masterclass/math_core/` | Vectors/Matrices, LU, QR, Power/Jacobi Eigen, SVD low-rank, Jacobians & Hessians |
| **02** | [`docs/math/03-probability-statistics.md`](docs/math/03-probability-statistics.md), [`04-information-theory.md`](docs/math/04-information-theory.md), [`05-statistical-learning-theory.md`](docs/math/05-statistical-learning-theory.md) | `src/ml_masterclass/math_core/` | PDF/CDF, MLE/MAP, Bootstrap & Hypothesis tests, Entropy/KL/JS/MI, Bias-Variance |
| **03** | [`docs/math/06-optimization.md`](docs/math/06-optimization.md) | `src/ml_masterclass/optimization/` | GD/SGD/Mini-Batch, Momentum/NAG, AdaGrad/RMSProp/Adam/AdamW, Schedulers, Newton & L-BFGS |
| **04** | [`docs/ml-systems/01-feature-engineering-pipelines.md`](docs/ml-systems/01-feature-engineering-pipelines.md) | `src/ml_masterclass/data_eval/` | Scalers, OneHot, Imputers, Pipeline, Stratified/TS CV, ROC/PR-AUC, ECE/Brier, Grid/Random Search |
| **05** | [`docs/classical-ml/01-linear-models-regularization.md`](docs/classical-ml/01-linear-models-regularization.md), [`02-svm-kernels.md`](docs/classical-ml/02-svm-kernels.md) | `src/ml_masterclass/classical/` | OLS (Normal/QR), Ridge/Lasso/ElasticNet, Logistic & Softmax, Naive Bayes, RBF Kernel SVM (SMO) |
| **06** | [`docs/classical-ml/03-trees-ensembles-boosting.md`](docs/classical-ml/03-trees-ensembles-boosting.md) | `src/ml_masterclass/classical/` | CART Classifier & Regressor, Bagging & Random Forest (OOB), AdaBoost, GBDT, XGBoost 2nd-order gain |
| **07** | [`docs/classical-ml/04-unsupervised-manifolds.md`](docs/classical-ml/04-unsupervised-manifolds.md) | `src/ml_masterclass/unsupervised/` | K-Means++ & Silhouette, DBSCAN, Hierarchical, GMM (EM), PCA/KPCA/NMF, t-SNE |
| **08** | [`docs/classical-ml/05-time-series-anomaly.md`](docs/classical-ml/05-time-series-anomaly.md) | `src/ml_masterclass/temporal/` | Decomposition, ACF/PACF, Holt-Winters, AR/MA/ARIMA, Isolation Forest, LOF, HMM Viterbi |
| **09** | [`docs/deep-learning/01-backprop-autograd.md`](docs/deep-learning/01-backprop-autograd.md) | `src/ml_masterclass/deep_learning/` | Scalar Reverse-Mode Autograd, Activations, Xavier/He Init, MLP, Dropout/BatchNorm/LayerNorm |
| **10** | [`docs/deep-learning/02-cnn-vision-architectures.md`](docs/deep-learning/02-cnn-vision-architectures.md) | `src/ml_masterclass/deep_learning/` | Conv2D forward/backward, Max/Avg/GlobalAvgPool, Depthwise Separable, ResNet Skip Block, Mini-CNN |
| **11** | [`docs/deep-learning/03-sequences-attention-transformers.md`](docs/deep-learning/03-sequences-attention-transformers.md) | `src/ml_masterclass/deep_learning/` | Vanilla RNN/BPTT, LSTM/GRU, Bahdanau/Luong Attention, Sinusoidal PE, Multi-Head Pre-LN Transformer |
| **12** | [`docs/deep-learning/04-generative-models.md`](docs/deep-learning/04-generative-models.md), [`05-reinforcement-learning.md`](docs/deep-learning/05-reinforcement-learning.md) | `src/ml_masterclass/probabilistic_rl/` | VAE ELBO, GAN/WGAN-GP, DDPM Noise Schedule, Bayesian Linear & GP, Bandits, Q-Learning & SARSA |
| **13-14** | [`docs/ml-systems/02-interpretability-drift.md`](docs/ml-systems/02-interpretability-drift.md), [`03-ml-system-design.md`](docs/ml-systems/03-ml-system-design.md), [`04-ml-interview-guide.md`](docs/ml-systems/04-ml-interview-guide.md) | `src/ml_masterclass/interpretability_ops/` | Permutation Importance, Exact Shapley Values, PSI & KS Drift, ML System Design, Case Studies |

---

## Preserved Interactive Notebooks & Research Papers
- [`Case Studies/`](Case%20Studies/) — Delhivery, Jamboree, Lending Club, NinjaCart (CNN), Ola Tree Models
- [`Classical ML/`](Classical%20ML/) — Linear/Logistic Regression & Time Series notebooks + docs
- [`Neural Networks/ANN/`](Neural%20Networks/ANN/) — Perceptron/MLP notes + original `Rosenblatt1958.pdf` & `backprop_old.pdf`
- [`Classes/`](Classes/) — ML coding interview practice notebook
