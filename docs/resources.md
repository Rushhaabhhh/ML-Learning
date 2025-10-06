# Machine Learning & Deep Learning Master Resource Atlas

Curated, authoritative free textbooks, university courses, and visual YouTube lecture series covering pure Machine Learning and Deep Learning from linear algebra to modern architectures.

---

## 1. Free Gold-Standard Textbooks

| Textbook | Authors | Level | Link |
| --- | --- | --- | --- |
| **Mathematics for Machine Learning** | Deisenroth, Faisal, Ong | Math Core | https://mml-book.github.io/ |
| **An Introduction to Statistical Learning (ISLP)** | James, Witten, Hastie, Tibshirani | Beginner → Intermediate | https://www.statlearning.com/ |
| **The Elements of Statistical Learning (ESL)** | Hastie, Tibshirani, Friedman | Intermediate → Advanced | https://hastie.su.domains/ElemStatLearn/ |
| **Convex Optimization** | Boyd & Vandenberghe | Math / Optimization | https://web.stanford.edu/~boyd/cvxbook/ |
| **Deep Learning** | Goodfellow, Bengio, Courville | Deep Learning Core | https://www.deeplearningbook.org/ |
| **Understanding Deep Learning** | Simon J.D. Prince | Modern Deep Learning | https://udlbook.github.io/udlbook/ |
| **Dive into Deep Learning (`d2l.ai`)** | Zhang, Lipton, Li, Smola | Interactive Code + Theory | https://d2l.ai/ |
| **Probabilistic Machine Learning (Book 1 & 2)** | Kevin P. Murphy | Advanced / Research | https://probml.github.io/pml-book/ |
| **Reinforcement Learning: An Introduction (2nd Ed.)** | Sutton & Barto | RL Gold Standard | http://incompleteideas.net/book/the-book-2nd.html |
| **Forecasting: Principles and Practice (FPP3)** | Hyndman & Athanasopoulos | Time Series | https://otexts.com/fpp3/ |

---

## 2. University Courses

| Course | Institution | Focus | Link |
| --- | --- | --- | --- |
| **MIT 18.06 — Linear Algebra** | MIT OCW (Gilbert Strang) | SVD, Eigenvalues, Orthogonality, Least Squares | https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/ |
| **Stanford CS229 — Machine Learning** | Stanford (Andrew Ng) | GLMs, SVMs, EM, Learning Theory, RL | https://cs229.stanford.edu/ |
| **Stanford CS231n — Deep Learning for Vision** | Stanford | Backprop, CNNs, ResNet, Detection, Generative | https://cs231n.stanford.edu/ |
| **Stanford CS224n — NLP with Deep Learning** | Stanford | Word Vectors, RNN/LSTM, Attention, Transformers | https://web.stanford.edu/class/cs224n/ |
| **CMU 10-701 — Introduction to Machine Learning** | CMU | Statistical ML, Graphical Models, Kernels | https://www.cs.cmu.edu/~mgormley/courses/10701/ |

---

## 3. Top YouTube Channels for Pure ML & Deep Learning

| Channel | Best For | Link |
| --- | --- | --- |
| **3Blue1Brown** | Geometric intuition for Linear Algebra, Calculus, Backprop, Attention & Transformers | https://www.youtube.com/@3blue1brown |
| **StatQuest with Josh Starmer** | Step-by-step visual explanations of Trees, XGBoost, SVMs, PCA, ROC-AUC, t-SNE, Backprop | https://www.youtube.com/@statquest |
| **Andrej Karpathy** | *Neural Networks: Zero to Hero* — autograd (`micrograd`), backprop, BatchNorm, Transformers from scratch | https://www.youtube.com/@AndrejKarpathy |
| **Umar Jamil** | Line-by-line paper-to-code derivations of Transformers, ViT, VAE, DDPM, RoPE | https://www.youtube.com/@umarjamilai |
| **Yannic Kilcher** | Deep analytical breakdowns of seminal ML & Deep Learning papers | https://www.youtube.com/@YannicKilcher |
| **Welch Labs** | High-production visual deep dives into backprop, optimization, and attention geometry | https://www.youtube.com/@WelchLabsVideo |
| **MIT OpenCourseWare** | Full Gilbert Strang 18.06 & 18.065 (Matrix Methods in Data Analysis & ML) playlists | https://www.youtube.com/@mitocw |

---

## 4. Production Python ML Ecosystem Map

This repository implements algorithms from scratch in pure Python so you master the math and run `pytest` completely offline. For real-world datasets and GPU training, map each track to its standard ecosystem library:

| Track / Domain | Industry-Standard Python Libraries |
| --- | --- |
| **Numerical Arrays & Linear Algebra** | `numpy`, `scipy`, `jax` |
| **Tabular Classical ML & Pipelines** | `scikit-learn`, `pandas`, `polars` |
| **Gradient Boosted Trees** | `xgboost`, `lightgbm`, `catboost` |
| **Time Series & Econometrics** | `statsmodels`, `sktime`, `prophet` |
| **Deep Learning & Autograd** | `torch` (PyTorch), `jax` + `flax` / `equinox` |
| **Bayesian & Probabilistic Modeling** | `pymc`, `numpyro`, `gpytorch` |
| **Reinforcement Learning** | `gymnasium`, `stable-baselines3` |
| **Interpretability & Drift Monitoring** | `shap`, `evidently`, `mlflow` |
