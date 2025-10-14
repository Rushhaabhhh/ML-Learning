# Seminal Machine Learning & Deep Learning Research Papers

A chronological, topic-organized reading list of the foundational papers behind every algorithm implemented in this repository.

---

## 1. Foundations & Classical Machine Learning

| Year | Paper | Authors | Core Contribution | Link |
| ---: | --- | --- | --- | --- |
| 1958 | *The Perceptron: A Probabilistic Model for Information Storage* | F. Rosenblatt | First trainable linear classifier | [Local PDF](../Neural%20Networks/ANN/Research%20Papers/Rosenblatt1958.pdf) |
| 1986 | *Learning Representations by Back-Propagating Errors* | Rumelhart, Hinton, Williams | Popularized reverse-mode backprop for MLPs | [Local PDF](../Neural%20Networks/ANN/Research%20Papers/backprop_old.pdf) |
| 1995 | *Support-Vector Networks* | C. Cortes, V. Vapnik | Soft-margin SVM & kernel trick | https://link.springer.com/article/10.1007/BF00994018 |
| 1997 | *A Decision-Theoretic Generalization of On-Line Learning (AdaBoost)* | Y. Freund, R. Schapire | Exponential reweighting boosting | https://www.sciencedirect.com/science/article/pii/S002200009791504X |
| 2001 | *Random Forests* | L. Breiman | Bagging + feature subsampling + OOB error | https://link.springer.com/article/10.1023/A:1010933404324 |
| 2001 | *Greedy Function Approximation: A Gradient Boosting Machine* | J. H. Friedman | Stage-wise functional gradient descent | https://projecteuclid.org/journals/annals-of-statistics/volume-29/issue-5/Greedy-function-approximation-A-gradient-boosting-machine/10.1214/aos/1013203451.full |
| 2008 | *Visualizing Data using t-SNE* | L. van der Maaten, G. Hinton | Student-t low-dim manifold embedding | https://www.jmlr.org/papers/v9/vandermaaten08a.html |
| 2008 | *Isolation Forest* | F. T. Liu, K. M. Ting, Z.-H. Zhou | Path-length isolation anomaly detection | https://ieeexplore.ieee.org/document/4781136 |
| 2016 | *XGBoost: A Scalable Tree Boosting System* | T. Chen, C. Guestrin | 2nd-order Newton gain + sparsity-aware splits | https://arxiv.org/abs/1603.02754 |

---

## 2. Deep Learning Optimization, Initialization & Normalization

| Year | Paper | Authors | Core Contribution | Link |
| ---: | --- | --- | --- | --- |
| 2010 | *Understanding the Difficulty of Training Deep Feedforward Neural Networks* | X. Glorot, Y. Bengio | Xavier variance-preserving initialization | https://proceedings.mlr.press/v9/glorot10a.html |
| 2014 | *Dropout: A Simple Way to Prevent Neural Networks from Overfitting* | Srivastava et al. | Stochastic neuron masking regularization | https://jmlr.org/papers/v15/srivastava14a.html |
| 2014 | *Adam: A Method for Stochastic Optimization* | D. P. Kingma, J. Ba | Bias-corrected 1st + 2nd moment adaptive steps | https://arxiv.org/abs/1412.6980 |
| 2015 | *Delving Deep into Rectifiers (Kaiming Init)* | K. He et al. | He initialization for ReLU networks | https://arxiv.org/abs/1502.01852 |
| 2015 | *Batch Normalization: Accelerating Deep Network Training* | S. Ioffe, C. Szegedy | Mini-batch activation normalization | https://arxiv.org/abs/1502.03167 |
| 2016 | *Layer Normalization* | J. L. Ba, J. R. Kiros, G. E. Hinton | Per-sample feature norm (key for Transformers) | https://arxiv.org/abs/1607.06450 |
| 2017 | *Decoupled Weight Decay Regularization (AdamW)* | I. Loshchilov, F. Hutter | Separating L2 weight decay from Adam adaptive step | https://arxiv.org/abs/1711.05101 |

---

## 3. Vision (CNNs) & Sequence Architectures (RNNs → Transformers)

| Year | Paper | Authors | Core Contribution | Link |
| ---: | --- | --- | --- | --- |
| 1997 | *Long Short-Term Memory (LSTM)* | S. Hochreiter, J. Schmidhuber | Constant error carousel / gated memory cell | https://ieeexplore.ieee.org/document/6795963 |
| 1998 | *Gradient-Based Learning Applied to Document Recognition (LeNet-5)* | Y. LeCun et al. | First end-to-end convolutional network | https://ieeexplore.ieee.org/document/726791 |
| 2012 | *ImageNet Classification with Deep CNNs (AlexNet)* | Krizhevsky, Sutskever, Hinton | GPU deep CNN + ReLU + Dropout breakthrough | https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html |
| 2014 | *Learning Phrase Representations using RNN Encoder-Decoder (GRU)* | K. Cho et al. | Simplified 2-gate recurrent cell | https://arxiv.org/abs/1406.1078 |
| 2014 | *Neural Machine Translation by Jointly Learning to Align and Translate* | Bahdanau, Cho, Bengio | Additive cross-attention over encoder states | https://arxiv.org/abs/1409.0473 |
| 2015 | *Deep Residual Learning for Image Recognition (ResNet)* | K. He et al. | Identity skip connections solving degradation | https://arxiv.org/abs/1512.03385 |
| 2017 | *Attention Is All You Need* | Vaswani et al. | Scaled dot-product multi-head Transformer | https://arxiv.org/abs/1706.03762 |
| 2020 | *An Image is Worth 16x16 Words (Vision Transformer)* | Dosovitskiy et al. | Patch-tokenized pure Transformer for vision | https://arxiv.org/abs/2010.11929 |

---

## 4. Generative Modeling, Reinforcement Learning & Interpretability

| Year | Paper | Authors | Core Contribution | Link |
| ---: | --- | --- | --- | --- |
| 2013 | *Auto-Encoding Variational Bayes (VAE)* | D. P. Kingma, M. Welling | ELBO + reparameterization trick | https://arxiv.org/abs/1312.6114 |
| 2013 | *Playing Atari with Deep Reinforcement Learning (DQN)* | V. Mnih et al. | Replay buffer + target network Q-learning | https://arxiv.org/abs/1312.5602 |
| 2014 | *Generative Adversarial Nets (GAN)* | I. Goodfellow et al. | Minimax generator vs discriminator game | https://arxiv.org/abs/1406.2661 |
| 2017 | *Improved Training of Wasserstein GANs (WGAN-GP)* | Gulrajani et al. | Lipschitz gradient penalty stabilizing GANs | https://arxiv.org/abs/1704.00028 |
| 2017 | *A Unified Approach to Interpreting Model Predictions (SHAP)* | S. M. Lundberg, S.-I. Lee | Game-theoretic Shapley feature attributions | https://arxiv.org/abs/1705.07874 |
| 2020 | *Denoising Diffusion Probabilistic Models (DDPM)* | J. Ho, A. Jain, P. Abbeel | Variational score/noise-prediction diffusion | https://arxiv.org/abs/2006.11239 |
