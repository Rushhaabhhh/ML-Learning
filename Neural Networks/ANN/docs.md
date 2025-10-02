# Artificial Neural Networks (Perceptron, Loss Functions & MLP)

Deep Learning is a subfield of Machine Learning built on multi-layered neural networks that learn hierarchical **representations** directly from raw data rather than relying solely on hand-crafted features.

| Aspect | Classical Machine Learning | Deep Learning |
| --- | --- | --- |
| **Data Regime** | Strong on small-to-medium tabular data | Shines on large unstructured data (images, audio, text) |
| **Feature Engineering** | Manual domain-driven feature design | Automatic hierarchical representation learning |
| **Compute Profile** | CPU-friendly, fast iteration | Matrix-heavy (GPU/TPU accelerated at scale) |
| **Interpretability** | High (linear weights, decision rules, SHAP) | Lower out of the box; requires attribution/probing |

---

## Brief History of Neural Networks

- **1943** — McCulloch & Pitts propose the first mathematical threshold neuron.
- **1958** — Frank Rosenblatt introduces the **Perceptron** ([Local PDF: Rosenblatt1958.pdf](Research%20Papers/Rosenblatt1958.pdf)).
- **1969** — Minsky & Papert prove single-layer Perceptrons cannot solve non-linearly separable problems like **XOR**.
- **1986** — Rumelhart, Hinton & Williams popularize **Backpropagation** for multi-layer networks ([Local PDF: backprop_old.pdf](Research%20Papers/backprop_old.pdf)).
- **1990s–2000s** — Kernel SVMs, Random Forests, and Gradient Boosting dominate tabular ML.
- **2012** — **AlexNet** wins ImageNet by a wide margin using GPUs, ReLU, and Dropout.
- **2015–2017** — **ResNet** solves deep degradation via skip connections; **Transformers** replace recurrence with self-attention.

---

## The Perceptron

```mermaid
flowchart LR
    X1["x₁"] -- "w₁" --> SUM["Σ wᵢxᵢ + b"]
    X2["x₂"] -- "w₂" --> SUM
    XN["xₙ"] -- "wₙ" --> SUM
    B["1 (bias)"] -- "b" --> SUM
    SUM --> ACT["Step / Activation f(z)"]
    ACT --> Y["ŷ"]
```

### Mathematical Formulation

$$
z = \mathbf{w}^\top \mathbf{x} + b = \sum_{i=1}^{d} w_i x_i + b, \qquad \hat{y} = f(z) = \begin{cases} 1 & \text{if } z > 0 \\ 0 & \text{otherwise} \end{cases}
$$

### Perceptron Update Rule
For each sample $(\mathbf{x}, y)$ with learning rate $\eta > 0$:

$$
\mathbf{w} \leftarrow \mathbf{w} + \eta (y - \hat{y}) \mathbf{x}, \qquad b \leftarrow b + \eta (y - \hat{y})
$$

- **Convergence Guarantee (Novikoff's Theorem):** If the dataset is linearly separable with margin $\gamma > 0$, the Perceptron converges in at most $(R / \gamma)^2$ mistakes.
- **Limitation:** Linear decision boundary only — fails on XOR, motivating hidden layers.

---

## Core Classification Loss Functions

### 1. Perceptron Loss ($y \in \{-1, +1\}$)
$$
L = \frac{1}{N} \sum_{i=1}^{N} \max\big(0,\; -y_i (\mathbf{w}^\top \mathbf{x}_i + b)\big)
$$
Penalizes misclassified points linearly; zero margin and non-smooth at 0.

### 2. Hinge Loss (Support Vector Machines, $y \in \{-1, +1\}$)
$$
L = \frac{1}{N} \sum_{i=1}^{N} \max\big(0,\; 1 - y_i (\mathbf{w}^\top \mathbf{x}_i + b)\big)
$$
Enforces both correctness **and** a unit safety margin ($y_i z_i \ge 1$).

### 3. Binary Cross-Entropy (Log Loss, $y \in \{0, 1\}$)
$$
L(y, \hat{y}) = -\Big[ y \log(\hat{y}) + (1 - y)\log(1 - \hat{y}) \Big], \qquad \hat{y} = \sigma(z) = \frac{1}{1 + e^{-z}}
$$
Smooth, strictly convex in linear logits, and equivalent to Maximum Likelihood Estimation under a Bernoulli model.

### 4. Categorical Cross-Entropy (Multi-Class Softmax)
$$
\hat{y}_{i,c} = \frac{e^{z_{i,c}}}{\sum_{k=1}^{C} e^{z_{i,k}}}, \qquad L = -\frac{1}{N} \sum_{i=1}^{N} \sum_{c=1}^{C} y_{i,c} \log(\hat{y}_{i,c})
$$

| Loss | Margin? | Probabilistic? | Primary Use |
| --- | :---: | :---: | --- |
| Perceptron | No | No | Historical / linear separability |
| Hinge | Yes | No | Maximum-margin SVMs |
| Binary Cross-Entropy | Soft | Yes | Binary Logistic Regression & NNs |
| Categorical Cross-Entropy | Soft | Yes | Multi-class Neural Networks |

---

## Multi-Layer Perceptron (MLP)

```mermaid
flowchart LR
    IN["Input Layer\n(d features)"] --> H1["Hidden Layer 1\nz⁽¹⁾ = W⁽¹⁾x + b⁽¹⁾\na⁽¹⁾ = ReLU(z⁽¹⁾)"]
    H1 --> H2["Hidden Layer 2\nz⁽²⁾ = W⁽²⁾a⁽¹⁾ + b⁽²⁾\na⁽²⁾ = ReLU(z⁽²⁾)"]
    H2 --> OUT["Output Layer\nŷ = Softmax(W⁽³⁾a⁽²⁾ + b⁽³⁾)"]
```

### Parameter Count
For a network with layer widths $n_0, n_1, \dots, n_L$:

$$
\text{Total Parameters} = \sum_{l=1}^{L} \big(n_{l-1} \cdot n_l + n_l\big)
$$

- Interactive visualizer: [TensorFlow Playground](https://playground.tensorflow.org/)
- See full from-scratch Autograd & MLP implementation in `src/ml_masterclass/deep_learning/`.
