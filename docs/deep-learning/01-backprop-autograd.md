# Track 09 — Backpropagation, Autograd, Normalization & Regularization

```mermaid
flowchart LR
    X["x, w, b\n(Leaf Values)"] --> MUL["z = w * x + b"]
    MUL --> ACT["a = tanh(z)"]
    ACT --> LOSS["L = (a - y)²"]
    LOSS -. "dL/da" .-> ACT
    ACT -. "dL/dz = dL/da · (1 - a²)" .-> MUL
    MUL -. "dL/dw = dL/dz · x" .-> X
```

## Reverse-Mode Autodiff (Why Deep Learning Uses It)
For a scalar loss $L: \mathbb{R}^P \to \mathbb{R}$ with millions of parameters $P$, forward-mode autodiff needs $P$ passes, while **reverse-mode backpropagation computes all $P$ partial derivatives in ONE backward pass** by traversing the DAG in reverse topological order!

## Initialization & Normalization
- **Xavier / Glorot (2010):** $\text{Var}(W) = \frac{2}{n_{\text{in}} + n_{\text{out}}}$ (preserves variance for `tanh`/`sigmoid`).
- **Kaiming / He (2015):** $\text{Var}(W) = \frac{2}{n_{\text{in}}}$ (compensates for `ReLU` zeroing half of activations).
- **BatchNorm1D** normalizes across the mini-batch dimension (tracks running stats for eval); **LayerNorm** normalizes across the feature dimension per sample (batch-size independent — standard in Transformers).
- **Inverted Dropout** scales active activations by $\frac{1}{1 - p}$ during training so test-time inference requires zero rescaling.

- Code: `src/ml_masterclass/deep_learning/` (`autograd.py`, `activations.py`, `init.py`, `mlp.py`, `norm_dropout.py`)


## Gradient checks and diagnostics

Compare an analytic gradient to a centered finite difference on a
small model before training. During training, log gradient norms by
layer across many steps. Persistently tiny early-layer norms can
signal vanishing gradients, while rapidly growing norms can indicate
exploding gradients. Inspect non-finite values separately and compare
against the scale of parameters and activations before changing the
model or applying gradient clipping.
