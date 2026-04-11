# Track 11 — Sequence Modeling: RNNs, LSTM/GRU, Attention & Transformers

```mermaid
flowchart LR
    RNN["Vanilla RNN\n(Vanishing Gradients\nover long T)"] --> LSTM["LSTM / GRU\n(Additive Cell Highway\nGated Memory)"]
    LSTM --> ATT["Seq2Seq + Attention\n(Bahdanau / Luong\nNo Bottleneck)"]
    ATT --> TR["Transformer (2017)\nPure Multi-Head Self-Attention\nO(1) Path Length + Parallel"]
```

## Scaled Dot-Product Attention (Vaswani et al., 2017)
$$
\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} + \mathbf{M}\right)\mathbf{V}
$$
- **Why divide by $\sqrt{d_k}$?** If entries of $\mathbf{q}, \mathbf{k}$ have variance 1, their dot product has variance $d_k$; dividing by $\sqrt{d_k}$ restores unit variance so `softmax` does not saturate into near-zero gradients.
- **Causal Mask $\mathbf{M}$:** sets future positions $j > i$ to $-\infty$ so decoder token $i$ only attends to $\le i$.
- **Pre-LN vs Post-LN:** Modern Transformers apply `LayerNorm` *before* attention/FFN sub-layers (`x = x + Sublayer(LN(x))`), enabling stable training without fragile warmup tuning.

- Code: `src/ml_masterclass/deep_learning/rnn_lstm.py`, `attention.py`, `transformer.py`
