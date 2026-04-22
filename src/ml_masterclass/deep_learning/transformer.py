"""Multi-Head Self-Attention and Pre-LN Transformer Encoder & Decoder blocks from scratch."""

from __future__ import annotations

import math
import random

from ml_masterclass.deep_learning.activations import gelu
from ml_masterclass.deep_learning.attention import causal_mask, scaled_dot_product_attention
from ml_masterclass.deep_learning.norm_dropout import LayerNorm
from ml_masterclass.math_core.linalg import Matrix, matmul


def _rand_proj(d_in: int, d_out: int, rng: random.Random) -> Matrix:
    scale = 1.0 / math.sqrt(d_in)
    return [[rng.gauss(0.0, scale) for _ in range(d_out)] for _ in range(d_in)]


class MultiHeadAttention:
    """Vaswani et al. (2017): Multi-Head Attention splitting d_model across n_heads."""

    def __init__(self, d_model: int, n_heads: int, seed: int = 42) -> None:
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        rng = random.Random(seed)
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.wq = _rand_proj(d_model, d_model, rng)
        self.wk = _rand_proj(d_model, d_model, rng)
        self.wv = _rand_proj(d_model, d_model, rng)
        self.wo = _rand_proj(d_model, d_model, rng)

    def forward(
        self, q_in: Matrix, k_in: Matrix, v_in: Matrix, mask: Matrix | None = None
    ) -> Matrix:
        q = matmul(q_in, self.wq)
        k = matmul(k_in, self.wk)
        v = matmul(v_in, self.wv)

        head_outputs: list[Matrix] = []
        for h in range(self.n_heads):
            lo, hi = h * self.d_head, (h + 1) * self.d_head
            qh = [row[lo:hi] for row in q]
            kh = [row[lo:hi] for row in k]
            vh = [row[lo:hi] for row in v]
            out_h, _ = scaled_dot_product_attention(qh, kh, vh, mask=mask)
            head_outputs.append(out_h)

        concat = [
            [val for h in range(self.n_heads) for val in head_outputs[h][t]]
            for t in range(len(q_in))
        ]
        return matmul(concat, self.wo)


class FeedForwardNetwork:
    def __init__(self, d_model: int, d_ff: int, seed: int = 42) -> None:
        rng = random.Random(seed)
        self.w1 = _rand_proj(d_model, d_ff, rng)
        self.w2 = _rand_proj(d_ff, d_model, rng)

    def forward(self, x: Matrix) -> Matrix:
        h = [[gelu(v) for v in row] for row in matmul(x, self.w1)]
        return matmul(h, self.w2)


class PreLNTransformerEncoderBlock:
    """Modern Pre-LN Transformer Encoder block: x = x + MHA(LN(x)); x = x + FFN(LN(x))."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, seed: int = 42) -> None:
        self.ln1 = LayerNorm(d_model)
        self.mha = MultiHeadAttention(d_model, n_heads, seed=seed)
        self.ln2 = LayerNorm(d_model)
        self.ffn = FeedForwardNetwork(d_model, d_ff, seed=seed + 1)

    def forward(self, x: Matrix) -> Matrix:
        norm1 = self.ln1.forward(x)
        attn = self.mha.forward(norm1, norm1, norm1)
        x1 = [[a + b for a, b in zip(rx, ra)] for rx, ra in zip(x, attn)]
        ff = self.ffn.forward(self.ln2.forward(x1))
        return [[a + b for a, b in zip(r1, rf)] for r1, rf in zip(x1, ff)]


class PreLNTransformerDecoderBlock:
    """Causal Self-Attention + Encoder-Decoder Cross-Attention + FFN with Pre-LN residuals."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, seed: int = 42) -> None:
        self.ln1 = LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, seed=seed)
        self.ln2 = LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, seed=seed + 1)
        self.ln3 = LayerNorm(d_model)
        self.ffn = FeedForwardNetwork(d_model, d_ff, seed=seed + 2)

    def forward(self, x: Matrix, encoder_out: Matrix) -> Matrix:
        mask = causal_mask(len(x))
        n1 = self.ln1.forward(x)
        sa = self.self_attn.forward(n1, n1, n1, mask=mask)
        x1 = [[a + b for a, b in zip(rx, rs)] for rx, rs in zip(x, sa)]

        ca = self.cross_attn.forward(self.ln2.forward(x1), encoder_out, encoder_out)
        x2 = [[a + b for a, b in zip(r1, rc)] for r1, rc in zip(x1, ca)]

        ff = self.ffn.forward(self.ln3.forward(x2))
        return [[a + b for a, b in zip(r2, rf)] for r2, rf in zip(x2, ff)]
