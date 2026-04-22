"""Tests for Track 11: RNN/BPTT, LSTM, GRU, Bahdanau/Luong Attention, PE & Pre-LN Transformers."""

from __future__ import annotations

import math

from ml_masterclass.deep_learning.attention import (
    bahdanau_attention,
    causal_mask,
    luong_dot_attention,
    scaled_dot_product_attention,
    sinusoidal_positional_encoding,
)
from ml_masterclass.deep_learning.rnn_lstm import GRUCell, LSTMCell, VanillaRNNCell
from ml_masterclass.deep_learning.transformer import (
    MultiHeadAttention,
    PreLNTransformerDecoderBlock,
    PreLNTransformerEncoderBlock,
)


def test_rnn_bptt_lstm_and_gru() -> None:
    rnn = VanillaRNNCell(input_dim=3, hidden_dim=4, seed=1)
    xs = [[1.0, 0.0, -1.0], [0.5, 0.5, 0.0], [-0.2, 0.8, 0.3]]
    states = rnn.forward_sequence(xs)
    assert len(states) == 3 and len(states[0]) == 4

    grad_hs = [[0.0] * 4, [0.0] * 4, [1.0, 1.0, 1.0, 1.0]]
    dw_xh, dw_hh, db_h = rnn.bptt(xs, states, grad_hs)

    # Verify BPTT gradient for b_h[0] against finite differences!
    eps = 1e-5
    orig = rnn.b_h[0]
    rnn.b_h[0] = orig + eps
    lp = sum(rnn.forward_sequence(xs)[-1])
    rnn.b_h[0] = orig - eps
    lm = sum(rnn.forward_sequence(xs)[-1])
    rnn.b_h[0] = orig
    assert math.isclose(db_h[0], (lp - lm) / (2 * eps), abs_tol=1e-5)
    assert len(dw_xh) == 4 and len(dw_hh) == 4

    lstm = LSTMCell(input_dim=3, hidden_dim=4)
    h, c = lstm.step([1.0, 0.0, 0.5], [0.0] * 4, [0.0] * 4)
    assert len(h) == 4 and len(c) == 4

    gru = GRUCell(input_dim=3, hidden_dim=4)
    hg = gru.step([1.0, 0.0, 0.5], [0.0] * 4)
    assert len(hg) == 4


def test_attention_causal_mask_and_pre_ln_transformers() -> None:
    enc = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    ctx_l, w_l = luong_dot_attention([1.0, 0.0], enc)
    assert math.isclose(sum(w_l), 1.0, abs_tol=1e-9) and len(ctx_l) == 2

    ctx_b, w_b = bahdanau_attention([1.0, 0.0], enc, [[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]], [0.5, 0.5])
    assert math.isclose(sum(w_b), 1.0, abs_tol=1e-9) and len(ctx_b) == 2

    pe = sinusoidal_positional_encoding(seq_len=5, d_model=8)
    assert len(pe) == 5 and len(pe[0]) == 8

    # Causal mask guarantees position 0 assigns ~0 weight to future tokens 1 and 2
    qkv = [[1.0, 0.0, 0.5, 0.2], [0.0, 1.0, 0.2, 0.5], [0.5, 0.5, 1.0, 0.0]]
    _, weights = scaled_dot_product_attention(qkv, qkv, qkv, mask=causal_mask(3))
    assert math.isclose(weights[0][0], 1.0, abs_tol=1e-6)
    assert weights[0][1] < 1e-6 and weights[0][2] < 1e-6

    mha = MultiHeadAttention(d_model=8, n_heads=2)
    seq = [[0.1 * (t + c) for c in range(8)] for t in range(4)]
    assert len(mha.forward(seq, seq, seq)) == 4

    enc_block = PreLNTransformerEncoderBlock(d_model=8, n_heads=2, d_ff=16)
    enc_out = enc_block.forward(seq)
    assert len(enc_out) == 4 and len(enc_out[0]) == 8

    dec_block = PreLNTransformerDecoderBlock(d_model=8, n_heads=2, d_ff=16)
    dec_out = dec_block.forward(seq[:3], enc_out)
    assert len(dec_out) == 3 and len(dec_out[0]) == 8
