"""Attention mechanisms (Bahdanau, Luong, Scaled Dot-Product), Sinusoidal PE & Causal Masking."""

from __future__ import annotations

import math

from ml_masterclass.deep_learning.activations import softmax

from ml_masterclass.math_core.linalg import Matrix, Vector, dot, matvec

def bahdanau_attention(
    decoder_state: Vector,
    encoder_states: list[Vector],
    w_s: Matrix,
    w_h: Matrix,
    v_a: Vector,
) -> tuple[Vector, Vector]:
    """Bahdanau et al. (2014) additive alignment score: v_a^T tanh(W_s s + W_h h_j)."""
    ws_s = matvec(w_s, decoder_state)
    scores = []
    for h in encoder_states:
        wh_h = matvec(w_h, h)
        combined = [math.tanh(a + b) for a, b in zip(ws_s, wh_h)]
        scores.append(dot(v_a, combined))
    weights = softmax(scores)
    d = len(encoder_states[0])
    context = [sum(weights[t] * encoder_states[t][j] for t in range(len(encoder_states))) for j in range(d)]
    return context, weights

def luong_dot_attention(decoder_state: Vector, encoder_states: list[Vector]) -> tuple[Vector, Vector]:
    """Luong et al. (2015) multiplicative dot-product attention."""
    scores = [dot(decoder_state, h) for h in encoder_states]
    weights = softmax(scores)
    d = len(encoder_states[0])
    context = [sum(weights[t] * encoder_states[t][j] for t in range(len(encoder_states))) for j in range(d)]
    return context, weights


def sinusoidal_positional_encoding(seq_len: int, d_model: int) -> Matrix:
    """Vaswani et al. (2017) fixed sinusoidal positional encodings."""
    pe: Matrix = []
    for pos in range(seq_len):
        row = []
        for i in range(d_model):
            denom = 10000.0 ** ((2 * (i // 2)) / d_model)
            angle = pos / denom
            row.append(math.sin(angle) if i % 2 == 0 else math.cos(angle))
        pe.append(row)
    return pe

def causal_mask(seq_len: int) -> Matrix:
    """Upper-triangular mask (`-1e9` for future positions j > i, `0.0` for j <= i)."""
    return [[0.0 if j <= i else -1e9 for j in range(seq_len)] for i in range(seq_len)]
