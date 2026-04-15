"""Sequence cells from scratch: Vanilla RNN (+ BPTT), LSTM (4 gates), and GRU (2 gates)."""

from __future__ import annotations

import math

import random

from ml_masterclass.deep_learning.activations import sigmoid

from ml_masterclass.math_core.linalg import Matrix, Vector, dot, matvec, outer, zeros

def _init_mat(rows: int, cols: int, rng: random.Random) -> Matrix:
    scale = 1.0 / math.sqrt(max(1, cols))
    return [[rng.gauss(0.0, scale) for _ in range(cols)] for _ in range(rows)]

class VanillaRNNCell:
    """h_t = tanh(W_xh x_t + W_hh h_{t-1} + b_h) with exact Backpropagation Through Time (BPTT)."""

    def __init__(self, input_dim: int, hidden_dim: int, seed: int = 42) -> None:
        rng = random.Random(seed)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.w_xh = _init_mat(hidden_dim, input_dim, rng)
        self.w_hh = _init_mat(hidden_dim, hidden_dim, rng)
        self.b_h = [0.0] * hidden_dim

    def forward_sequence(self, xs: list[Vector], h0: Vector | None = None) -> list[Vector]:
        h = list(h0) if h0 is not None else [0.0] * self.hidden_dim
        states: list[Vector] = []
        for x in xs:
            pre = [
                dot(self.w_xh[i], x) + dot(self.w_hh[i], h) + self.b_h[i]
                for i in range(self.hidden_dim)
            ]
            h = [math.tanh(v) for v in pre]
            states.append(h)
        return states

    def bptt(self, xs: list[Vector], states: list[Vector], grad_hs: list[Vector], h0: Vector | None = None) -> tuple[Matrix, Matrix, Vector]:
        """Exact Backpropagation Through Time returning `(dW_xh, dW_hh, db_h)`."""
        dw_xh = zeros(self.hidden_dim, self.input_dim)
        dw_hh = zeros(self.hidden_dim, self.hidden_dim)
        db_h = [0.0] * self.hidden_dim
        dh_next = [0.0] * self.hidden_dim

        for t in reversed(range(len(xs))):
            dh = [grad_hs[t][i] + dh_next[i] for i in range(self.hidden_dim)]
            dtanh = [dh[i] * (1.0 - states[t][i] ** 2) for i in range(self.hidden_dim)]
            h_prev = states[t - 1] if t > 0 else (h0 if h0 is not None else [0.0] * self.hidden_dim)

            ox = outer(dtanh, xs[t])
            oh = outer(dtanh, h_prev)
            for i in range(self.hidden_dim):
                db_h[i] += dtanh[i]
                for j in range(self.input_dim):
                    dw_xh[i][j] += ox[i][j]
                for j in range(self.hidden_dim):
                    dw_hh[i][j] += oh[i][j]

            dh_next = [sum(self.w_hh[r][c] * dtanh[r] for r in range(self.hidden_dim)) for c in range(self.hidden_dim)]
        return dw_xh, dw_hh, db_h


class LSTMCell:
    """Hochreiter & Schmidhuber (1997): Forget, Input, Candidate, Output gates + additive cell state."""

    def __init__(self, input_dim: int, hidden_dim: int, seed: int = 42) -> None:
        rng = random.Random(seed)
        concat_dim = input_dim + hidden_dim
        self.hidden_dim = hidden_dim
        self.wf = _init_mat(hidden_dim, concat_dim, rng)
        self.wi = _init_mat(hidden_dim, concat_dim, rng)
        self.wg = _init_mat(hidden_dim, concat_dim, rng)
        self.wo = _init_mat(hidden_dim, concat_dim, rng)
        # Positive forget-gate bias (+1.0) helps preserve long-range memory at init!
        self.bf = [1.0] * hidden_dim
        self.bi = [0.0] * hidden_dim
        self.bg = [0.0] * hidden_dim
        self.bo = [0.0] * hidden_dim

    def step(self, x: Vector, h_prev: Vector, c_prev: Vector) -> tuple[Vector, Vector]:
        z = list(h_prev) + list(x)
        f = [sigmoid(v + b) for v, b in zip(matvec(self.wf, z), self.bf)]
        i = [sigmoid(v + b) for v, b in zip(matvec(self.wi, z), self.bi)]
        g = [math.tanh(v + b) for v, b in zip(matvec(self.wg, z), self.bg)]
        o = [sigmoid(v + b) for v, b in zip(matvec(self.wo, z), self.bo)]
        c = [f[k] * c_prev[k] + i[k] * g[k] for k in range(self.hidden_dim)]
        h = [o[k] * math.tanh(c[k]) for k in range(self.hidden_dim)]
        return h, c

class GRUCell:
    """Cho et al. (2014): Update (z) and Reset (r) gated recurrent unit."""

    def __init__(self, input_dim: int, hidden_dim: int, seed: int = 42) -> None:
        rng = random.Random(seed)
        concat_dim = input_dim + hidden_dim
        self.hidden_dim = hidden_dim
        self.wz = _init_mat(hidden_dim, concat_dim, rng)
        self.wr = _init_mat(hidden_dim, concat_dim, rng)
        self.wh = _init_mat(hidden_dim, concat_dim, rng)

    def step(self, x: Vector, h_prev: Vector) -> Vector:
        z_in = list(h_prev) + list(x)
        z = [sigmoid(v) for v in matvec(self.wz, z_in)]
        r = [sigmoid(v) for v in matvec(self.wr, z_in)]
        r_h = [r[k] * h_prev[k] for k in range(self.hidden_dim)]
        h_tilde = [math.tanh(v) for v in matvec(self.wh, r_h + list(x))]
        return [(1.0 - z[k]) * h_prev[k] + z[k] * h_tilde[k] for k in range(self.hidden_dim)]
