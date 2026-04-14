import pytest
from ml_masterclass.deep_learning.rnn_lstm import VanillaRNNCell

def test_bptt_accounts_for_nonzero_initial_state():
    rnn = VanillaRNNCell(1,1)
    h0, x = [.2], [[.5],[.7]]
    h = rnn.forward_sequence(x,h0)
    _, dw, _ = rnn.bptt(x,h,[[0.],[1.]],h0=h0)
    old = rnn.w_hh[0][0]
    eps = 1e-5
    rnn.w_hh[0][0] = old+eps
    pos = rnn.forward_sequence(x,h0)[-1][0]
    rnn.w_hh[0][0] = old-eps
    neg = rnn.forward_sequence(x,h0)[-1][0]
    assert dw[0][0] == pytest.approx((pos-neg)/(2*eps))
