import pytest
from ml_masterclass.deep_learning.attention import luong_dot_attention, bahdanau_attention

def test_both_seq2seq_attention_weights_normalize():
    enc = [[1.,0.],[0.,1.]]
    identity = [[1.,0.],[0.,1.]]
    for context, weights in (luong_dot_attention([1.,0.],enc), bahdanau_attention([1.,0.],enc,identity,identity,[1.,0.])):
        assert sum(weights) == pytest.approx(1)
        assert len(context) == 2


def test_position_zero_and_causal_direction():
    from ml_masterclass.deep_learning.attention import causal_mask, sinusoidal_positional_encoding
    assert sinusoidal_positional_encoding(2,4)[0] == [0.,1.,0.,1.]
    mask = causal_mask(3)
    assert mask[0][1] < 0 and mask[2] == [0.,0.,0.]


def test_multihead_shapes_and_fully_masked_rows():
    from ml_masterclass.deep_learning.attention import scaled_dot_product_attention
    from ml_masterclass.deep_learning.transformer import MultiHeadAttention
    x = [[1.,0.],[0.,1.]]
    output, weights = scaled_dot_product_attention(x,x,x,[[0.,float("-inf")],[float("-inf")]*2])
    assert output == [[1.,0.],[0.,0.]]
    assert weights[1] == [0.,0.]
    assert len(MultiHeadAttention(2,2).forward(x,x,x)) == 2
