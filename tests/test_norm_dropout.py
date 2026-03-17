import pytest
from ml_masterclass.deep_learning.norm_dropout import InvertedDropout, BatchNorm1D, LayerNorm

def test_inference_dropout_and_training_normalization():
    assert InvertedDropout(p=.5).forward([1.,2.], training=False) == [1.,2.]
    x = [[1.,10.],[3.,20.],[5.,30.]]
    result = BatchNorm1D(2).forward(x,training=True)
    assert sum(row[0] for row in result) == pytest.approx(0)
    assert sum(LayerNorm(2).forward_vec(x[0])) == pytest.approx(0)
