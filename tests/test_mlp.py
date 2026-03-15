import pytest
from ml_masterclass.deep_learning.autograd import Value
from ml_masterclass.deep_learning.mlp import MLP, cross_entropy_loss, mse_loss, train_classifier

def test_stable_losses_and_training():
    assert cross_entropy_loss([Value(1000.),Value(1000.)],0).data == pytest.approx(.693147)
    assert mse_loss([Value(2.)],[1.]).data == 1
    model = MLP(1,[2],out_act="linear",seed=3)
    history = train_classifier(model,[[-2.],[-1.],[1.],[2.]],[0,0,1,1])
    assert history[-1] < history[0]
