import pytest
from ml_masterclass.deep_learning.autograd import Value
from ml_masterclass.deep_learning.mlp import MLP, train_classifier
from ml_masterclass.math_core.calculus import numerical_gradient

def test_scalar_backprop_matches_finite_difference():
    a,b = Value(1.5),Value(-.8)
    out = ((a*b+a.tanh())**2 + (b*.5).exp())
    out.backward()
    def f(v):
        x,y = map(Value,v)
        return ((x*y+x.tanh())**2+(y*.5).exp()).data
    assert [a.grad,b.grad] == pytest.approx(numerical_gradient(f,[1.5,-.8]))

def test_two_layer_mlp_learns_xor():
    xs = [[0.,0.],[0.,1.],[1.,0.],[1.,1.]]
    ys = [0,1,1,0]
    net = MLP(2,[6,2],hidden_act="tanh",out_act="linear",seed=7)
    train_classifier(net,xs,ys,epochs=550,lr=.25)
    assert [max(range(2),key=lambda i: net(x)[i].data) for x in xs] == ys
