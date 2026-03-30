"""Tests for Tracks 09-10: Reverse-Mode Autograd, MLP (XOR), Norm/Dropout, Conv2D & ResNet."""

from __future__ import annotations

import math

from ml_masterclass.deep_learning.activations import gelu, leaky_relu, relu, sigmoid, softmax, swish
from ml_masterclass.deep_learning.autograd import Value
from ml_masterclass.deep_learning.cnn import (
    avg_pool2d,
    conv2d_backward,
    conv2d_forward,
    depthwise_separable_conv2d,
    global_avg_pool2d,
    max_pool2d,
)
from ml_masterclass.deep_learning.init import kaiming_normal, xavier_normal, xavier_uniform
from ml_masterclass.deep_learning.mlp import MLP
from ml_masterclass.deep_learning.norm_dropout import BatchNorm1D, InvertedDropout, LayerNorm
from ml_masterclass.deep_learning.resnet import TinyPatternCNN, residual_block_autograd
from ml_masterclass.math_core.calculus import gradient_check


def test_autograd_matches_numerical_gradient_and_solves_xor() -> None:
    def f_scalar(v: list[float]) -> float:
        a, b = Value(v[0]), Value(v[1])
        return ((a * b + a.tanh()) ** 2.0 + (b * 0.5).exp()).data

    a, b = Value(1.5), Value(-0.8)
    out = (a * b + a.tanh()) ** 2.0 + (b * 0.5).exp()
    out.backward()
    assert gradient_check(f_scalar, [a.grad, b.grad], [1.5, -0.8]) < 1e-6

    # Train 2-4-1 MLP to solve non-linear XOR!
    mlp = MLP(2, [4, 1], hidden_act="tanh", out_act="linear", seed=7)
    xs = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    ys = [0.0, 1.0, 1.0, 0.0]

    for _ in range(250):
        mlp.zero_grad()
        loss = Value(0.0)
        for x, y in zip(xs, ys):
            pred = mlp(x)[0]
            loss = loss + (pred - y) ** 2.0
        loss = loss * 0.25
        loss.backward()
        for p in mlp.parameters():
            p.data -= 0.15 * p.grad

    preds = [1 if mlp(x)[0].data >= 0.5 else 0 for x in xs]
    assert preds == [0, 1, 1, 0]


def test_activations_init_dropout_and_normalization() -> None:
    assert relu(-2.0) == 0.0 and leaky_relu(-2.0, 0.1) == -0.2
    assert math.isclose(sigmoid(0.0), 0.5)
    assert gelu(2.0) > 1.9 and swish(2.0) > 1.7
    probs = softmax([1.0, 2.0, 3.0])
    assert math.isclose(sum(probs), 1.0, abs_tol=1e-9)

    assert len(xavier_uniform(4, 3)) == 3
    assert len(xavier_normal(4, 3)) == 3
    assert len(kaiming_normal(4, 3)) == 3

    drop = InvertedDropout(p=0.5, seed=1)
    assert drop.forward([1.0, 2.0, 3.0], training=False) == [1.0, 2.0, 3.0]

    bn = BatchNorm1D(2)
    normed = bn.forward([[1.0, 10.0], [3.0, 20.0], [5.0, 30.0]], training=True)
    mean_c0 = sum(r[0] for r in normed) / 3.0
    assert math.isclose(mean_c0, 0.0, abs_tol=1e-6)
    assert len(bn.forward([[2.0, 15.0]], training=False)) == 1

    ln = LayerNorm(3)
    ln_out = ln.forward_vec([1.0, 2.0, 3.0])
    assert math.isclose(sum(ln_out) / 3.0, 0.0, abs_tol=1e-6)


def test_conv2d_exact_backward_pooling_resnet_and_tiny_cnn() -> None:
    img = [[1.0, 2.0, 3.0, 0.0], [0.0, 1.0, 2.0, 3.0], [3.0, 0.0, 1.0, 2.0], [2.0, 3.0, 0.0, 1.0]]
    kern = [[1.0, 0.0], [0.0, -1.0]]
    out = conv2d_forward(img, kern, bias=0.5, stride=1, pad=0)
    assert len(out) == 3 and len(out[0]) == 3

    # Verify conv2d_backward against numerical finite differences!
    grad_out = [[1.0] * 3 for _ in range(3)]
    g_img, g_kern, g_bias = conv2d_backward(img, kern, grad_out)
    assert g_bias == 9.0
    eps = 1e-5
    kern_plus = [row[:] for row in kern]
    kern_plus[0][0] += eps
    kern_minus = [row[:] for row in kern]
    kern_minus[0][0] -= eps
    num_g00 = (
        sum(v for row in conv2d_forward(img, kern_plus, 0.5) for v in row)
        - sum(v for row in conv2d_forward(img, kern_minus, 0.5) for v in row)
    ) / (2 * eps)
    assert math.isclose(g_kern[0][0], num_g00, abs_tol=1e-5)
    assert len(g_img) == 4

    assert max_pool2d(img, size=2) == [[2.0, 3.0], [3.0, 2.0]]
    assert math.isclose(avg_pool2d([[1.0, 3.0], [5.0, 7.0]], size=2)[0][0], 4.0)
    assert math.isclose(global_avg_pool2d([[1.0, 3.0], [5.0, 7.0]]), 4.0)

    dw_out = depthwise_separable_conv2d([img, img], [kern, kern], [[0.5, 0.5]])
    assert len(dw_out) == 1

    # ResNet skip block preserves non-zero gradient to x even when residual branch weights are 0!
    x_vals = [Value(2.0), Value(3.0)]
    zero_w = [[Value(0.0), Value(0.0)], [Value(0.0), Value(0.0)]]
    y_vals = residual_block_autograd(x_vals, zero_w, zero_w)
    (y_vals[0] + y_vals[1]).backward()
    assert x_vals[0].grad == 1.0 and x_vals[1].grad == 1.0

    # End-to-end synthetic horizontal vs vertical bar pattern classifier
    horiz = [[0.0] * 4, [1.0] * 4, [0.0] * 4, [0.0] * 4]
    vert = [[0.0, 1.0, 0.0, 0.0] for _ in range(4)]
    cnn = TinyPatternCNN().fit([horiz, vert, horiz, vert], [0, 1, 0, 1])
    assert cnn.predict([horiz, vert]) == [0, 1]
