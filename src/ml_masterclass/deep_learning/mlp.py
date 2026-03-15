"""Modular Multi-Layer Perceptron (MLP) built directly on top of the scalar `Value` autograd engine."""

from __future__ import annotations

import math
import random

from ml_masterclass.deep_learning.autograd import Value


class Neuron:
    def __init__(self, n_in: int, activation: str = "tanh", rng: random.Random | None = None) -> None:
        r = rng or random.Random(42)
        scale = math.sqrt(2.0 / max(1, n_in)) if activation == "relu" else math.sqrt(1.0 / max(1, n_in))
        self.w = [Value(r.gauss(0.0, scale)) for _ in range(n_in)]
        self.b = Value(0.0)
        self.activation = activation

    def __call__(self, x: list[Value]) -> Value:
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        if self.activation == "tanh":
            return act.tanh()
        if self.activation == "relu":
            return act.relu()
        if self.activation == "sigmoid":
            return act.sigmoid()
        return act

    def parameters(self) -> list[Value]:
        return self.w + [self.b]


class Layer:
    def __init__(self, n_in: int, n_out: int, activation: str = "tanh", rng: random.Random | None = None) -> None:
        self.neurons = [Neuron(n_in, activation=activation, rng=rng) for _ in range(n_out)]

    def __call__(self, x: list[Value]) -> list[Value]:
        return [n(x) for n in self.neurons]

    def parameters(self) -> list[Value]:
        return [p for n in self.neurons for p in n.parameters()]


class MLP:
    def __init__(
        self,
        n_in: int,
        layer_sizes: list[int],
        hidden_act: str = "tanh",
        out_act: str = "linear",
        seed: int = 42,
    ) -> None:
        rng = random.Random(seed)
        dims = [n_in] + layer_sizes
        self.layers = [
            Layer(
                dims[i],
                dims[i + 1],
                activation=out_act if i == len(layer_sizes) - 1 else hidden_act,
                rng=rng,
            )
            for i in range(len(layer_sizes))
        ]

    def __call__(self, x: list[float]) -> list[Value]:
        curr = [Value(v) for v in x]
        for layer in self.layers:
            curr = layer(curr)
        return curr

    def parameters(self) -> list[Value]:
        return [p for layer in self.layers for p in layer.parameters()]

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = 0.0


def mse_loss(predictions, targets):
    if not targets or len(predictions) != len(targets):
        raise ValueError("expected aligned, nonempty targets")
    return sum(((p-y)**2 for p,y in zip(predictions, targets)), Value(0.0)) / len(targets)

def cross_entropy_loss(logits, label):
    if not 0 <= label < len(logits):
        raise ValueError("class label is outside the logits")
    offset = max(v.data for v in logits)
    normalizer = sum(((v-offset).exp() for v in logits), Value(0.0)).log()
    return normalizer - (logits[label]-offset)

def train_classifier(model, inputs, labels, epochs=100, lr=0.1):
    if not labels or len(inputs) != len(labels):
        raise ValueError("expected aligned, nonempty training data")
    history = []
    for _ in range(epochs):
        model.zero_grad()
        loss = sum((cross_entropy_loss(model(x), y) for x,y in zip(inputs,labels)),Value(0.0)) / len(labels)
        loss.backward()
        for p in model.parameters():
            p.data -= lr*p.grad
        history.append(loss.data)
    return history
