"""Scalar reverse-mode automatic differentiation engine (DAG topological backpropagation)."""

from __future__ import annotations

import math
from typing import Callable


class Value:
    """Scalar node in a dynamic computation graph storing value, gradient, and local chain rule."""

    def __init__(self, data: float, _children: tuple[Value, ...] = (), _op: str = "") -> None:
        self.data = float(data)
        self.grad = 0.0
        self._backward: Callable[[], None] = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __repr__(self) -> str:
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    def __add__(self, other: Value | float) -> Value:
        other_v = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other_v.data, (self, other_v), "+")

        def _backward() -> None:
            self.grad += out.grad
            other_v.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other: Value | float) -> Value:
        other_v = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other_v.data, (self, other_v), "*")

        def _backward() -> None:
            self.grad += other_v.data * out.grad
            other_v.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, power: float) -> Value:
        out = Value(self.data**power, (self,), f"**{power}")

        def _backward() -> None:
            self.grad += (power * (self.data ** (power - 1.0))) * out.grad

        out._backward = _backward
        return out

    def exp(self) -> Value:
        e = math.exp(max(-50.0, min(50.0, self.data)))
        out = Value(e, (self,), "exp")

        def _backward() -> None:
            self.grad += out.data * out.grad

        out._backward = _backward
        return out

    def log(self) -> Value:
        safe = max(self.data, 1e-12)
        out = Value(math.log(safe), (self,), "log")

        def _backward() -> None:
            self.grad += (1.0 / safe) * out.grad

        out._backward = _backward
        return out

    def tanh(self) -> Value:
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward() -> None:
            self.grad += (1.0 - t * t) * out.grad

        out._backward = _backward
        return out

    def relu(self) -> Value:
        out = Value(self.data if self.data > 0.0 else 0.0, (self,), "relu")

        def _backward() -> None:
            self.grad += (1.0 if self.data > 0.0 else 0.0) * out.grad

        out._backward = _backward
        return out

    def sigmoid(self) -> Value:
        s = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, self.data))))
        out = Value(s, (self,), "sigmoid")

        def _backward() -> None:
            self.grad += s * (1.0 - s) * out.grad

        out._backward = _backward
        return out

    def __neg__(self) -> Value:
        return self * -1.0

    def __radd__(self, other: Value | float) -> Value:
        return self + other

    def __sub__(self, other: Value | float) -> Value:
        return self + (-other)

    def __rsub__(self, other: Value | float) -> Value:
        return Value(other) + (-self) if not isinstance(other, Value) else other + (-self)

    def __rmul__(self, other: Value | float) -> Value:
        return self * other

    def __truediv__(self, other: Value | float) -> Value:
        other_v = other if isinstance(other, Value) else Value(other)
        return self * (other_v**-1.0)

    def backward(self) -> None:
        topo: list[Value] = []
        visited: set[int] = set()

        def build(node: Value) -> None:
            nid = id(node)
            if nid not in visited:
                visited.add(nid)
                for child in node._prev:
                    build(child)
                topo.append(node)

        build(self)
        if not self._prev:
            self.grad += 1.0
            return
        for node in topo:
            if node._prev:
                node.grad = 0.0
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()
