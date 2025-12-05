"""Leakage-free composable ML Pipeline chaining transformers and a final estimator."""

from __future__ import annotations

from typing import Any


class Pipeline:
    def __init__(self, steps: list[tuple[str, Any]]) -> None:
        if not steps:
            raise ValueError("Pipeline requires at least one step")
        self.steps = steps

    def fit(self, x: Any, y: Any = None) -> Pipeline:
        curr = x
        for _, transformer in self.steps[:-1]:
            transformer.fit(curr, y)
            curr = transformer.transform(curr)
        self.steps[-1][1].fit(curr, y)
        return self

    def _transform_all(self, x: Any) -> Any:
        curr = x
        for _, transformer in self.steps[:-1]:
            curr = transformer.transform(curr)
        return curr

    def predict(self, x: Any) -> Any:
        return self.steps[-1][1].predict(self._transform_all(x))
