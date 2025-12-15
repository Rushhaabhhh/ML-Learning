"""Hyperparameter model selection: Grid Search CV and Random Search CV."""

from __future__ import annotations

import itertools
import random
from typing import Any, Callable, Sequence

from ml_masterclass.data_eval.splitters import stratified_kfold


def grid_search_cv(
    estimator_factory: Callable[..., Any],
    param_grid: dict[str, list[Any]],
    x: Sequence[Any],
    y: Sequence[Any],
    score_fn: Callable[[Sequence[Any], Sequence[Any]], float],
    n_splits: int = 3,
) -> tuple[dict[str, Any], float]:
    keys = list(param_grid.keys())
    splits = stratified_kfold(y, n_splits=n_splits)
    best_params: dict[str, Any] = {}
    best_score = -float("inf")

    for combo in itertools.product(*(param_grid[k] for k in keys)):
        params = dict(zip(keys, combo))
        scores = []
        for tr_idx, va_idx in splits:
            model = estimator_factory(**params)
            model.fit([x[i] for i in tr_idx], [y[i] for i in tr_idx])
            preds = model.predict([x[i] for i in va_idx])
            scores.append(score_fn([y[i] for i in va_idx], preds))
        mean_score = sum(scores) / len(scores)
        if mean_score > best_score:
            best_score = mean_score
            best_params = params
    return best_params, best_score


def random_search_cv(
    estimator_factory: Callable[..., Any],
    param_distributions: dict[str, list[Any]],
    x: Sequence[Any],
    y: Sequence[Any],
    score_fn: Callable[[Sequence[Any], Sequence[Any]], float],
    n_iter: int = 5,
    n_splits: int = 3,
    seed: int = 42,
) -> tuple[dict[str, Any], float]:
    rng = random.Random(seed)
    splits = stratified_kfold(y, n_splits=n_splits, seed=seed)
    best_params: dict[str, Any] = {}
    best_score = -float("inf")

    for _ in range(n_iter):
        params = {k: rng.choice(vals) for k, vals in param_distributions.items()}
        scores = []
        for tr_idx, va_idx in splits:
            model = estimator_factory(**params)
            model.fit([x[i] for i in tr_idx], [y[i] for i in tr_idx])
            preds = model.predict([x[i] for i in va_idx])
            scores.append(score_fn([y[i] for i in va_idx], preds))
        mean_score = sum(scores) / len(scores)
        if mean_score > best_score:
            best_score = mean_score
            best_params = params
    return best_params, best_score


def nested_cross_validation(
    estimator_factory, param_grid, x, y, score_fn, outer_splits=5, inner_splits=3,
):
    """Tune only inside each training fold, then score the held-out fold."""
    scores = []
    for train, holdout in stratified_kfold(y, n_splits=outer_splits):
        xt, yt = [x[i] for i in train], [y[i] for i in train]
        params, _ = grid_search_cv(estimator_factory, param_grid, xt, yt, score_fn, inner_splits)
        model = estimator_factory(**params)
        model.fit(xt, yt)
        scores.append(score_fn([y[i] for i in holdout], model.predict([x[i] for i in holdout])))
    return scores
