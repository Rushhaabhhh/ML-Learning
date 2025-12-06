"""Train/test split, Stratified K-Fold, and Expanding-Window Time-Series CV splitters."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any, Sequence


def train_test_split(
    x: Sequence[Any],
    y: Sequence[Any],
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
    n = len(x)
    if n != len(y) or n < 2 or not 0 < test_size < 1:
        raise ValueError("split requires aligned data and a test fraction in (0, 1)")
    indices = list(range(n))
    random.Random(seed).shuffle(indices)
    split = max(1, int(n * (1.0 - test_size)))
    tr_idx, te_idx = indices[:split], indices[split:]
    return [x[i] for i in tr_idx], [x[i] for i in te_idx], [y[i] for i in tr_idx], [y[i] for i in te_idx]


def stratified_kfold(y: Sequence[Any], n_splits: int = 5, seed: int = 42) -> list[tuple[list[int], list[int]]]:
    """Distributes each class across folds as evenly as its count allows."""
    if not 2 <= n_splits <= len(y):
        raise ValueError("need between two folds and one fold per sample")
    rng = random.Random(seed)
    by_class: dict[Any, list[int]] = defaultdict(list)
    for idx, label in enumerate(y):
        by_class[label].append(idx)

    folds: list[list[int]] = [[] for _ in range(n_splits)]
    offset = 0
    for idxs in by_class.values():
        rng.shuffle(idxs)
        for pos, idx in enumerate(idxs, offset):
            folds[pos % n_splits].append(idx)
        offset += len(idxs)

    splits = []
    all_indices = set(range(len(y)))
    for k in range(n_splits):
        val = sorted(folds[k])
        train = sorted(all_indices - set(val))
        splits.append((train, val))
    return splits


def time_series_split(n_samples: int, n_splits: int = 4) -> list[tuple[list[int], list[int]]]:
    """Expanding-window temporal split ensuring training indices strictly precede validation."""
    fold_size = n_samples // (n_splits + 1)
    if fold_size < 1:
        raise ValueError("Not enough samples for requested time_series_split")
    splits = []
    for k in range(1, n_splits + 1):
        train_end = fold_size * k
        val_end = min(n_samples, train_end + fold_size)
        splits.append((list(range(0, train_end)), list(range(train_end, val_end))))
    return splits
