"""Classification, ranking (ROC-AUC, PR-AUC), regression, and probability calibration metrics."""

from __future__ import annotations

import math

from typing import Sequence

EPS = 1e-12

def confusion_matrix_binary(y_true: Sequence[int], y_pred: Sequence[int]) -> tuple[int, int, int, int]:
    """Return (tp, fp, fn, tn)."""
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    return tp, fp, fn, tn

def accuracy_score(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    return sum(1 for a, b in zip(y_true, y_pred) if a == b) / max(1, len(y_true))

def precision_recall_f1(y_true: Sequence[int], y_pred: Sequence[int]) -> tuple[float, float, float]:
    tp, fp, fn, _ = confusion_matrix_binary(y_true, y_pred)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1

def log_loss(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    total = 0.0
    for yt, p in zip(y_true, y_prob):
        p_clip = min(1.0 - EPS, max(EPS, p))
        total -= yt * math.log(p_clip) + (1 - yt) * math.log(1.0 - p_clip)
    return total / len(y_true)


def _rank_groups(y_true: Sequence[int], y_scores: Sequence[float]):
    from itertools import groupby

    if len(y_true) != len(y_scores) or not y_true:
        raise ValueError("expected aligned, nonempty observations")
    if any(label not in (0, 1) for label in y_true):
        raise ValueError("expected binary labels")
    if any(not math.isfinite(score) for score in y_scores):
        raise ValueError("expected finite scores")
    ranked = sorted(zip(y_scores, y_true), reverse=True)
    for _, group in groupby(ranked, key=lambda pair: pair[0]):
        labels = [label for _, label in group]
        yield sum(labels), len(labels)

def roc_auc_score(y_true: Sequence[int], y_scores: Sequence[float]) -> float:
    groups = list(_rank_groups(y_true, y_scores))
    pos = sum(y_true)
    neg = len(y_true) - pos
    if not pos or not neg:
        raise ValueError("ROC-AUC requires both classes")
    tp = fp = area = 0.0
    for count, size in groups:
        new_tp, new_fp = tp + count, fp + size - count
        area += (new_fp - fp) * (tp + new_tp) / 2
        tp, fp = new_tp, new_fp
    return area / (pos * neg)

def pr_auc_score(y_true: Sequence[int], y_scores: Sequence[float]) -> float:
    """Compute threshold-grouped average precision."""
    groups = list(_rank_groups(y_true, y_scores))
    pos = sum(y_true)
    if not pos:
        raise ValueError("average precision requires positive examples")
    tp = seen = area = 0
    for count, size in groups:
        tp += count
        seen += size
        area += count * tp / seen
    return area / pos
