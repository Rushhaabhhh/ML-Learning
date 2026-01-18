"""Tests for Track 04: Preprocessing, Pipeline, Splitters, Metrics & Model Selection."""

from __future__ import annotations

import math

from ml_masterclass.classical.logistic import LogisticRegression
from ml_masterclass.data_eval.metrics import (
    accuracy_score,
    brier_score,
    expected_calibration_error,
    log_loss,
    mae,
    mse,
    pr_auc_score,
    precision_recall_f1,
    r2_score,
    roc_auc_score,
)
from ml_masterclass.data_eval.model_selection import grid_search_cv, random_search_cv
from ml_masterclass.data_eval.pipeline import Pipeline
from ml_masterclass.data_eval.preprocessing import (
    MeanImputer,
    MinMaxScaler,
    OneHotEncoder,
    PolynomialFeatures,
    RobustScaler,
    StandardScaler,
)
from ml_masterclass.data_eval.splitters import stratified_kfold, time_series_split, train_test_split


def test_preprocessors_and_pipeline() -> None:
    raw = [[1.0, None], [3.0, 10.0], [5.0, 20.0]]
    imputed = MeanImputer().fit(raw).transform(raw)
    assert imputed[0][1] == 15.0

    scaled = StandardScaler().fit_transform([[1.0], [2.0], [3.0]])
    assert math.isclose(scaled[1][0], 0.0, abs_tol=1e-9)

    mm = MinMaxScaler().fit_transform([[10.0], [20.0], [30.0]])
    assert [r[0] for r in mm] == [0.0, 0.5, 1.0]

    rob = RobustScaler().fit([[1.0], [2.0], [3.0], [4.0], [1000.0]]).transform([[3.0]])
    assert math.isclose(rob[0][0], 0.0, abs_tol=1e-9)

    ohe = OneHotEncoder().fit(["cat", "dog", "bird"]).transform(["dog", "cat"])
    assert ohe == [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]

    poly = PolynomialFeatures(degree=2).transform([[2.0, 3.0]])
    assert poly == [[2.0, 3.0, 4.0, 6.0, 9.0]]

    x = [[-3.0], [-2.0], [-1.0], [1.0], [2.0], [3.0]]
    y = [0, 0, 0, 1, 1, 1]
    pipe = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(lr=0.5, epochs=200))])
    pipe.fit(x, y)
    assert pipe.predict([[-2.5], [2.5]]) == [0, 1]


def test_splitters_metrics_and_grid_search() -> None:
    x = [[float(i)] for i in range(20)]
    y = [0] * 10 + [1] * 10
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.25)
    assert len(xtr) == 15 and len(xte) == 5

    folds = stratified_kfold(y, n_splits=5)
    assert len(folds) == 5
    for _, val in folds:
        assert sum(y[i] for i in val) == 2

    ts_folds = time_series_split(20, n_splits=3)
    for tr, val in ts_folds:
        assert max(tr) < min(val)

    y_true = [0, 0, 1, 1]
    y_prob = [0.1, 0.2, 0.8, 0.9]
    assert roc_auc_score(y_true, y_prob) == 1.0
    assert pr_auc_score(y_true, y_prob) == 1.0
    assert log_loss(y_true, y_prob) < 0.2
    assert brier_score(y_true, y_prob) < 0.05
    assert expected_calibration_error(y_true, y_prob, n_bins=5) < 0.2
    assert precision_recall_f1([1, 1, 0, 0], [1, 0, 0, 0])[0] == 1.0
    assert mse([1.0, 2.0], [1.0, 2.0]) == 0.0
    assert mae([1.0, 3.0], [2.0, 2.0]) == 1.0
    assert r2_score([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 1.0

    best_p, best_s = grid_search_cv(
        LogisticRegression,
        {"lr": [0.1, 0.5], "l2": [0.0, 0.01], "epochs": [150]},
        [[-5.0], [-4.0], [-3.0], [-2.0], [-1.0], [1.0], [2.0], [3.0], [4.0], [5.0]],
        [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        accuracy_score,
        n_splits=5,
    )
    assert best_s >= 0.9 and "lr" in best_p

    _, rand_s = random_search_cv(
        LogisticRegression,
        {"lr": [0.2, 0.5], "epochs": [150]},
        [[-5.0], [-4.0], [-3.0], [-2.0], [-1.0], [1.0], [2.0], [3.0], [4.0], [5.0]],
        [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        accuracy_score,
        n_iter=2,
        n_splits=5,
    )
    assert rand_s >= 0.9
