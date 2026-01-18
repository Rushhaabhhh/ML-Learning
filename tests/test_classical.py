"""Tests for Tracks 05-06: Linear, Ridge/Lasso, Logistic/Softmax, NB, SVM, Trees & Boosting."""

from __future__ import annotations

import math

from ml_masterclass.classical.boosting import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    xgboost_leaf_weight,
    xgboost_split_gain,
)
from ml_masterclass.classical.ensembles import AdaBoostClassifier, RandomForestClassifier
from ml_masterclass.classical.linear import ElasticNetRegression, LassoRegression, OLSRegression, RidgeRegression
from ml_masterclass.classical.logistic import LogisticRegression, SoftmaxRegression
from ml_masterclass.classical.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB
from ml_masterclass.classical.svm import KernelSVM
from ml_masterclass.classical.trees import DecisionTreeClassifier, DecisionTreeRegressor
from ml_masterclass.data_eval.metrics import accuracy_score, mse


def test_linear_ridge_lasso_elasticnet() -> None:
    # y = 3*x0 + 0*x1 + 2 (x1 is irrelevant noise -> Lasso should shrink w1 toward 0)
    x = [[float(i), float((i * 7) % 5 - 2)] for i in range(1, 12)]
    y = [3.0 * row[0] + 2.0 for row in x]

    ols = OLSRegression().fit(x, y)
    assert math.isclose(ols.weights_[0], 3.0, abs_tol=1e-6)
    assert math.isclose(ols.weights_[1], 0.0, abs_tol=1e-6)
    assert math.isclose(ols.bias_, 2.0, abs_tol=1e-6)

    ridge = RidgeRegression(alpha=0.1).fit(x, y)
    assert mse(y, ridge.predict(x)) < 0.05

    lasso = LassoRegression(alpha=0.5, max_iter=1000).fit(x, y)
    assert abs(lasso.weights_[1]) < 0.05 and lasso.weights_[0] > 2.5

    enet = ElasticNetRegression(alpha=0.1, l1_ratio=0.5).fit(x, y)
    assert mse(y, enet.predict(x)) < 0.2


def test_logistic_softmax_naive_bayes_and_rbf_svm() -> None:
    x_bin = [[-2.0, -1.0], [-1.5, -2.0], [-1.0, -1.5], [1.0, 1.5], [2.0, 1.0], [1.5, 2.0]]
    y_bin = [0, 0, 0, 1, 1, 1]
    assert LogisticRegression(lr=0.5, epochs=200).fit(x_bin, y_bin).predict(x_bin) == y_bin
    assert GaussianNB().fit(x_bin, y_bin).predict(x_bin) == y_bin

    x_mc = [[0.0, 0.0], [0.2, 0.1], [5.0, 0.0], [5.2, 0.1], [0.0, 5.0], [0.1, 5.2]]
    y_mc = [0, 0, 1, 1, 2, 2]
    assert SoftmaxRegression(lr=0.5, epochs=300).fit(x_mc, y_mc).predict(x_mc) == y_mc

    x_counts = [[3.0, 0.0, 1.0], [4.0, 0.0, 0.0], [0.0, 3.0, 1.0], [0.0, 4.0, 0.0]]
    y_counts = [0, 0, 1, 1]
    assert MultinomialNB().fit(x_counts, y_counts).predict(x_counts) == y_counts
    assert BernoulliNB().fit(x_counts, y_counts).predict(x_counts) == y_counts

    # Non-linear XOR solved by RBF Kernel SVM!
    x_xor = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    y_xor = [0, 1, 1, 0]
    svm = KernelSVM(c=10.0, kernel="rbf", gamma=1.0, max_passes=40).fit(x_xor, y_xor)
    assert svm.predict(x_xor) == y_xor


def test_trees_rf_adaboost_gbdt_and_xgboost_gain() -> None:
    # Non-linear 2D region (requires depth >= 2 axis-aligned splits)
    x_cls = [
        [0.0, 0.0], [0.0, 1.0], [0.2, 0.8],
        [1.0, 0.0], [1.2, 0.1], [2.0, 0.0],
        [1.0, 1.0], [1.1, 1.2], [2.0, 1.0],
        [2.2, 0.9],
    ]
    y_cls = [0, 0, 0, 1, 1, 1, 0, 0, 1, 1]

    dt_gini = DecisionTreeClassifier(max_depth=3, criterion="gini").fit(x_cls, y_cls)
    dt_ent = DecisionTreeClassifier(max_depth=3, criterion="entropy").fit(x_cls, y_cls)
    assert dt_gini.predict(x_cls) == y_cls
    assert dt_ent.predict(x_cls) == y_cls

    rf = RandomForestClassifier(n_estimators=15, max_depth=4, max_features=2).fit(x_cls, y_cls)
    assert accuracy_score(y_cls, rf.predict(x_cls)) == 1.0

    # Linearly separable dataset for AdaBoost decision stumps
    x_lin = [[float(i), float(i % 2)] for i in range(-6, 7) if i != 0]
    y_lin = [0 if row[0] < 0 else 1 for row in x_lin]
    assert AdaBoostClassifier(n_estimators=10).fit(x_lin, y_lin).predict(x_lin) == y_lin
    assert GradientBoostingClassifier(n_estimators=25, learning_rate=0.2).fit(x_lin, y_lin).predict(x_lin) == y_lin

    # Non-linear regression y = x^2
    x_reg = [[float(i)] for i in range(-5, 6)]
    y_reg = [float(i * i) for i in range(-5, 6)]
    dtr = DecisionTreeRegressor(max_depth=4).fit(x_reg, y_reg)
    assert mse(y_reg, dtr.predict(x_reg)) < 2.0

    gbr = GradientBoostingRegressor(n_estimators=40, learning_rate=0.15, max_depth=2).fit(x_reg, y_reg)
    assert mse(y_reg, gbr.predict(x_reg)) < 1.0

    assert xgboost_split_gain(grad_left=-4.0, hess_left=2.0, grad_right=4.0, hess_right=2.0, reg_lambda=1.0) > 0.0
    assert math.isclose(xgboost_leaf_weight(sum_grad=-6.0, sum_hess=2.0, reg_lambda=1.0), 2.0)
