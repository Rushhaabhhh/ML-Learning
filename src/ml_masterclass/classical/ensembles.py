"""Bagging / Random Forest (with Out-Of-Bag score) and AdaBoost adaptive stump ensemble."""

from __future__ import annotations

import math

import random

from collections import Counter

from ml_masterclass.classical.trees import DecisionTreeClassifier

from ml_masterclass.math_core.linalg import Matrix

class RandomForestClassifier:
    """Breiman (2001): bootstrap aggregating + random feature subsampling + OOB accuracy."""

    def __init__(
        self,
        n_estimators: int = 15,
        max_depth: int = 5,
        max_features: int | None = None,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.seed = seed
        self.trees_: list[DecisionTreeClassifier] = []
        self.oob_score_: float = 0.0

    def fit(self, x: Matrix, y: list[int]) -> RandomForestClassifier:
        rng = random.Random(self.seed)
        n, d = len(x), len(x[0])
        k_feats = self.max_features or max(1, int(math.sqrt(d)))
        self.trees_ = []
        oob_votes: list[list[int]] = [[] for _ in range(n)]

        for _ in range(self.n_estimators):
            sample_idx = [rng.randrange(n) for _ in range(n)]
            in_bag = set(sample_idx)
            feat_subset = sorted(rng.sample(range(d), min(k_feats, d)))
            tree = DecisionTreeClassifier(max_depth=self.max_depth, feature_subset=feat_subset)
            tree.fit([x[i] for i in sample_idx], [y[i] for i in sample_idx])
            self.trees_.append(tree)

            for i in range(n):
                if i not in in_bag:
                    oob_votes[i].append(tree.predict([x[i]])[0])

        evaluated = [
            (Counter(votes).most_common(1)[0][0] == y[i])
            for i, votes in enumerate(oob_votes)
            if votes
        ]
        self.oob_score_ = sum(evaluated) / len(evaluated) if evaluated else 0.0
        return self

    def predict(self, x: Matrix) -> list[int]:
        all_preds = [tree.predict(x) for tree in self.trees_]
        return [
            Counter(all_preds[t][i] for t in range(len(self.trees_))).most_common(1)[0][0]
            for i in range(len(x))
        ]


class BaggingClassifier(RandomForestClassifier):
    """Bootstrap and aggregate unpruned feature sets across trees."""

    def fit(self, x, y):
        if not x or not x[0]:
            raise ValueError("training features are required")
        self.max_features = len(x[0])
        return super().fit(x, y)


class AdaBoostClassifier:
    """Multiclass SAMME with weighted one-level decision stumps."""

    def __init__(self, n_estimators=20):
        self.n_estimators = n_estimators
        self.stumps_ = []
        self.fallback_ = None

    def fit(self, x, y):
        if not x or not x[0] or len(x) != len(y):
            raise ValueError("aligned training data with at least one feature is required")
        self.fallback_ = Counter(y).most_common(1)[0][0]
        self.stumps_ = []
        classes = len(set(y))
        if classes < 2:
            return self
        weights = [1.0 / len(y)] * len(y)
        for _ in range(self.n_estimators):
            best_error = float("inf")
            best = None
            for feature in range(len(x[0])):
                values = sorted({row[feature] for row in x})
                for a, b in zip(values, values[1:]):
                    cut = (a+b)/2
                    left, right = Counter(), Counter()
                    for row, label, weight in zip(x, y, weights):
                        (left if row[feature] <= cut else right)[label] += weight
                    lc, rc = left.most_common(1)[0][0], right.most_common(1)[0][0]
                    misses = [(lc if row[feature] <= cut else rc) != label for row,label in zip(x,y)]
                    error = sum(w for w, miss in zip(weights, misses) if miss)
                    if error < best_error:
                        best_error, best = error, (feature, cut, lc, rc, misses)
            if best is None or best_error >= 1 - 1/classes:
                break
            feature, cut, lc, rc, misses = best
            error = max(1e-12, best_error)
            alpha = math.log((1-error)/error) + math.log(classes - 1)
            self.stumps_.append((feature, cut, lc, rc, alpha))
            if not best_error:
                break
            weights = [w * (math.exp(alpha) if miss else 1) for w,miss in zip(weights,misses)]
            total = sum(weights)
            weights = [w/total for w in weights]
        return self

    def predict(self, x):
        if self.fallback_ is None:
            raise ValueError("fit the classifier first")
        predictions = []
        for row in x:
            votes = Counter()
            for feature, cut, lc, rc, alpha in self.stumps_:
                votes[lc if row[feature] <= cut else rc] += alpha
            predictions.append(votes.most_common(1)[0][0] if votes else self.fallback_)
        return predictions
