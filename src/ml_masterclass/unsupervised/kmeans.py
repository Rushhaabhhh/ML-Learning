"""K-Means with K-Means++ initialization and Silhouette clustering quality metric."""

from __future__ import annotations

import math
import random

from ml_masterclass.math_core.linalg import Matrix, Vector


def _sq_dist(a: Vector, b: Vector) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b))


class KMeans:
    def __init__(self, k: int = 3, max_iter: int = 100, tol: float = 1e-5, seed: int = 42) -> None:
        self.k = k
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed
        self.centroids_: Matrix = []
        self.labels_: list[int] = []
        self.inertia_: float = 0.0

    def _init_plusplus(self, x: Matrix, rng: random.Random) -> Matrix:
        centroids = [x[rng.randrange(len(x))][:]]
        for _ in range(1, self.k):
            dists = [min(_sq_dist(pt, c) for c in centroids) for pt in x]
            total = sum(dists)
            if total == 0.0:
                centroids.append(x[rng.randrange(len(x))][:])
                continue
            r = rng.random() * total
            acc = 0.0
            chosen = x[-1]
            for pt, d in zip(x, dists):
                acc += d
                if acc >= r:
                    chosen = pt
                    break
            centroids.append(chosen[:])
        return centroids

    def fit(self, x: Matrix) -> KMeans:
        rng = random.Random(self.seed)
        centroids = self._init_plusplus(x, rng)
        d = len(x[0])
        labels = [0] * len(x)

        for _ in range(self.max_iter):
            labels = [min(range(self.k), key=lambda c: _sq_dist(pt, centroids[c])) for pt in x]
            new_centroids: Matrix = []
            for c in range(self.k):
                members = [x[i] for i, lbl in enumerate(labels) if lbl == c]
                if members:
                    new_centroids.append([sum(m[j] for m in members) / len(members) for j in range(d)])
                else:
                    new_centroids.append(x[rng.randrange(len(x))][:])
            shift = sum(math.sqrt(_sq_dist(a, b)) for a, b in zip(centroids, new_centroids))
            centroids = new_centroids
            if shift < self.tol:
                break

        self.centroids_ = centroids
        self.labels_ = labels
        self.inertia_ = sum(_sq_dist(x[i], centroids[labels[i]]) for i in range(len(x)))
        return self

    def predict(self, x: Matrix) -> list[int]:
        return [min(range(self.k), key=lambda c: _sq_dist(pt, self.centroids_[c])) for pt in x]


def silhouette_score(x: Matrix, labels: list[int]) -> float:
    """Mean Silhouette coefficient in [-1, 1] measuring cluster cohesion vs separation."""
    unique = set(labels)
    if len(unique) < 2:
        return 0.0
    n = len(x)
    scores = []
    for i in range(n):
        ci = labels[i]
        same = [math.sqrt(_sq_dist(x[i], x[j])) for j in range(n) if j != i and labels[j] == ci]
        a = sum(same) / len(same) if same else 0.0
        b = min(
            sum(math.sqrt(_sq_dist(x[i], x[j])) for j in range(n) if labels[j] == other)
            / sum(1 for j in range(n) if labels[j] == other)
            for other in unique
            if other != ci
        )
        scores.append((b - a) / max(a, b, 1e-12))
    return sum(scores) / n
