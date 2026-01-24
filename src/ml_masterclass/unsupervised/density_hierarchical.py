"""DBSCAN density clustering and Agglomerative Hierarchical clustering."""

from __future__ import annotations

import math

from ml_masterclass.math_core.linalg import Matrix, Vector


def _euclid(a: Vector, b: Vector) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


class DBSCAN:
    """Density-Based Spatial Clustering of Applications with Noise (labels outliers as -1)."""

    def __init__(self, eps: float = 0.5, min_samples: int = 3) -> None:
        self.eps = eps
        self.min_samples = min_samples
        self.labels_: list[int] = []

    def fit_predict(self, x: Matrix) -> list[int]:
        n = len(x)
        labels = [-2] * n  # -2 = unvisited, -1 = noise
        cluster_id = 0

        def region_query(idx: int) -> list[int]:
            return [j for j in range(n) if _euclid(x[idx], x[j]) <= self.eps]

        for i in range(n):
            if labels[i] != -2:
                continue
            neighbors = region_query(i)
            if len(neighbors) < self.min_samples:
                labels[i] = -1
                continue
            labels[i] = cluster_id
            queue = list(neighbors)
            idx_q = 0
            while idx_q < len(queue):
                nb = queue[idx_q]
                idx_q += 1
                if labels[nb] == -1:
                    labels[nb] = cluster_id
                if labels[nb] != -2:
                    continue
                labels[nb] = cluster_id
                nb_neighbors = region_query(nb)
                if len(nb_neighbors) >= self.min_samples:
                    queue.extend(nb_neighbors)
            cluster_id += 1

        self.labels_ = labels
        return labels


class AgglomerativeClustering:
    """Bottom-up hierarchical clustering supporting single, complete, and average linkage."""

    def __init__(self, n_clusters: int = 2, linkage: str = "average") -> None:
        self.n_clusters = n_clusters
        self.linkage = linkage
        self.labels_: list[int] = []

    def _cluster_dist(self, x: Matrix, c1: list[int], c2: list[int]) -> float:
        dists = [_euclid(x[i], x[j]) for i in c1 for j in c2]
        if self.linkage == "single":
            return min(dists)
        if self.linkage == "complete":
            return max(dists)
        return sum(dists) / len(dists)

    def fit_predict(self, x: Matrix) -> list[int]:
        clusters = [[i] for i in range(len(x))]
        while len(clusters) > self.n_clusters:
            best_pair = (0, 1)
            best_d = float("inf")
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    d = self._cluster_dist(x, clusters[i], clusters[j])
                    if d < best_d:
                        best_d = d
                        best_pair = (i, j)
            a, b = best_pair
            clusters[a].extend(clusters[b])
            clusters.pop(b)

        labels = [0] * len(x)
        for cid, members in enumerate(clusters):
            for idx in members:
                labels[idx] = cid
        self.labels_ = labels
        return labels
