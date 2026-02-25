"""Tests for Tracks 07-08: Unsupervised Clustering/Manifolds & Time Series/Anomaly/HMM."""

from __future__ import annotations

import math

from ml_masterclass.temporal.anomaly import IsolationForest, local_outlier_factor
from ml_masterclass.temporal.arima import ARIMAForecaster, difference
from ml_masterclass.temporal.decomposition import (
    autocorrelation,
    moving_average,
    partial_autocorrelation,
    seasonal_decompose_additive,
)
from ml_masterclass.temporal.hmm import DiscreteHMM
from ml_masterclass.temporal.smoothing import (
    holt_linear_forecast,
    holt_winters_additive_forecast,
    simple_exponential_smoothing,
)
from ml_masterclass.unsupervised.density_hierarchical import AgglomerativeClustering, DBSCAN
from ml_masterclass.unsupervised.gmm_em import GaussianMixtureEM
from ml_masterclass.unsupervised.kmeans import KMeans, silhouette_score
from ml_masterclass.unsupervised.pca_nmf import NMF, PCA, KernelPCA
from ml_masterclass.unsupervised.tsne import tsne_embed


def test_unsupervised_clustering_gmm_pca_nmf_tsne() -> None:
    pts = [
        [0.0, 0.0], [0.2, 0.1], [-0.1, 0.2], [0.1, -0.2],
        [10.0, 10.0], [10.2, 9.9], [9.8, 10.1], [10.1, 10.2],
    ]
    km = KMeans(k=2, seed=42).fit(pts)
    assert len(set(km.labels_[:4])) == 1 and len(set(km.labels_[4:])) == 1
    assert km.labels_[0] != km.labels_[4]
    assert silhouette_score(pts, km.labels_) > 0.9

    db_pts = pts + [[50.0, 50.0]]
    db_labels = DBSCAN(eps=1.0, min_samples=3).fit_predict(db_pts)
    assert db_labels[-1] == -1 and db_labels[0] != db_labels[4]

    agg_labels = AgglomerativeClustering(n_clusters=2).fit_predict(pts)
    assert agg_labels[0] != agg_labels[4]

    gmm = GaussianMixtureEM(n_components=2).fit(pts)
    assert gmm.log_likelihoods_[-1] >= gmm.log_likelihoods_[0] - 1e-6
    gmm_preds = gmm.predict(pts)
    assert gmm_preds[0] != gmm_preds[4]

    # PCA captures ~100% variance along the diagonal line
    line_data = [[float(i), 2.0 * float(i), 0.01 * (i % 2)] for i in range(10)]
    pca = PCA(n_components=1).fit(line_data)
    assert pca.explained_variance_ratio_[0] > 0.99
    assert len(pca.transform(line_data)[0]) == 1

    kpca_out = KernelPCA(n_components=2, gamma=0.1).fit_transform(pts)
    assert len(kpca_out) == len(pts) and len(kpca_out[0]) == 2

    v = [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 9.0]]
    w, h = NMF(n_components=1, max_iter=150).fit_transform(v)
    assert math.isclose(w[0][0] * h[0][0], 1.0, abs_tol=0.1)

    emb = tsne_embed(pts, n_components=2, perplexity=3.0, n_iter=60)
    assert len(emb) == len(pts) and len(emb[0]) == 2


def test_temporal_forecasting_anomaly_and_hmm() -> None:
    series = [10.0 + 2.0 * t + (3.0 if t % 4 in (1, 2) else -3.0) for t in range(20)]
    assert len(moving_average(series, 4)) == 17
    trend, seasonal, resid = seasonal_decompose_additive(series, period=4)
    assert len(trend) == len(seasonal) == len(resid) == 20

    acf = autocorrelation(series, 3)
    assert math.isclose(acf[0], 1.0)
    pacf = partial_autocorrelation([float(i) + (0.1 if i % 2 else -0.1) for i in range(15)], 2)
    assert math.isclose(pacf[0], 1.0)

    ses = simple_exponential_smoothing([10.0, 12.0, 14.0])
    assert len(ses) == 3
    holt_fc = holt_linear_forecast([2.0, 4.0, 6.0, 8.0, 10.0], horizon=2)
    assert holt_fc[0] > 10.5 and holt_fc[1] > holt_fc[0]
    hw_fc = holt_winters_additive_forecast(series, period=4, horizon=4)
    assert len(hw_fc) == 4

    assert difference([1.0, 3.0, 6.0, 10.0], order=2) == [1.0, 1.0]
    linear_series = [5.0 + 3.0 * t + (0.01 if t % 2 else -0.01) for t in range(15)]
    arima = ARIMAForecaster(p=2, d=1).fit(linear_series)
    fc = arima.forecast(steps=2)
    assert abs(fc[0] - (5.0 + 3.0 * 15)) < 0.5

    # Anomaly detection: clear outlier at [100, 100]
    normal_cluster = [[0.1 * i, -0.1 * (i % 3)] for i in range(15)]
    data_with_outlier = normal_cluster + [[100.0, 100.0]]
    iso = IsolationForest(n_trees=40, seed=42).fit(data_with_outlier)
    scores = iso.anomaly_scores(data_with_outlier)
    assert scores[-1] > max(scores[:-1])

    lof_scores = local_outlier_factor(data_with_outlier, k=3)
    assert lof_scores[-1] > 5.0

    # 2-state Weather HMM (0=Rainy, 1=Sunny; obs: 0=Walk, 1=Umbrella)
    hmm = DiscreteHMM(
        start_probs=[0.5, 0.5],
        trans_probs=[[0.8, 0.2], [0.2, 0.8]],
        emit_probs=[[0.1, 0.9], [0.9, 0.1]],
    )
    obs = [1, 1, 1, 0, 0, 0]
    assert hmm.forward_log_likelihood(obs) < 0.0
    assert hmm.viterbi_decode(obs) == [0, 0, 0, 1, 1, 1]
