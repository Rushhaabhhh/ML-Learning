from ml_masterclass.temporal.anomaly import IsolationForest, local_outlier_factor

def test_dense_points_rank_below_an_isolated_point():
    x = [[i/10.,i%2/10.] for i in range(15)] + [[100.,100.]]
    for scores in (IsolationForest(n_trees=40).fit(x).anomaly_scores(x), local_outlier_factor(x)):
        assert scores[-1] > max(scores[:-1])
