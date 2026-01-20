from ml_masterclass.unsupervised.kmeans import KMeans, silhouette_score

def test_separated_clusters_have_good_silhouette():
    x = [[0.], [0.1], [9.], [9.1]]
    model = KMeans(k=2).fit(x)
    assert model.labels_ == model.predict(x)
    assert silhouette_score(x, model.labels_) > 0.9
