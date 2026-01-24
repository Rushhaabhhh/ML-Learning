from ml_masterclass.unsupervised.density_hierarchical import DBSCAN, AgglomerativeClustering

def test_density_and_hierarchy_separate_two_groups():
    points = [[0.], [.1], [10.], [10.1]]
    db = DBSCAN(eps=.3, min_samples=2).fit_predict(points + [[40.]])
    hier = AgglomerativeClustering(n_clusters=2).fit_predict(points)
    assert db[-1] == -1
    for labels in (db, hier):
        assert labels[0] == labels[1] and labels[2] == labels[3]
        assert labels[0] != labels[2]
