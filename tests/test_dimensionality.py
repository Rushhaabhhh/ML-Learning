from ml_masterclass.unsupervised.pca_nmf import PCA

def test_pca_captures_variance_on_a_line():
    x = [[i,2*i,0.01*(i%2)] for i in range(10)]
    pca = PCA(n_components=1).fit(x)
    assert pca.explained_variance_ratio_[0] > .99
    assert all(len(row) == 1 for row in pca.transform(x))
