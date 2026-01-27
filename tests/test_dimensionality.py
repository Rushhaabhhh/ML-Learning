from ml_masterclass.unsupervised.pca_nmf import PCA

def test_pca_captures_variance_on_a_line():
    x = [[i,2*i,0.01*(i%2)] for i in range(10)]
    pca = PCA(n_components=1).fit(x)
    assert pca.explained_variance_ratio_[0] > .99
    assert all(len(row) == 1 for row in pca.transform(x))


def test_kernel_pca_and_nmf_return_expected_shapes_and_reconstruction():
    import pytest
    from ml_masterclass.unsupervised.pca_nmf import KernelPCA, NMF
    x = [[1.,2.], [2.,4.], [3.,6.]]
    assert len(KernelPCA(n_components=2).fit_transform(x)[0]) == 2
    w,h = NMF(n_components=1,max_iter=150).fit_transform(x)
    assert w[0][0]*h[0][0] == pytest.approx(1.,abs=.1)
