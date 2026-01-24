from ml_masterclass.unsupervised.gmm_em import GaussianMixtureEM

def test_em_improves_likelihood_on_separated_data():
    x = [[0.,0.], [.2,.1], [-.1,.2], [.1,-.2], [10.,10.], [10.2,9.9], [9.8,10.1], [10.1,10.2]]
    est = GaussianMixtureEM(n_components=2).fit(x)
    assert est.log_likelihoods_[-1] > est.log_likelihoods_[0]
    assert est.predict(x)[0] != est.predict(x)[4]
