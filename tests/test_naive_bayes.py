from ml_masterclass.classical.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB

def test_naive_bayes_variants_fit_disjoint_features():
    x = [[3.,0.], [4.,0.], [0.,3.], [0.,4.]]
    y = [0, 0, 1, 1]
    for model in (GaussianNB(), MultinomialNB(), BernoulliNB()):
        assert model.fit(x, y).predict(x) == y
