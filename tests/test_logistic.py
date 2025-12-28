from ml_masterclass.classical.logistic import LogisticRegression, SoftmaxRegression

def test_binary_and_multiclass_models_fit_separable_examples():
    x = [[-4.,0.], [-3.,0.], [4.,0.], [3.,0.], [0.,4.], [0.,3.]]
    y = [0, 0, 1, 1, 2, 2]
    assert LogisticRegression(lr=0.3).fit(x[:4], y[:4]).predict(x[:4]) == y[:4]
    assert SoftmaxRegression(lr=0.3).fit(x, y).predict(x) == y
