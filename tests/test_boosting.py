from ml_masterclass.classical.boosting import GradientBoostingClassifier, GradientBoostingRegressor

def test_boosted_trees_fit_binary_labels_and_reduce_squared_error():
    x = [[float(i)] for i in range(-4, 5)]
    y = [int(row[0] >= 0) for row in x]
    assert GradientBoostingClassifier(n_estimators=30).fit(x, y).predict(x) == y
    target = [row[0]**2 for row in x]
    fitted = GradientBoostingRegressor(n_estimators=60).fit(x,target).predict(x)
    assert sum((y-p)**2 for y,p in zip(target,fitted)) < 2


def test_histogram_split_matches_direct_second_order_gain():
    import pytest
    from ml_masterclass.classical.boosting import histogram_split_gain, xgboost_split_gain
    index, gain = histogram_split_gain([-2.,-2.,2.,2.], [1.]*4, [0,0,1,1], 2)
    assert index == 0
    assert gain == pytest.approx(xgboost_split_gain(-4.,2.,4.,2.))
