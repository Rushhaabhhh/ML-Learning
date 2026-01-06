from ml_masterclass.classical.trees import DecisionTreeClassifier

def test_impurity_criteria_find_a_clean_threshold():
    x, y = [[0.], [1.], [3.], [4.]], [0, 0, 1, 1]
    for criterion in ("gini", "entropy"):
        assert DecisionTreeClassifier(criterion=criterion).fit(x, y).predict(x) == y


def test_variance_reduction_and_pre_pruning():
    from ml_masterclass.classical.trees import DecisionTreeRegressor
    x, y = [[0.], [1.], [3.], [4.]], [0., 0., 8., 8.]
    assert DecisionTreeRegressor().fit(x,y).predict(x) == y
    assert DecisionTreeRegressor(min_impurity_decrease=20.).fit(x,y).predict(x) == [4.] * 4
