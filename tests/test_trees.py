from ml_masterclass.classical.trees import DecisionTreeClassifier

def test_impurity_criteria_find_a_clean_threshold():
    x, y = [[0.], [1.], [3.], [4.]], [0, 0, 1, 1]
    for criterion in ("gini", "entropy"):
        assert DecisionTreeClassifier(criterion=criterion).fit(x, y).predict(x) == y
