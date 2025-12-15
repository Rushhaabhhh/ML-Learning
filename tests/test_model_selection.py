from ml_masterclass.data_eval.metrics import accuracy_score
from ml_masterclass.data_eval.model_selection import grid_search_cv, nested_cross_validation, random_search_cv

class Threshold:
    def __init__(self, cut=0):
        self.cut = cut
    def fit(self, x, y):
        return self
    def predict(self, x):
        return [int(v > self.cut) for v in x]

def test_hyperparameter_search_and_nested_holdouts():
    x = list(range(-5, 6))
    y = [int(v > 0) for v in x]
    grid = {"cut": [0, 10]}
    assert grid_search_cv(Threshold, grid, x, y, accuracy_score)[0] == {"cut": 0}
    assert random_search_cv(Threshold, {"cut": [0]}, x, y, accuracy_score)[1] == 1
    assert nested_cross_validation(Threshold, grid, x, y, accuracy_score, 3, 2) == [1, 1, 1]
