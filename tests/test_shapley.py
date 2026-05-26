import pytest
from ml_masterclass.interpretability_ops.shapley_pfi import exact_shapley_values, permutation_feature_importance
from ml_masterclass.data_eval.metrics import r2_score

def test_shapley_efficiency_and_permutation_importance_on_additive_model():
    x = [[float(i),float(i%3)] for i in range(1,10)]
    def model(row):
        return 3*row[0]+5
    y = [model(row) for row in x]
    base, contributions = exact_shapley_values(model,[10.,2.],x)
    assert base+sum(contributions) == pytest.approx(35)
    assert contributions[1] == pytest.approx(0)
    assert permutation_feature_importance(lambda rows: list(map(model,rows)),r2_score,x,y)[0] > 0
