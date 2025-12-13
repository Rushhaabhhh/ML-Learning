import pytest
from ml_masterclass.data_eval.metrics import log_loss, pr_auc_score, roc_auc_score

@pytest.mark.parametrize("labels", [[0, 1], [1, 0]])
def test_equal_scores_produce_order_independent_auc(labels):
    assert roc_auc_score(labels, [0.5, 0.5]) == pytest.approx(0.5)
    assert pr_auc_score(labels, [0.5, 0.5]) == pytest.approx(0.5)
    assert log_loss([0, 1], [0.1, 0.9]) < 0.12


def test_calibration_and_regression_examples():
    from ml_masterclass.data_eval.metrics import brier_score, expected_calibration_error, mae, mse, r2_score
    assert mse([1., 2.], [1., 2.]) == 0
    assert mae([1., 3.], [2., 2.]) == 1
    assert r2_score([1., 2.], [1., 2.]) == 1
    assert brier_score([0, 1], [0, 1]) == 0
    assert expected_calibration_error([0, 1], [0, 1]) == 0
