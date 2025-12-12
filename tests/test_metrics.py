import pytest
from ml_masterclass.data_eval.metrics import log_loss, pr_auc_score, roc_auc_score

@pytest.mark.parametrize("labels", [[0, 1], [1, 0]])
def test_equal_scores_produce_order_independent_auc(labels):
    assert roc_auc_score(labels, [0.5, 0.5]) == pytest.approx(0.5)
    assert pr_auc_score(labels, [0.5, 0.5]) == pytest.approx(0.5)
    assert log_loss([0, 1], [0.1, 0.9]) < 0.12
