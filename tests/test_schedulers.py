import pytest
from ml_masterclass.optimization.schedulers import cosine_annealing_with_warmup, step_lr

def test_warmup_step_and_cosine_boundaries():
    assert step_lr(0.1, epoch=20, step_size=10) == pytest.approx(0.025)
    assert cosine_annealing_with_warmup(0.1, step=0, warmup_steps=5, total_steps=20) == pytest.approx(0.02)
    assert cosine_annealing_with_warmup(0.1, step=20, warmup_steps=5, total_steps=20, min_lr=0.001) == pytest.approx(0.001)
