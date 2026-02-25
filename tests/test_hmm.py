import pytest
from ml_masterclass.temporal.hmm import DiscreteHMM

def test_backward_recursion_conditions_earlier_state_on_future_observations():
    hmm = DiscreteHMM([.5,.5], [[1.,0.],[0.,1.]], [[.8,.2],[.2,.8]])
    marginals = hmm.posterior([1,1])
    assert marginals[0] == pytest.approx([1/17,16/17])
    assert marginals[0] == pytest.approx(marginals[1])
