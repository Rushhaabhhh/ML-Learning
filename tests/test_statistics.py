from statistics import mean
from ml_masterclass.math_core.statistics import bootstrap_ci, two_sample_z_test

def test_bootstrap_and_two_sided_hypothesis_test():
    low, high = bootstrap_ci([1., 2., 3., 4., 5.], mean)
    assert low < 3 < high
    score, p = two_sample_z_test([10., 11., 12.], [1., 2., 3.])
    assert score > 10 and p < 0.001
