from ml_masterclass.deep_learning.init import xavier_uniform,xavier_normal,kaiming_normal

def test_initializers_have_seeded_nonconstant_matrices():
    for fn in [xavier_uniform,xavier_normal,kaiming_normal]:
        weights = fn(4,3,seed=4)
        assert len(weights) == 3 and all(len(row) == 4 for row in weights)
        assert weights == fn(4,3,seed=4)
        assert len({value for row in weights for value in row}) > 1
