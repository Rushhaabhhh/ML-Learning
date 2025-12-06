from ml_masterclass.data_eval.splitters import stratified_kfold, time_series_split, train_test_split

def test_partitions_are_disjoint_complete_and_time_ordered():
    folds = stratified_kfold([0, 1, 2, 3], n_splits=4)
    assert sorted(valid[0] for _, valid in folds) == list(range(4))
    for train, valid in folds:
        assert not set(train) & set(valid)
    for train, valid in time_series_split(12, 3):
        assert max(train) < min(valid)
    train, valid, _, _ = train_test_split(list(range(4)), list(range(4)), 0.5)
    assert set(train + valid) == set(range(4))
