from ml_masterclass.classical.ensembles import BaggingClassifier, RandomForestClassifier

def test_bootstrap_variants_learn_and_report_oob_score():
    x = [[float(i)] for i in range(20)]
    y = [int(i >= 10) for i in range(20)]
    for model in (BaggingClassifier(n_estimators=30), RandomForestClassifier(n_estimators=30)):
        predictions = model.fit(x, y).predict(x)
        assert sum(a == b for a, b in zip(y, predictions)) >= 18
        assert 0 <= model.oob_score_ <= 1


def test_samme_uses_multiclass_stump_votes():
    from ml_masterclass.classical.ensembles import AdaBoostClassifier
    x, y = [[float(i)] for i in range(9)], [0]*3+[1]*3+[2]*3
    assert AdaBoostClassifier(n_estimators=20).fit(x,y).predict(x) == y
