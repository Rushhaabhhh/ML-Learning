import pytest
from ml_masterclass.data_eval.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler

def test_scalers_and_encoder_have_expected_transforms():
    inputs = [[1.], [2.], [3.]]
    assert StandardScaler().fit_transform(inputs)[1] == pytest.approx([0])
    assert MinMaxScaler().fit_transform(inputs)[1] == pytest.approx([0.5])
    assert RobustScaler().fit(inputs).transform([[2.]])[0] == pytest.approx([0])
    assert OneHotEncoder().fit(["a", "b"]).transform(["b", "a"]) == [[0, 1], [1, 0]]


def test_feature_pipeline_fits_and_applies_imputation():
    from ml_masterclass.data_eval.pipeline import Pipeline
    from ml_masterclass.data_eval.preprocessing import MeanImputer, PolynomialFeatures

    class Echo:
        def fit(self, x, y):
            self.rows = x

        def predict(self, x):
            return x

    pipeline = Pipeline([("impute", MeanImputer()), ("echo", Echo())])
    pipeline.fit([[None], [2.]], [0, 1])
    assert pipeline.predict([[None]]) == [[2.]]
    assert PolynomialFeatures(degree=2).transform([[2., 3.]]) == [[2., 3., 4., 6., 9.]]
