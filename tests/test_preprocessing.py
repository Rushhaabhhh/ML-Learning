import pytest
from ml_masterclass.data_eval.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler

def test_scalers_and_encoder_have_expected_transforms():
    inputs = [[1.], [2.], [3.]]
    assert StandardScaler().fit_transform(inputs)[1] == pytest.approx([0])
    assert MinMaxScaler().fit_transform(inputs)[1] == pytest.approx([0.5])
    assert RobustScaler().fit(inputs).transform([[2.]])[0] == pytest.approx([0])
    assert OneHotEncoder().fit(["a", "b"]).transform(["b", "a"]) == [[0, 1], [1, 0]]
