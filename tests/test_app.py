import pytest

from predict import predict


def test_prediction_returns_valid_class():
    features = [5.1, 3.5, 1.4, 0.2]
    result = predict(features)
    assert result in {"Setosa", "Versicolor", "Virginica"}


def test_out_of_range_input_is_rejected():
    with pytest.raises(ValueError):
        predict([15.0, 0.1, 0.1, 15.0])
