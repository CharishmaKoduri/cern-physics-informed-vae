
import numpy as np
import pytest

from src.preprocessing import prepare_data


def test_prepare_data_splits_and_scales_without_leakage():
    rng = np.random.default_rng(42)

    background = rng.normal(10, 3, size=(100, 11))
    signal = rng.normal(20, 5, size=(20, 11))

    features = np.vstack([background, signal])
    labels = np.array([0] * 100 + [1] * 20)

    result = prepare_data(features, labels)

    assert result["X_train"].shape == (70, 11)
    assert result["X_val"].shape == (15, 11)
    assert result["X_background_test"].shape == (15, 11)
    assert result["X_signal_test"].shape == (20, 11)

    # Scaling parameters must come from training background only.
    np.testing.assert_allclose(
        result["X_train"].mean(axis=0),
        np.zeros(11),
        atol=1e-6,
    )

    np.testing.assert_allclose(
        result["X_train"].std(axis=0),
        np.ones(11),
        atol=1e-6,
    )

    # Signal events must not be used for training.
    assert len(result["X_train"]) == 70


def test_prepare_data_rejects_non_finite_features():
    features = np.ones((20, 11), dtype=np.float32)
    features[0, 0] = np.nan
    labels = np.array([0] * 10 + [1] * 10)

    with pytest.raises(ValueError, match="NaN or infinite"):
        prepare_data(features, labels)
