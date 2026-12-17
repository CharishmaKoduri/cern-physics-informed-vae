
import json

import numpy as np
import pytest

from src.experiment import run_comparison


def test_comparison_trains_both_models_and_saves_histories(tmp_path):
    rng = np.random.default_rng(7)

    x_train = rng.normal(size=(64, 11)).astype(np.float32)
    x_val = rng.normal(size=(16, 11)).astype(np.float32)

    mean = np.zeros(11, dtype=np.float32)
    scale = np.ones(11, dtype=np.float32)

    histories = run_comparison(
        x_train=x_train,
        x_val=x_val,
        scaler_mean=mean,
        scaler_scale=scale,
        output_dir=tmp_path,
        epochs=2,
        batch_size=16,
        patience=2,
        device="cpu",
    )

    assert "baseline_vae" in histories
    assert "physics_informed_vae" in histories

    output_file = tmp_path / "training_histories.json"
    assert output_file.exists()

    with output_file.open(encoding="utf-8") as file:
        saved = json.load(file)

    assert set(saved) == {"baseline_vae", "physics_informed_vae"}


def test_comparison_rejects_wrong_feature_dimension(tmp_path):
    with pytest.raises(ValueError, match="11 input features"):
        run_comparison(
            x_train=np.zeros((20, 10), dtype=np.float32),
            x_val=np.zeros((10, 10), dtype=np.float32),
            scaler_mean=np.zeros(11),
            scaler_scale=np.ones(11),
            output_dir=tmp_path,
        )


def test_comparison_rejects_non_finite_data(tmp_path):
    x_train = np.zeros((20, 11), dtype=np.float32)
    x_val = np.zeros((10, 11), dtype=np.float32)
    x_train[0, 0] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        run_comparison(
            x_train=x_train,
            x_val=x_val,
            scaler_mean=np.zeros(11),
            scaler_scale=np.ones(11),
            output_dir=tmp_path,
        )
