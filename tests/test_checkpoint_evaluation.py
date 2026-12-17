
import json

import numpy as np
import torch

from src.evaluate import evaluate_checkpoints
from src.vae import VAE, PhysicsInformedVAE


def test_evaluate_checkpoints_saves_comparison(tmp_path):
    checkpoint_dir = tmp_path / "checkpoints"
    output_dir = tmp_path / "evaluation"

    checkpoint_dir.mkdir()

    scaler_mean = np.zeros(11, dtype=np.float32)
    scaler_scale = np.ones(11, dtype=np.float32)

    # Save small, untrained models for software testing only.
    baseline = VAE()
    physics_model = PhysicsInformedVAE(
        scaler_mean=scaler_mean,
        scaler_scale=scaler_scale,
    )

    torch.save(
        baseline.state_dict(),
        checkpoint_dir / "baseline_vae.pt",
    )
    torch.save(
        physics_model.state_dict(),
        checkpoint_dir / "physics_informed_vae.pt",
    )

    metadata = {
        "scaler_mean": scaler_mean.tolist(),
        "scaler_scale": scaler_scale.tolist(),
    }

    with (checkpoint_dir / "scaler_metadata.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metadata, file)

    rng = np.random.default_rng(42)

    background = rng.normal(
        loc=0.0, scale=1.0, size=(20, 11)
    ).astype(np.float32)

    signal = rng.normal(
        loc=1.0, scale=1.0, size=(5, 11)
    ).astype(np.float32)

    results = evaluate_checkpoints(
        x_background_test=background,
        x_signal_test=signal,
        checkpoint_dir=checkpoint_dir,
        output_dir=output_dir,
    )

    assert set(results) == {
        "baseline_vae",
        "physics_informed_vae",
    }

    for model_name in results:
        assert "roc_auc" in results[model_name]
        assert "pr_auc" in results[model_name]
        assert "signal_efficiency_at_1pct_fpr" in results[model_name]
        assert "signal_efficiency_at_5pct_fpr" in results[model_name]
        assert results[model_name]["n_events"] == 25

    assert (output_dir / "evaluation_metrics.json").exists()
    assert (output_dir / "anomaly_scores.npz").exists()
