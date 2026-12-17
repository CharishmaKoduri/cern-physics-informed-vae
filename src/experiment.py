
"""Controlled baseline VAE versus physics-informed VAE experiment."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.trainer import set_seed, train_vae
from src.vae import VAE, PhysicsInformedVAE


def run_comparison(
    x_train,
    x_val,
    scaler_mean,
    scaler_scale,
    output_dir="results",
    seed=7,
    epochs=30,
    batch_size=256,
    lr=1e-3,
    beta=1.0,
    physics_weight=0.1,
    patience=6,
    device=None,
):
    """Train, save and compare baseline and physics-informed VAEs."""
    x_train = np.asarray(x_train, dtype=np.float32)
    x_val = np.asarray(x_val, dtype=np.float32)
    scaler_mean = np.asarray(scaler_mean, dtype=np.float32).flatten()
    scaler_scale = np.asarray(scaler_scale, dtype=np.float32).flatten()

    if x_train.ndim != 2 or x_val.ndim != 2:
        raise ValueError("Training and validation data must be 2D.")

    if x_train.shape[1] != 11 or x_val.shape[1] != 11:
        raise ValueError("Expected 11 input features.")

    if len(x_train) < 1 or len(x_val) < 1:
        raise ValueError("Training and validation data cannot be empty.")

    if not np.isfinite(x_train).all() or not np.isfinite(x_val).all():
        raise ValueError("Input data contains non-finite values.")

    if scaler_mean.size != 11 or scaler_scale.size != 11:
        raise ValueError("Scaler parameters must contain 11 features.")

    if (
        not np.isfinite(scaler_mean).all()
        or not np.isfinite(scaler_scale).all()
        or np.any(scaler_scale <= 0)
    ):
        raise ValueError("Scaler parameters must be finite with positive scales.")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    model_factories = {
        "baseline_vae": lambda: VAE(),
        "physics_informed_vae": lambda: PhysicsInformedVAE(
            scaler_mean=scaler_mean,
            scaler_scale=scaler_scale,
        ),
    }

    all_histories = {}

    for model_name, model_factory in model_factories.items():
        set_seed(seed)
        model = model_factory()
        history = train_vae(
            model=model,
            x_train=x_train,
            x_val=x_val,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            beta=beta,
            physics_weight=(
                0.0 if model_name == "baseline_vae"
                else physics_weight
            ),
            patience=patience,
            device=device,
        )

        all_histories[model_name] = history

        checkpoint_path = output_path / f"{model_name}.pt"
        torch.save(model.state_dict(), checkpoint_path)

    with (output_path / "training_histories.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(all_histories, file, indent=2)

    metadata = {
        "feature_count": 11,
        "scaler_mean": scaler_mean.tolist(),
        "scaler_scale": scaler_scale.tolist(),
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "beta": beta,
        "physics_weight": physics_weight,
        "patience": patience,
    }

    with (output_path / "scaler_metadata.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=2)

    return all_histories
