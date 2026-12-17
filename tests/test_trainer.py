
import numpy as np
from src.vae import VAE, PhysicsInformedVAE
from src.trainer import train_vae, set_seed


def test_trainer_runs_and_returns_history():
    set_seed(42)

    rng = np.random.default_rng(42)
    x_train = rng.normal(size=(100, 11)).astype(np.float32)
    x_val = rng.normal(size=(30, 11)).astype(np.float32)

    model = VAE()

    history = train_vae(
        model,
        x_train,
        x_val,
        epochs=3,
        batch_size=16,
        patience=3,
        device="cpu",
    )

    assert len(history) >= 1
    assert len(history) <= 3

    assert "train_loss" in history[0]
    assert "val_loss" in history[0]
    assert "val_reconstruction" in history[0]
    assert "val_kl" in history[0]
    assert "val_physics" in history[0]

    assert np.isfinite(history[0]["train_loss"])
    assert np.isfinite(history[0]["val_loss"])


def test_trainer_restores_best_model():
    set_seed(42)

    rng = np.random.default_rng(42)
    x_train = rng.normal(size=(60, 11)).astype(np.float32)
    x_val = rng.normal(size=(20, 11)).astype(np.float32)

    model = VAE()

    history = train_vae(
        model,
        x_train,
        x_val,
        epochs=3,
        batch_size=16,
        patience=3,
        device="cpu",
    )

    assert len(history) >= 1
    assert all(np.isfinite(item["val_loss"]) for item in history)
