
import numpy as np
import torch

from src.experiment import run_comparison
from src.vae import VAE, PhysicsInformedVAE


def test_saved_checkpoints_can_be_reloaded(tmp_path):
    rng = np.random.default_rng(7)

    x_train = rng.normal(size=(32, 11)).astype(np.float32)
    x_val = rng.normal(size=(12, 11)).astype(np.float32)

    mean = np.zeros(11, dtype=np.float32)
    scale = np.ones(11, dtype=np.float32)

    run_comparison(
        x_train=x_train,
        x_val=x_val,
        scaler_mean=mean,
        scaler_scale=scale,
        output_dir=tmp_path,
        epochs=2,
        batch_size=8,
        device="cpu",
    )

    baseline = VAE()
    baseline_state = torch.load(
        tmp_path / "baseline_vae.pt",
        map_location="cpu",
        weights_only=True,
    )
    baseline.load_state_dict(baseline_state)

    pi_vae = PhysicsInformedVAE(mean, scale)
    pi_state = torch.load(
        tmp_path / "physics_informed_vae.pt",
        map_location="cpu",
        weights_only=True,
    )
    pi_vae.load_state_dict(pi_state)

    assert (tmp_path / "scaler_metadata.json").exists()

    test_input = torch.randn(4, 11)

    with torch.no_grad():
        baseline_output = baseline(test_input)[0]
        pi_output = pi_vae(test_input)[0]

    assert baseline_output.shape == (4, 11)
    assert pi_output.shape == (4, 11)
