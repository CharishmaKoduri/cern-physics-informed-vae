
import numpy as np
import pytest
import torch

from src.vae import VAE, PhysicsInformedVAE


@pytest.fixture
def scaler():
    mean = np.array(
        [4.0, 500.0, 80.0, 200.0, 150.0,
         60.0, 1.2, 0.5, 1.1, 0.0, 0.0],
        dtype=np.float32,
    )
    scale = np.array(
        [1.0, 100.0, 30.0, 50.0, 40.0,
         20.0, 0.5, 0.2, 0.4, 0.3, 0.3],
        dtype=np.float32,
    )
    return mean, scale


def test_pi_vae_forward_shapes(scaler):
    mean, scale = scaler
    model = PhysicsInformedVAE(mean, scale)

    x = torch.randn(8, 11)
    reconstruction, mu, logvar = model(x)

    assert reconstruction.shape == x.shape
    assert mu.shape == (8, 4)
    assert logvar.shape == (8, 4)


def test_pi_vae_loss_contains_physics_component(scaler):
    mean, scale = scaler
    model = PhysicsInformedVAE(mean, scale)

    x = torch.randn(8, 11)
    reconstruction, mu, logvar = model(x)

    loss, parts = model.loss_function(
        x, reconstruction, mu, logvar,
        beta=1.0, physics_weight=0.1,
    )

    assert torch.isfinite(loss)
    assert "physics" in parts
    assert parts["physics"].item() >= 0


def test_pi_vae_loss_backpropagates(scaler):
    mean, scale = scaler
    model = PhysicsInformedVAE(mean, scale)

    x = torch.randn(8, 11)
    reconstruction, mu, logvar = model(x)

    loss, _ = model.loss_function(
        x, reconstruction, mu, logvar,
        physics_weight=0.1,
    )
    loss.backward()

    assert model.decoder[0].weight.grad is not None
    assert torch.isfinite(model.decoder[0].weight.grad).all()


def test_baseline_physics_loss_remains_zero():
    model = VAE()
    x = torch.randn(8, 11)

    reconstruction, mu, logvar = model(x)
    loss, parts = model.loss_function(
        x, reconstruction, mu, logvar,
        physics_weight=0.1,
    )

    assert torch.isfinite(loss)
    assert parts["physics"].item() == 0.0


def test_invalid_scaler_dimension_raises_error():
    with pytest.raises(ValueError, match="match input_dim"):
        PhysicsInformedVAE(
            scaler_mean=np.zeros(10),
            scaler_scale=np.ones(10),
        )
