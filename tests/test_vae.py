
import torch

from src.vae import VAE, vae_loss


def test_vae_forward_shapes():
    model = VAE(input_dim=11, hidden_dim=32, latent_dim=4)
    x = torch.randn(16, 11)

    reconstruction, mu, logvar = model(x)

    assert reconstruction.shape == (16, 11)
    assert mu.shape == (16, 4)
    assert logvar.shape == (16, 4)


def test_vae_loss_is_finite():
    model = VAE()
    x = torch.randn(16, 11)

    reconstruction, mu, logvar = model(x)
    total, reconstruction_loss, kl_loss = vae_loss(
        reconstruction, x, mu, logvar
    )

    assert torch.isfinite(total)
    assert torch.isfinite(reconstruction_loss)
    assert torch.isfinite(kl_loss)


def test_vae_reparameterization():
    model = VAE()
    mu = torch.zeros(8, 4)
    logvar = torch.zeros(8, 4)

    z = model.reparameterize(mu, logvar)

    assert z.shape == (8, 4)
    assert not torch.equal(z, mu)


def test_physics_consistency_loss_is_zero_for_exact_reconstruction():
    import torch
    from src.vae import PhysicsInformedVAE

    mean = torch.zeros(11)
    scale = torch.ones(11)

    model = PhysicsInformedVAE(mean, scale)

    x = torch.tensor([[
        4.0, 500.0, 80.0, 200.0, 150.0,
        60.0, 1.2, 0.5, 1.1, 0.1, -0.2,
    ]])

    _, mu, logvar = model(x)

    _, parts = model.loss_function(
        x, x, mu, logvar, physics_weight=0.1
    )

    assert parts["consistency"].item() == 0.0


def test_physics_consistency_loss_penalizes_distorted_relationship():
    import torch
    from src.vae import PhysicsInformedVAE

    mean = torch.zeros(11)
    scale = torch.ones(11)

    model = PhysicsInformedVAE(mean, scale)

    x = torch.tensor([[
        4.0, 500.0, 80.0, 200.0, 150.0,
        60.0, 1.2, 0.5, 1.1, 0.1, -0.2,
    ]])

    reconstruction = x.clone()
    reconstruction[:, 1] = 400.0

    _, mu, logvar = model(x)

    _, parts = model.loss_function(
        x, reconstruction, mu, logvar, physics_weight=0.1
    )

    assert parts["consistency"].item() > 0.0
