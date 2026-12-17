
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
