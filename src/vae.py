
"""Baseline and physics-informed Variational Autoencoders for CMS events."""
from __future__ import annotations

import torch
import torch.nn as nn

from src.physics_constraints import physics_constraint_loss


class VAE(nn.Module):
    """Compact VAE with an 11-feature input and 4-dimensional latent space."""

    def __init__(
        self,
        input_dim: int = 11,
        hidden_dim: int = 32,
        latent_dim: int = 4,
    ):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 16),
            nn.ReLU(),
        )

        self.fc_mu = nn.Linear(16, latent_dim)
        self.fc_logvar = nn.Linear(16, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.ReLU(),
            nn.Linear(16, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, x: torch.Tensor):
        """Map input features to latent distribution parameters."""
        encoded = self.encoder(x)
        mu = self.fc_mu(encoded)
        logvar = self.fc_logvar(encoded)
        return mu, logvar

    def reparameterize(
        self,
        mu: torch.Tensor,
        logvar: torch.Tensor,
    ):
        """Sample latent vectors using the reparameterization trick."""
        std = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(std)
        return mu + epsilon * std

    def decode(self, z: torch.Tensor):
        """Reconstruct input features from latent vectors."""
        return self.decoder(z)

    def forward(self, x: torch.Tensor):
        """Return reconstruction, mean and log-variance."""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decode(z)
        return reconstruction, mu, logvar

    def loss_function(
        self,
        x,
        reconstruction,
        mu,
        logvar,
        beta=1.0,
        physics_weight=0.0,
    ):
        """Calculate baseline VAE loss."""
        reconstruction_loss = nn.functional.mse_loss(
            reconstruction,
            x,
            reduction="mean",
        )

        kl_divergence = -0.5 * torch.mean(
            torch.sum(
                1 + logvar - mu.pow(2) - logvar.exp(),
                dim=1,
            )
        )

        physics_loss = torch.zeros(
            (),
            dtype=x.dtype,
            device=x.device,
        )

        total_loss = (
            reconstruction_loss
            + beta * kl_divergence
            + physics_weight * physics_loss
        )

        return total_loss, {
            "reconstruction": reconstruction_loss,
            "kl": kl_divergence,
            "physics": physics_loss,
        }


def vae_loss(
    reconstruction: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
):
    """Calculate reconstruction MSE plus KL divergence."""
    reconstruction_loss = nn.functional.mse_loss(
        reconstruction,
        x,
        reduction="mean",
    )

    kl_divergence = -0.5 * torch.mean(
        torch.sum(
            1 + logvar - mu.pow(2) - logvar.exp(),
            dim=1,
        )
    )

    total_loss = reconstruction_loss + kl_divergence

    return total_loss, reconstruction_loss, kl_divergence


class PhysicsInformedVAE(VAE):
    """VAE with differentiable physical-domain reconstruction constraints."""

    def __init__(
        self,
        scaler_mean,
        scaler_scale,
        input_dim: int = 11,
        hidden_dim: int = 32,
        latent_dim: int = 4,
    ):
        super().__init__(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
        )

        mean = torch.as_tensor(
            scaler_mean,
            dtype=torch.float32,
        ).flatten()

        scale = torch.as_tensor(
            scaler_scale,
            dtype=torch.float32,
        ).flatten()

        if mean.numel() != input_dim or scale.numel() != input_dim:
            raise ValueError("Scaler parameters must match input_dim.")

        if not torch.isfinite(mean).all() or not torch.isfinite(scale).all():
            raise ValueError("Scaler parameters must be finite.")

        if (scale <= 0).any():
            raise ValueError("Scaler scales must be positive.")

        self.register_buffer("scaler_mean", mean)
        self.register_buffer("scaler_scale", scale)

    def loss_function(
        self,
        x,
        reconstruction,
        mu,
        logvar,
        beta=1.0,
        physics_weight=0.1,
    ):
        """Combine standard VAE loss with physical-domain penalty."""
        base_loss, loss_parts = super().loss_function(
            x,
            reconstruction,
            mu,
            logvar,
            beta=beta,
            physics_weight=0.0,
        )

        reconstructed_physical = (
            reconstruction * self.scaler_scale
            + self.scaler_mean
        )

        physics_loss = physics_constraint_loss(
            reconstructed_physical,
            feature_scale=self.scaler_scale,
        )

        total_loss = base_loss + physics_weight * physics_loss

        return total_loss, {
            "reconstruction": loss_parts["reconstruction"],
            "kl": loss_parts["kl"],
            "physics": physics_loss,
        }
