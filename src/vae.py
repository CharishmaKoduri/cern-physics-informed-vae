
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
        encoded = self.encoder(x)
        return self.fc_mu(encoded), self.fc_logvar(encoded)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z: torch.Tensor):
        return self.decoder(z)

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encode(x)
        reconstruction = self.decode(self.reparameterize(mu, logvar))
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
        reconstruction_loss = nn.functional.mse_loss(
            reconstruction, x, reduction="mean"
        )

        kl_divergence = -0.5 * torch.mean(
            torch.sum(
                1 + logvar - mu.pow(2) - logvar.exp(),
                dim=1,
            )
        )

        physics_loss = torch.zeros((), dtype=x.dtype, device=x.device)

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


def vae_loss(reconstruction, x, mu, logvar):
    reconstruction_loss = nn.functional.mse_loss(
        reconstruction, x, reduction="mean"
    )

    kl_divergence = -0.5 * torch.mean(
        torch.sum(
            1 + logvar - mu.pow(2) - logvar.exp(),
            dim=1,
        )
    )

    return (
        reconstruction_loss + kl_divergence,
        reconstruction_loss,
        kl_divergence,
    )


class PhysicsInformedVAE(VAE):
    """VAE with physical-domain and kinematic-consistency losses."""

    def __init__(
        self,
        scaler_mean,
        scaler_scale,
        input_dim: int = 11,
        hidden_dim: int = 32,
        latent_dim: int = 4,
    ):
        super().__init__(input_dim, hidden_dim, latent_dim)

        mean = torch.as_tensor(scaler_mean, dtype=torch.float32).flatten()
        scale = torch.as_tensor(scaler_scale, dtype=torch.float32).flatten()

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
        base_loss, loss_parts = super().loss_function(
            x,
            reconstruction,
            mu,
            logvar,
            beta=beta,
            physics_weight=0.0,
        )

        original_physical = x * self.scaler_scale + self.scaler_mean
        reconstructed_physical = (
            reconstruction * self.scaler_scale + self.scaler_mean
        )

        domain_loss = physics_constraint_loss(
            reconstructed_physical,
            feature_scale=self.scaler_scale,
        )

        # Preserve the original HT - leading-pT - subleading-pT relationship.
        original_residual = (
            original_physical[:, 1]
            - original_physical[:, 3]
            - original_physical[:, 4]
        )

        reconstructed_residual = (
            reconstructed_physical[:, 1]
            - reconstructed_physical[:, 3]
            - reconstructed_physical[:, 4]
        )

        consistency_loss = nn.functional.mse_loss(
            reconstructed_residual / self.scaler_scale[1],
            original_residual / self.scaler_scale[1],
        )

        physics_loss = domain_loss + consistency_loss
        total_loss = base_loss + physics_weight * physics_loss

        return total_loss, {
            "reconstruction": loss_parts["reconstruction"],
            "kl": loss_parts["kl"],
            "physics": physics_loss,
            "domain": domain_loss,
            "consistency": consistency_loss,
        }
