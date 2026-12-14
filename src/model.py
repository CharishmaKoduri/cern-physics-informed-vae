"""Physics-informed beta-VAE, MC-dropout scoring, and Isolation Forest baseline."""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from sklearn.ensemble import IsolationForest


class PhysicsInformedBetaVAE(nn.Module):
    def __init__(
            self,
            input_dim=11,
            latent_dim=4,
            hidden_dim=64,
            dropout=0.15):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, input_dim))

    def encode(self, x):
        h = self.encoder(x)
        return self.mu(h), torch.clamp(self.logvar(h), -12, 8)

    def reparameterize(self, mu, logvar):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar

    @staticmethod
    def loss_function(x, recon, mu, logvar, beta=1.0, physics_weight=0.1):
        if not all(torch.isfinite(t).all() for t in (x, recon, mu, logvar)):
            raise ValueError("Non-finite tensor encountered in VAE loss.")
        recon_loss = torch.mean(torch.sum((x - recon)**2, dim=1))
        kl = -0.5 * torch.mean(torch.sum(1 + logvar -
                                         mu.pow(2) - logvar.exp(), dim=1))
        # balance_x and balance_y are the final two normalized features.
        physics = torch.mean(torch.sum(recon[:, -2:]**2, dim=1))
        total = recon_loss + beta * kl + physics_weight * physics
        return total, {"reconstruction": recon_loss.detach(
        ), "kl": kl.detach(), "physics": physics.detach()}

    def mc_dropout_scores(self, x, passes=40, batch_size=1024):
        """Return mean and std of stochastic reconstruction scores."""
        if passes < 2:
            raise ValueError("passes must be >= 2 for uncertainty estimation.")
        self.train()  # keep dropout active; no gradients are calculated.
        all_means, all_stds = [], []
        with torch.no_grad():
            for start in range(0, len(x), batch_size):
                xb = torch.as_tensor(x[start:start + batch_size],
                                     dtype=torch.float32,
                                     device=next(self.parameters()).device)
                draws = []
                for _ in range(passes):
                    recon, _, _ = self(xb)
                    draws.append(torch.mean(
                        (xb - recon)**2, dim=1).cpu().numpy())
                stack = np.stack(draws)
                all_means.append(stack.mean(axis=0))
                all_stds.append(stack.std(axis=0, ddof=1))
        self.eval()
        return np.concatenate(all_means), np.concatenate(all_stds)


class IsolationForestBaseline:
    def __init__(self, contamination=0.05, random_state=7):
        self.estimator = IsolationForest(
            n_estimators=300,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1
        )

    def fit(self, x):
        self.estimator.fit(x)
        return self

    def score_samples(self, x):
        return -self.estimator.score_samples(x)
