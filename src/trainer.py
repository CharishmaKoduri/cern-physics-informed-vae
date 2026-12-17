
"""Deterministic training, early stopping and learning-rate scheduling."""
from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed=7):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_vae(
    model,
    x_train,
    x_val,
    epochs=30,
    batch_size=256,
    lr=1e-3,
    beta=1.0,
    physics_weight=0.1,
    patience=6,
    device=None,
):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(x_train, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )

    val_tensor = torch.tensor(
        x_val, dtype=torch.float32, device=device
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=1e-5
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    best, best_state, stale, history = float("inf"), None, 0, []

    for epoch in range(epochs):
        model.train()
        train_losses = []

        for (xb,) in train_loader:
            xb = xb.to(device)
            optimizer.zero_grad(set_to_none=True)

            recon, mu, logvar = model(xb)
            loss, _ = model.loss_function(
                xb, recon, mu, logvar, beta, physics_weight
            )

            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss.")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            train_losses.append(float(loss.detach().cpu()))

        model.eval()

        with torch.no_grad():
            recon, mu, logvar = model(val_tensor)
            val_loss, parts = model.loss_function(
                val_tensor, recon, mu, logvar, beta, physics_weight
            )

        val_value = float(val_loss.cpu())
        scheduler.step(val_value)

        history.append({
            "epoch": epoch + 1,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": val_value,
            "val_reconstruction": float(parts["reconstruction"].cpu()),
            "val_kl": float(parts["kl"].cpu()),
            "val_physics": float(parts["physics"].cpu()),
            "lr": optimizer.param_groups[0]["lr"],
        })

        if val_value < best - 1e-6:
            best = val_value
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return history
