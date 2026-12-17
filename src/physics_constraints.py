
"""Differentiable, scale-normalized physical constraints for CMS events."""
from __future__ import annotations

import torch


def physics_constraint_loss(
    reconstructed_physical: torch.Tensor,
    feature_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Penalize normalized violations of physical feature domains.

    Feature order:
        0: n_objects
        1: ht
        2: met
        3: leading_pt
        4: subleading_pt
        5: leading_pair_mass
        6: delta_r
        7: sphericity
        8: mean_abs_eta
        9: balance_x
        10: balance_y

    Inputs are in original physical units.
    feature_scale contains training-set standard deviations.
    """
    if reconstructed_physical.ndim != 2:
        raise ValueError("Input must be a 2D event-feature tensor.")

    if reconstructed_physical.shape[1] != 11:
        raise ValueError("Expected exactly 11 physics features.")

    if not torch.isfinite(reconstructed_physical).all():
        raise ValueError("Reconstructed features contain non-finite values.")

    if feature_scale is None:
        feature_scale = torch.ones(
            11,
            dtype=reconstructed_physical.dtype,
            device=reconstructed_physical.device,
        )
    else:
        feature_scale = torch.as_tensor(
            feature_scale,
            dtype=reconstructed_physical.dtype,
            device=reconstructed_physical.device,
        ).flatten()

    if feature_scale.numel() != 11:
        raise ValueError("Feature scales must contain 11 values.")

    if not torch.isfinite(feature_scale).all() or (feature_scale <= 0).any():
        raise ValueError("Feature scales must be finite and positive.")

    nonnegative_indices = [1, 2, 3, 4, 5, 6, 8]

    nonnegative_features = reconstructed_physical[:, nonnegative_indices]
    nonnegative_scales = feature_scale[nonnegative_indices]

    nonnegative_penalty = (
        torch.relu(-nonnegative_features) / nonnegative_scales
    ).pow(2).mean()

    sphericity = reconstructed_physical[:, 7]
    sphericity_scale = feature_scale[7]

    sphericity_penalty = (
        (torch.relu(-sphericity) / sphericity_scale).pow(2)
        + (torch.relu(sphericity - 1.0) / sphericity_scale).pow(2)
    ).mean()

    return nonnegative_penalty + sphericity_penalty
