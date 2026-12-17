
"""Differentiable, scale-normalized physical constraints for CMS events."""
from __future__ import annotations

import torch


def physics_constraint_loss(
    reconstructed_physical: torch.Tensor,
    feature_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Penalize violations of physical domains and kinematic relationships.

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

    x = reconstructed_physical

    # Individual physical-domain constraints.
    nonnegative_indices = [1, 2, 3, 4, 5, 6, 8]
    nonnegative_penalty = (
        torch.relu(-x[:, nonnegative_indices])
        / feature_scale[nonnegative_indices]
    ).pow(2).mean()

    sphericity = x[:, 7]
    sphericity_penalty = (
        (torch.relu(-sphericity) / feature_scale[7]).pow(2)
        + (torch.relu(sphericity - 1.0) / feature_scale[7]).pow(2)
    ).mean()

    # Kinematic relationship 1:
    # HT must be at least the scalar sum of the two leading object pT values.
    ht_violation = torch.relu(x[:, 3] + x[:, 4] - x[:, 1])
    ht_penalty = (ht_violation / feature_scale[1]).pow(2).mean()

    # Kinematic relationship 2:
    # Leading object pT must not be smaller than subleading object pT.
    ordering_violation = torch.relu(x[:, 4] - x[:, 3])
    ordering_penalty = (
        ordering_violation / feature_scale[3]
    ).pow(2).mean()

    # Selection constraint:
    # Events in this benchmark contain at least two selected jets.
    multiplicity_violation = torch.relu(2.0 - x[:, 0])
    multiplicity_penalty = (
        multiplicity_violation / feature_scale[0]
    ).pow(2).mean()

    return (
        nonnegative_penalty
        + sphericity_penalty
        + ht_penalty
        + ordering_penalty
        + multiplicity_penalty
    )
