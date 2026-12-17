
import pytest
import torch

from src.physics_constraints import physics_constraint_loss


def test_valid_physical_features_have_zero_penalty():
    features = torch.tensor(
        [[
            4.0, 500.0, 80.0, 200.0, 150.0,
            60.0, 1.2, 0.5, 1.1, 0.1, -0.2,
        ]],
        dtype=torch.float32,
    )

    loss = physics_constraint_loss(features)

    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(0.0)


def test_negative_kinematic_features_are_penalized():
    features = torch.tensor(
        [[
            4.0, -10.0, -5.0, -20.0, -10.0,
            -3.0, -1.0, 0.5, -0.5, 0.1, -0.2,
        ]],
        dtype=torch.float32,
    )

    loss = physics_constraint_loss(features)

    assert loss.item() > 0


def test_sphericity_outside_physical_range_is_penalized():
    features = torch.tensor(
        [[
            4.0, 500.0, 80.0, 200.0, 150.0,
            60.0, 1.2, 1.5, 1.1, 0.1, -0.2,
        ]],
        dtype=torch.float32,
    )

    loss = physics_constraint_loss(features)

    assert loss.item() > 0


def test_balance_components_can_be_negative():
    features = torch.tensor(
        [[
            4.0, 500.0, 80.0, 200.0, 150.0,
            60.0, 1.2, 0.5, 1.1, -0.8, -0.4,
        ]],
        dtype=torch.float32,
    )

    loss = physics_constraint_loss(features)

    assert loss.item() == pytest.approx(0.0)


def test_physics_penalty_supports_gradients():
    features = torch.tensor(
        [[
            4.0, -10.0, 80.0, 200.0, 150.0,
            60.0, 1.2, 1.5, 1.1, 0.1, -0.2,
        ]],
        dtype=torch.float32,
        requires_grad=True,
    )

    loss = physics_constraint_loss(features)
    loss.backward()

    assert features.grad is not None
    assert torch.isfinite(features.grad).all()


def test_invalid_feature_dimension_raises_error():
    features = torch.zeros((4, 10))

    with pytest.raises(ValueError, match="11 physics features"):
        physics_constraint_loss(features)
