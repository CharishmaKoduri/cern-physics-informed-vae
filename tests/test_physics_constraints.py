
import pytest
import torch

from src.physics_constraints import physics_constraint_loss


def valid_features():
    return torch.tensor(
        [[4.0, 500.0, 80.0, 200.0, 150.0,
          60.0, 1.2, 0.5, 1.1, 0.1, -0.2]],
        dtype=torch.float32,
    )


def test_valid_physical_features_have_zero_penalty():
    loss = physics_constraint_loss(valid_features())
    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(0.0)


def test_negative_kinematic_features_are_penalized():
    features = valid_features()
    features[0, 1] = -10.0
    assert physics_constraint_loss(features).item() > 0


def test_sphericity_outside_physical_range_is_penalized():
    features = valid_features()
    features[0, 7] = 1.5
    assert physics_constraint_loss(features).item() > 0


def test_ht_relationship_is_penalized():
    features = valid_features()
    features[0, 1] = 300.0
    assert physics_constraint_loss(features).item() > 0


def test_leading_pt_ordering_is_penalized():
    features = valid_features()
    features[0, 3] = 100.0
    features[0, 4] = 200.0
    assert physics_constraint_loss(features).item() > 0


def test_minimum_object_multiplicity_is_penalized():
    features = valid_features()
    features[0, 0] = 1.0
    assert physics_constraint_loss(features).item() > 0


def test_balance_components_can_be_negative():
    features = valid_features()
    features[0, 9] = -0.8
    features[0, 10] = -0.4
    assert physics_constraint_loss(features).item() == pytest.approx(0.0)


def test_physics_penalty_supports_gradients():
    features = valid_features()
    features[0, 1] = 300.0
    features.requires_grad_()

    loss = physics_constraint_loss(features)
    loss.backward()

    assert features.grad is not None
    assert torch.isfinite(features.grad).all()


def test_invalid_feature_dimension_raises_error():
    with pytest.raises(ValueError, match="11 physics features"):
        physics_constraint_loss(torch.zeros((4, 10)))
