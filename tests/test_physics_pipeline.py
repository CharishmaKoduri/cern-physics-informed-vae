import numpy as np
import awkward as ak
import pytest
import torch
from src.physics_features import four_vector, invariant_mass, delta_phi, delta_r, transverse_sphericity, apply_kinematic_cuts
from src.model import PhysicsInformedBetaVAE
from src.data_loader import (
    simulate_events,
    sanitize_features,
    build_event_features,
)


def test_four_vector_invariant_mass_rest_frame():
    p4 = four_vector(np.array([0.0]), np.array(
        [0.0]), np.array([0.0]), np.array([91.2]))
    assert invariant_mass(p4)[0] == pytest.approx(91.2)


def test_lorentz_invariant_mass_under_boost():
    # Two-body system: mass computed from the summed four-vector is invariant.
    p1 = four_vector(np.array([40.]), np.array(
        [0.3]), np.array([0.2]), np.array([0.105]))[0]
    p2 = four_vector(np.array([35.]), np.array(
        [-0.4]), np.array([2.1]), np.array([0.105]))[0]
    total = p1 + p2
    m0 = invariant_mass(total)
    beta = 0.35
    gamma = 1 / np.sqrt(1 - beta**2)
    boosted = total.copy()
    boosted[0] = gamma * (total[0] - beta * total[3])
    boosted[3] = gamma * (total[3] - beta * total[0])
    assert invariant_mass(boosted) == pytest.approx(m0, rel=1e-6)


def test_delta_phi_wraps_boundary():
    assert abs(delta_phi(np.pi - 0.01, -np.pi + 0.01)) == pytest.approx(0.02)


def test_delta_r_nonnegative():
    assert delta_r(0.0, 0.0, 1.0, 1.0) == pytest.approx(np.sqrt(2))


def test_transverse_sphericity_is_bounded():
    s = transverse_sphericity(
        np.array([[10., 10.]]), np.array([[0., np.pi / 2]]))
    assert 0 <= s[0] <= 1


def test_kinematic_cuts():
    mask = apply_kinematic_cuts(
        np.array([10., 25., 50.]), np.array([0., 1., 3.]))
    assert mask.tolist() == [False, True, False]


def test_vae_forward_and_loss_are_finite():
    model = PhysicsInformedBetaVAE(input_dim=11, latent_dim=3)
    x = torch.randn(8, 11)
    recon, mu, logvar = model(x)
    loss, parts = model.loss_function(
        x, recon, mu, logvar, beta=1.0, physics_weight=.2)
    assert recon.shape == x.shape and mu.shape == (8, 3)
    assert torch.isfinite(loss) and all(torch.isfinite(v)
                                        for v in parts.values())


def test_nan_inf_guard_and_simulator_shapes():
    x, y = simulate_events(100, 20, seed=3)
    assert x.shape == (120, 11) and y.shape == (120,)
    dirty = np.array([[np.nan, np.inf, -np.inf] + [0.] * 8], dtype=np.float32)
    clean = sanitize_features(dirty)
    assert np.isfinite(clean).all()


def test_leading_object_features_are_independent_of_input_order():
    # Same two objects, supplied in different input orders.
    pt_a = ak.Array([[20.0, 100.0]])
    eta_a = ak.Array([[0.0, 1.0]])
    phi_a = ak.Array([[0.0, 1.5]])
    mass_a = ak.Array([[0.0, 0.0]])
    pt_b = ak.Array([[100.0, 20.0]])
    eta_b = ak.Array([[1.0, 0.0]])
    phi_b = ak.Array([[1.5, 0.0]])
    mass_b = ak.Array([[0.0, 0.0]])
    met = ak.Array([30.0])
    met_phi = ak.Array([-1.0])
    features_a = build_event_features(
        pt_a, eta_a, phi_a, mass_a, met, met_phi
    )
    features_b = build_event_features(
        pt_b, eta_b, phi_b, mass_b, met, met_phi
    )
    # Leading and subleading pT must be correctly identified.
    assert features_a[0, 3] == pytest.approx(100.0)
    assert features_a[0, 4] == pytest.approx(20.0)
    # Reordering the input must not change the extracted features.
    np.testing.assert_allclose(
        features_a,
        features_b,
        rtol=1e-5,
        atol=1e-5,
    )


def test_transverse_balance_is_zero_for_balanced_event():
    # Two back-to-back objects with equal transverse momentum.
    pt = ak.Array([[50.0, 50.0]])
    eta = ak.Array([[0.0, 0.0]])
    phi = ak.Array([[0.0, np.pi]])
    mass = ak.Array([[0.0, 0.0]])
    # No missing transverse momentum.
    met = ak.Array([0.0])
    met_phi = ak.Array([0.0])
    features = build_event_features(
        pt, eta, phi, mass, met, met_phi
    )
    # The vector sum of the two objects should vanish.
    assert features[0, 9] == pytest.approx(0.0, abs=1e-5)
    assert features[0, 10] == pytest.approx(0.0, abs=1e-5)
