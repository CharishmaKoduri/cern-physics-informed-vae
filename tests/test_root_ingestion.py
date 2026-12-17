
"""Integration tests for NanoAOD-like ROOT ingestion."""

import awkward as ak
import numpy as np
import pytest
import uproot

from src.data_loader import load_root_events, FEATURE_NAMES


@pytest.fixture
def root_fixture(tmp_path):
    """Generate a temporary NanoAOD-like ROOT file for testing."""
    root_path = tmp_path / "nanoaod_like.root"

    events = {
        "Jet_pt": ak.Array([
            [100.0, 50.0],
            [80.0, 40.0, 25.0],
            [60.0],
            [],
        ]),
        "Jet_eta": ak.Array([
            [0.5, -0.5],
            [1.0, -1.0, 0.2],
            [0.3],
            [],
        ]),
        "Jet_phi": ak.Array([
            [0.0, np.pi],
            [0.5, -0.5, 1.0],
            [2.0],
            [],
        ]),
        "Jet_mass": ak.Array([
            [10.0, 8.0],
            [12.0, 7.0, 5.0],
            [6.0],
            [],
        ]),
        "Jet_jetId": ak.Array([
            [2, 6],
            [2, 2, 2],
            [2],
            [],
        ]),
        "MET_pt": np.array([30.0, 45.0, 20.0, 10.0]),
        "MET_phi": np.array([-1.0, 2.0, -2.0, 0.0]),
    }

    with uproot.recreate(root_path) as root_file:
        root_file["Events"] = events

    return str(root_path)


def test_load_root_events_from_fixture(root_fixture):
    features, labels = load_root_events(root_fixture)

    assert features.shape == (4, len(FEATURE_NAMES))
    assert labels.shape == (4,)
    assert np.all(labels == -1)
    assert np.all(np.isfinite(features))

    np.testing.assert_array_equal(
        features[:, 0],
        np.array([2, 3, 1, 0]),
    )

    np.testing.assert_allclose(
        features[:, 3],
        np.array([100.0, 80.0, 60.0, 0.0]),
    )

    np.testing.assert_allclose(
        features[:, 4],
        np.array([50.0, 40.0, 0.0, 0.0]),
    )

    np.testing.assert_allclose(
        features[:, 2],
        np.array([30.0, 45.0, 20.0, 10.0]),
    )


def test_missing_met_branches_raise_error(tmp_path):
    invalid_root = tmp_path / "missing_met.root"

    with uproot.recreate(invalid_root) as root_file:
        root_file["Events"] = {
            "Jet_pt": ak.Array([[50.0, 30.0]]),
            "Jet_eta": ak.Array([[0.2, -0.2]]),
            "Jet_phi": ak.Array([[0.5, -0.5]]),
            "Jet_mass": ak.Array([[5.0, 4.0]]),
        }

    with pytest.raises(KeyError, match="Missing MET information"):
        load_root_events(str(invalid_root))


def test_max_events_limits_root_entries(root_fixture):
    features, labels = load_root_events(
        root_fixture,
        max_events=2,
    )

    assert features.shape == (2, len(FEATURE_NAMES))
    assert labels.shape == (2,)
    assert np.all(labels == -1)


def test_empty_object_events_have_zero_undefined_features(root_fixture):
    features, _ = load_root_events(root_fixture)

    # The fourth fixture event contains no jets.
    assert features[3, 0] == 0.0
    assert features[3, 7] == 0.0  # Sphericity
    np.testing.assert_allclose(features[3, 9:11], [0.0, 0.0])  # Balance x/y


def test_uses_complete_puppimet_pair_when_standard_met_is_incomplete(tmp_path):
    root_path = tmp_path / "puppimet_fallback.root"

    events = {
        "Jet_pt": ak.Array([[40.0]]),
        "Jet_eta": ak.Array([[0.2]]),
        "Jet_phi": ak.Array([[0.1]]),
        "Jet_mass": ak.Array([[5.0]]),
        "MET_pt": np.array([999.0]),
        "PuppiMET_pt": np.array([30.0]),
        "PuppiMET_phi": np.array([0.5]),
    }

    with uproot.recreate(root_path) as root_file:
        root_file["Events"] = events

    features, _ = load_root_events(str(root_path))

    assert features.shape == (1, len(FEATURE_NAMES))
    assert features[0, 2] == pytest.approx(30.0)


def test_rejects_mismatched_met_branches(tmp_path):
    root_path = tmp_path / "mismatched_met.root"

    events = {
        "Jet_pt": ak.Array([[40.0]]),
        "Jet_eta": ak.Array([[0.2]]),
        "Jet_phi": ak.Array([[0.1]]),
        "Jet_mass": ak.Array([[5.0]]),
        "MET_pt": np.array([30.0]),
        "PuppiMET_phi": np.array([0.5]),
    }

    with uproot.recreate(root_path) as root_file:
        root_file["Events"] = events

    with pytest.raises(KeyError, match="Missing MET information"):
        load_root_events(str(root_path))


def test_root_loader_applies_jet_selection(root_fixture):
    from src.data_loader import load_root_events

    features, labels = load_root_events(
        str(root_fixture),
        apply_jet_selection=True,
    )

    assert features.ndim == 2
    assert features.shape[1] == 11
    assert len(features) == len(labels)
    assert np.all(np.isfinite(features))
    assert np.all(labels == -1)
    assert np.all(features[:, 0] >= 2)


def test_root_loader_rejects_selection_without_jet_id(tmp_path):
    root_path = tmp_path / "missing_jet_id.root"

    events = {
        "Jet_pt": ak.Array([[50.0, 30.0]]),
        "Jet_eta": ak.Array([[0.2, -0.2]]),
        "Jet_phi": ak.Array([[0.5, -0.5]]),
        "Jet_mass": ak.Array([[5.0, 4.0]]),
        "MET_pt": np.array([30.0]),
        "MET_phi": np.array([-1.0]),
    }

    with uproot.recreate(root_path) as root_file:
        root_file["Events"] = events

    with pytest.raises(KeyError, match="Jet_jetId"):
        load_root_events(
            str(root_path),
            apply_jet_selection=True,
        )
