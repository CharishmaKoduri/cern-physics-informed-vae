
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
