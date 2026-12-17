
import awkward as ak
import numpy as np
import pytest

from src.event_selection import select_jets


def test_tight_id_and_kinematic_selection():
    pt = ak.Array([[40, 25, 18, 50]])
    eta = ak.Array([[0.5, 1.0, 2.0, 2.6]])
    jet_id = ak.Array([[2, 6, 0, 2]])

    jet_mask, event_mask = select_jets(pt, eta, jet_id)

    assert ak.to_list(jet_mask) == [[True, True, False, False]]
    assert ak.to_list(event_mask) == [True]


def test_event_fails_minimum_jet_requirement():
    pt = ak.Array([[40, 25], [50]])
    eta = ak.Array([[0.5, 1.0], [0.2]])
    jet_id = ak.Array([[2, 0], [6]])

    _, event_mask = select_jets(pt, eta, jet_id)

    assert ak.to_list(event_mask) == [False, False]


def test_empty_events_are_handled():
    pt = ak.Array([[], [40, 30]])
    eta = ak.Array([[], [0.5, 1.0]])
    jet_id = ak.Array([[], [2, 6]])

    jet_mask, event_mask = select_jets(pt, eta, jet_id)

    assert ak.to_list(jet_mask) == [[], [True, True]]
    assert ak.to_list(event_mask) == [False, True]


def test_selection_thresholds_are_strict():
    pt = ak.Array([[15, 20, 30]])
    eta = ak.Array([[0.5, 2.4, 0.5]])
    jet_id = ak.Array([[2, 2, 2]])

    jet_mask, _ = select_jets(pt, eta, jet_id)

    assert ak.to_list(jet_mask) == [[False, False, True]]


def test_invalid_selection_parameters_raise_errors():
    pt = ak.Array([[40]])
    eta = ak.Array([[0.5]])
    jet_id = ak.Array([[2]])

    with pytest.raises(ValueError):
        select_jets(pt, eta, jet_id, pt_min=-1)

    with pytest.raises(ValueError):
        select_jets(pt, eta, jet_id, eta_max=0)

    with pytest.raises(ValueError):
        select_jets(pt, eta, jet_id, min_jets=0)
