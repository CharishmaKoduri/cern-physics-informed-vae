
"""CMS NanoAOD reconstructed-jet and event selection."""
from __future__ import annotations

import awkward as ak


DEFAULT_JET_PT_MIN = 15.0
DEFAULT_JET_ETA_MAX = 2.4
TIGHT_JET_ID_BIT = 2
DEFAULT_MIN_JETS = 2


def select_jets(
    pt,
    eta,
    jet_id,
    pt_min: float = DEFAULT_JET_PT_MIN,
    eta_max: float = DEFAULT_JET_ETA_MAX,
    min_jets: int = DEFAULT_MIN_JETS,
):
    """Build jet-level and event-level selection masks.

    Selection:
    - CMS tight jet ID (bit 1).
    - Jet pT strictly greater than pt_min.
    - Absolute pseudorapidity strictly less than eta_max.
    - At least min_jets selected jets per event.

    Returns:
        jet_mask: Jagged boolean mask for individual jets.
        event_mask: Boolean mask for events passing the multiplicity cut.
    """
    if pt_min < 0:
        raise ValueError("pt_min must be non-negative.")

    if eta_max <= 0:
        raise ValueError("eta_max must be positive.")

    if min_jets < 1:
        raise ValueError("min_jets must be at least 1.")

    tight_id = (jet_id & TIGHT_JET_ID_BIT) != 0
    jet_mask = (
        tight_id
        & (pt > pt_min)
        & (abs(eta) < eta_max)
    )

    selected_counts = ak.sum(jet_mask, axis=1)
    event_mask = selected_counts >= min_jets

    return jet_mask, event_mask
