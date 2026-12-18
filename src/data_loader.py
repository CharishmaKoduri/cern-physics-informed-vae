"""ROOT ingestion and a deterministic, explicitly labelled development simulator."""
from __future__ import annotations

from typing import Optional
from src.event_selection import select_jets
import awkward as ak
import numpy as np
import uproot

FEATURE_NAMES = [
    "n_objects", "ht", "met", "leading_pt", "subleading_pt",
    "leading_pair_mass", "delta_r", "sphericity", "mean_abs_eta",
    "balance_x", "balance_y",
]


def _first_existing(tree, candidates):
    """Return the first available branch from a list of candidates."""
    keys = set(tree.keys())
    for name in candidates:
        if name in keys:
            return name
    return None


def load_root_events(
    uri: str,
    tree_name: str = "Events",
    max_events: Optional[int] = 100_000,
    apply_jet_selection: bool = False,
    entry_start: int = 0,
):
    """Load NanoAOD-like ROOT events using Uproot and Awkward.

    Supported object collections: Jet_* preferentially, then Muon_*.

    Optional jet selection is applied only to Jet_* collections.

    Returns:
        features: Float32 array with shape (N, 11).
        labels: Int8 array filled with -1 (unlabelled real events).
    """

    if entry_start < 0:
        raise ValueError("entry_start must be non-negative.")

    if max_events is not None and max_events < 1:
        raise ValueError("max_events must be positive or None.")

    with uproot.open(uri) as root_file:
        if tree_name not in root_file:
            raise KeyError(
                f"Tree {tree_name!r} not found. "
                f"Available: {root_file.keys()}"
            )

        tree = root_file[tree_name]

        prefix = "Jet" if _first_existing(tree, ["Jet_pt"]) else "Muon"

        pt_key = _first_existing(tree, [f"{prefix}_pt"])
        eta_key = _first_existing(tree, [f"{prefix}_eta"])
        phi_key = _first_existing(tree, [f"{prefix}_phi"])
        mass_key = _first_existing(tree, [f"{prefix}_mass"])

        if not all([pt_key, eta_key, phi_key]):
            raise KeyError(
                "Expected Jet_pt/eta/phi or Muon_pt/eta/phi branches."
            )

        met_pairs = [
            ("MET_pt", "MET_phi"),
            ("PuppiMET_pt", "PuppiMET_phi"),
        ]

        met_pt_key = None
        met_phi_key = None

        for pt_name, phi_name in met_pairs:
            if (
                _first_existing(tree, [pt_name])
                and _first_existing(tree, [phi_name])
            ):
                met_pt_key = pt_name
                met_phi_key = phi_name
                break

        if not met_pt_key or not met_phi_key:
            raise KeyError(
                "Missing MET information. Expected a matching pair of "
                "MET_pt/MET_phi or PuppiMET_pt/PuppiMET_phi branches."
            )

        jet_id_key = None

        if apply_jet_selection and prefix == "Jet":
            jet_id_key = _first_existing(tree, ["Jet_jetId"])

            if not jet_id_key:
                raise KeyError(
                    "Jet selection requested, but Jet_jetId is missing."
                )

        branches = [
            pt_key, eta_key, phi_key,
            met_pt_key, met_phi_key,
        ]

        if mass_key:
            branches.append(mass_key)

        if jet_id_key:
            branches.append(jet_id_key)

        entry_stop = (
            None if max_events is None
            else entry_start + max_events
        )

        arrays = tree.arrays(
            branches,
            entry_start=entry_start,
            entry_stop=entry_stop,
            library="ak",
        )

    pt = arrays[pt_key]
    eta = arrays[eta_key]
    phi = arrays[phi_key]
    mass = arrays[mass_key] if mass_key else ak.zeros_like(pt)

    met = arrays[met_pt_key]
    met_phi = arrays[met_phi_key]

    if jet_id_key:
        jet_mask, event_mask = select_jets(
            pt,
            eta,
            arrays[jet_id_key],
        )

        # Filter individual jets first.
        pt = pt[jet_mask]
        eta = eta[jet_mask]
        phi = phi[jet_mask]
        mass = mass[jet_mask]

        # Then retain only events passing the multiplicity requirement.
        pt = pt[event_mask]
        eta = eta[event_mask]
        phi = phi[event_mask]
        mass = mass[event_mask]

        met = met[event_mask]
        met_phi = met_phi[event_mask]

    features = build_event_features(
        pt, eta, phi, mass, met, met_phi
    )

    labels = np.full(len(features), -1, dtype=np.int8)

    return features, labels


def build_event_features(pt, eta, phi, mass, met, met_phi):
    """Construct fixed-size event features from jagged Awkward collections."""
    pt = ak.fill_none(pt, 0.0)
    eta = ak.fill_none(eta, 0.0)
    phi = ak.fill_none(phi, 0.0)
    mass = ak.fill_none(mass, 0.0)

    n = ak.num(pt, axis=1)
    ht = ak.sum(pt, axis=1)

    # Sort objects by descending pT while preserving their properties.
    order = ak.argsort(pt, axis=1, ascending=False)

    pt = pt[order]
    eta = eta[order]
    phi = phi[order]
    mass = mass[order]

    lead = ak.fill_none(ak.firsts(pt), 0.0)
    sub = ak.fill_none(ak.firsts(pt[:, 1:]), 0.0)

    # Select the two highest-pT objects.
    p0, p1 = ak.pad_none(pt, 2, axis=1)[:, 0], ak.pad_none(
        pt, 2, axis=1
    )[:, 1]

    e0, e1 = ak.pad_none(eta, 2, axis=1)[:, 0], ak.pad_none(
        eta, 2, axis=1
    )[:, 1]

    f0, f1 = ak.pad_none(phi, 2, axis=1)[:, 0], ak.pad_none(
        phi, 2, axis=1
    )[:, 1]

    m0, m1 = ak.pad_none(mass, 2, axis=1)[:, 0], ak.pad_none(
        mass, 2, axis=1
    )[:, 1]

    p0, p1 = [ak.fill_none(x, 0.0) for x in (p0, p1)]
    e0, e1 = [ak.fill_none(x, 0.0) for x in (e0, e1)]
    f0, f1 = [ak.fill_none(x, 0.0) for x in (f0, f1)]
    m0, m1 = [ak.fill_none(x, 0.0) for x in (m0, m1)]

    # Angular separation.
    dphi = np.arctan2(
        np.sin(f0 - f1),
        np.cos(f0 - f1),
    )
    dr = np.sqrt((e0 - e1) ** 2 + dphi ** 2)

    # Leading-pair invariant mass.
    energy0 = np.sqrt((p0 * np.cosh(e0)) ** 2 + m0 ** 2)
    energy1 = np.sqrt((p1 * np.cosh(e1)) ** 2 + m1 ** 2)

    px = p0 * np.cos(f0) + p1 * np.cos(f1)
    py = p0 * np.sin(f0) + p1 * np.sin(f1)
    pz = p0 * np.sinh(e0) + p1 * np.sinh(e1)

    mass2 = (
        (energy0 + energy1) ** 2
        - px ** 2
        - py ** 2
        - pz ** 2
    )

    pair_mass = np.sqrt(ak.where(mass2 > 0, mass2, 0.0))

    # Normalized transverse momentum balance residual.
    sum_px = ak.sum(pt * np.cos(phi), axis=1)
    sum_py = ak.sum(pt * np.sin(phi), axis=1)

    scale = ht + met + 1e-6

    bx = ak.where(
        n > 0,
        (sum_px + met * np.cos(met_phi)) / scale,
        0.0,
    )
    by = ak.where(
        n > 0,
        (sum_py + met * np.sin(met_phi)) / scale,
        0.0,
    )

    # Mean absolute pseudorapidity.
    mean_eta = ak.where(
        n > 0,
        ak.sum(abs(eta), axis=1) / (n + 1e-9),
        0.0,
    )

    # Two-dimensional transverse sphericity.
    xx = ak.sum((pt * np.cos(phi)) ** 2, axis=1)
    yy = ak.sum((pt * np.sin(phi)) ** 2, axis=1)
    xy = ak.sum(pt ** 2 * np.sin(phi) * np.cos(phi), axis=1)

    trace = xx + yy + 1e-9

    discriminant = np.sqrt(
        ak.where(
            (xx - yy) ** 2 + 4 * xy ** 2 > 0,
            (xx - yy) ** 2 + 4 * xy ** 2,
            0,
        )
    )

    lambda_min = (trace - discriminant) / (2 * trace)

    sphericity = ak.where(
        n > 0,
        2 * ak.where(lambda_min > 0, lambda_min, 0.0),
        0.0,
    )

    columns = [
        n,
        ht,
        met,
        lead,
        sub,
        pair_mass,
        dr,
        sphericity,
        mean_eta,
        bx,
        by,
    ]

    output = np.column_stack([
        ak.to_numpy(ak.fill_none(column, 0.0))
        for column in columns
    ]).astype(np.float32)

    return sanitize_features(output)


def sanitize_features(x):
    """Validate feature dimensions and replace non-finite values."""
    x = np.asarray(x, dtype=np.float32)

    if x.ndim != 2 or x.shape[1] != len(FEATURE_NAMES):
        raise ValueError(
            f"Expected shape (N, {len(FEATURE_NAMES)}), got {x.shape}"
        )

    return np.nan_to_num(
        x,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


def simulate_events(n_background=12_000, n_signal=1_000, seed=7):
    """Generate a toy development sample; this is not CERN detector data."""
    rng = np.random.default_rng(seed)

    def sample(n, signal):
        nobj = rng.integers(2, 7, n)

        pt = rng.exponential(
            52 if signal else 38,
            (n, 6),
        ) + 5

        pt *= np.arange(6)[None, :] < nobj[:, None]

        eta = rng.normal(0, 1.0, (n, 6))

        ht = pt.sum(axis=1)
        lead = np.max(pt, axis=1)

        sorted_pt = np.sort(pt, axis=1)
        sub = sorted_pt[:, -2]

        # Toy resonance-like feature, not a real particle signal.
        mass = rng.normal(
            91.2 if signal else 65.0,
            4.0 if signal else 28.0,
            n,
        )

        dr = rng.uniform(0.2, 3.5, n)
        met = rng.exponential(25, n)
        sphericity = rng.uniform(0.05, 0.95, n)

        mask = np.arange(6)[None, :] < nobj[:, None]

        mean_eta = (
            np.sum(np.abs(eta) * mask, axis=1) / nobj
        )

        # Bounded toy momentum-balance residual.
        bx = rng.normal(0, 0.035, n)
        by = rng.normal(0, 0.035, n)

        return np.column_stack([
            nobj,
            ht,
            met,
            lead,
            sub,
            mass,
            dr,
            sphericity,
            mean_eta,
            bx,
            by,
        ])

    background = sample(n_background, False)
    signal = sample(n_signal, True)

    features = sanitize_features(
        np.vstack([background, signal])
    )

    labels = np.concatenate([
        np.zeros(n_background, dtype=np.int8),
        np.ones(n_signal, dtype=np.int8),
    ])

    order = np.random.default_rng(seed + 1).permutation(len(labels))

    return features[order], labels[order]
