"""ROOT ingestion and a deterministic, explicitly labelled development simulator."""
from __future__ import annotations
from typing import Optional
import numpy as np
import awkward as ak
import uproot

FEATURE_NAMES = [
    "n_objects", "ht", "met", "leading_pt", "subleading_pt",
    "leading_pair_mass", "delta_r", "sphericity", "mean_abs_eta",
    "balance_x", "balance_y",
]


def _first_existing(tree, candidates):
    keys = set(tree.keys())
    for name in candidates:
        if name in keys:
            return name
    return None


def load_root_events(uri: str, tree_name: str = "Events",
                     max_events: Optional[int] = 100_000):
    """Read NanoAOD-like ROOT branches with Uproot/Awkward; no CSV conversion.

    Supported object collections: Jet_* preferentially, then Muon_*. MET is
    optional. The function deliberately fails loudly when the requested ROOT
    schema is not compatible instead of silently fabricating physics objects.
    """
    with uproot.open(uri) as root_file:
        if tree_name not in root_file:
            raise KeyError(
                f"Tree {tree_name!r} not found. Available: {root_file.keys()}")
        tree = root_file[tree_name]
        prefix = "Jet" if _first_existing(tree, ["Jet_pt"]) else "Muon"
        pt_key = _first_existing(tree, [f"{prefix}_pt"])
        eta_key = _first_existing(tree, [f"{prefix}_eta"])
        phi_key = _first_existing(tree, [f"{prefix}_phi"])
        mass_key = _first_existing(tree, [f"{prefix}_mass"])
        if not all([pt_key, eta_key, phi_key]):
            raise KeyError(
                "Expected Jet_pt/eta/phi or Muon_pt/eta/phi branches.")
        met_pt_key = _first_existing(tree, ["MET_pt", "PuppiMET_pt"])
        met_phi_key = _first_existing(tree, ["MET_phi", "PuppiMET_phi"])
        branches = [pt_key, eta_key, phi_key]
        if mass_key:
            branches.append(mass_key)
        if met_pt_key and met_phi_key:
            branches += [met_pt_key, met_phi_key]
        arrays = tree.arrays(branches, entry_stop=max_events, library="ak")
    pt, eta, phi = arrays[pt_key], arrays[eta_key], arrays[phi_key]
    mass = arrays[mass_key] if mass_key else ak.zeros_like(pt)
    met = arrays[met_pt_key] if met_pt_key else ak.zeros_like(
        ak.num(pt, axis=1), dtype=float)
    met_phi = arrays[met_phi_key] if met_phi_key else ak.zeros_like(
        met, dtype=float)
    features = build_event_features(pt, eta, phi, mass, met, met_phi)
    return features, np.full(len(features), -1, dtype=np.int8)


def build_event_features(pt, eta, phi, mass, met, met_phi):
    """Construct fixed-size event features from jagged Awkward collections."""
    pt = ak.fill_none(pt, 0.0)
    eta = ak.fill_none(eta, 0.0)
    phi = ak.fill_none(phi, 0.0)
    mass = ak.fill_none(mass, 0.0)
    n = ak.num(pt, axis=1)
    ht = ak.sum(pt, axis=1)
    sorted_pt = ak.sort(pt, axis=1, ascending=False)
    lead = ak.fill_none(ak.firsts(sorted_pt), 0.0)
    sub = ak.fill_none(ak.firsts(sorted_pt[:, 1:]), 0.0)
    # Pairwise leading-object invariant mass and DeltaR.
    p0, p1 = ak.pad_none(pt, 2, axis=1)[:, 0], ak.pad_none(pt, 2, axis=1)[:, 1]
    e0, e1 = ak.pad_none(eta, 2, axis=1)[
        :, 0], ak.pad_none(eta, 2, axis=1)[:, 1]
    f0, f1 = ak.pad_none(phi, 2, axis=1)[
        :, 0], ak.pad_none(phi, 2, axis=1)[:, 1]
    m0, m1 = ak.pad_none(mass, 2, axis=1)[
        :, 0], ak.pad_none(mass, 2, axis=1)[:, 1]
    p0, p1 = [ak.fill_none(x, 0.0) for x in (p0, p1)]
    e0, e1 = [ak.fill_none(x, 0.0) for x in (e0, e1)]
    f0, f1 = [ak.fill_none(x, 0.0) for x in (f0, f1)]
    m0, m1 = [ak.fill_none(x, 0.0) for x in (m0, m1)]
    dphi = np.arctan2(np.sin(f0 - f1), np.cos(f0 - f1))
    dr = np.sqrt((e0 - e1)**2 + dphi**2)
    energy0 = np.sqrt((p0 * np.cosh(e0))**2 + m0**2)
    energy1 = np.sqrt((p1 * np.cosh(e1))**2 + m1**2)
    px = p0 * np.cos(f0) + p1 * np.cos(f1)
    py = p0 * np.sin(f0) + p1 * np.sin(f1)
    pz = p0 * np.sinh(e0) + p1 * np.sinh(e1)
    mass2 = (energy0 + energy1)**2 - px**2 - py**2 - pz**2
    pair_mass = np.sqrt(ak.where(mass2 > 0, mass2, 0.0))
    # Transverse momentum balance residual normalized by scalar activity.
    sum_px = ak.sum(pt * np.cos(phi), axis=1)
    sum_py = ak.sum(pt * np.sin(phi), axis=1)
    scale = ht + met + 1e-6
    bx = (sum_px + met * np.cos(met_phi)) / scale
    by = (sum_py + met * np.sin(met_phi)) / scale
    mean_eta = ak.where(n > 0, ak.sum(abs(eta), axis=1) / (n + 1e-9), 0.0)
    # 2D transverse sphericity from object momentum tensor eigenvalues.
    xx = ak.sum((pt * np.cos(phi))**2, axis=1)
    yy = ak.sum((pt * np.sin(phi))**2, axis=1)
    xy = ak.sum(pt**2 * np.sin(phi) * np.cos(phi), axis=1)
    trace = xx + yy + 1e-9
    disc = np.sqrt(
        ak.where(
            (xx - yy)**2 + 4 * xy**2 > 0,
            (xx - yy)**2 + 4 * xy**2,
            0))
    lam_min = (trace - disc) / (2 * trace)
    sphericity = 2 * ak.where(lam_min > 0, lam_min, 0)
    cols = [n, ht, met, lead, sub, pair_mass, dr, sphericity, mean_eta, bx, by]
    out = np.column_stack([ak.to_numpy(ak.fill_none(c, 0.0))
                          for c in cols]).astype(np.float32)
    return sanitize_features(out)


def sanitize_features(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != len(FEATURE_NAMES):
        raise ValueError(
            f"Expected shape (N, {len(FEATURE_NAMES)}), got {x.shape}")
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def simulate_events(n_background=12_000, n_signal=1_000, seed=7):
    """Toy detector-level sample for tests/demo only; never label it CERN data."""
    rng = np.random.default_rng(seed)

    def sample(n, signal):
        nobj = rng.integers(2, 7, n)
        pt = rng.exponential(38 if not signal else 52, (n, 6)) + 5
        pt *= (np.arange(6)[None, :] < nobj[:, None])
        eta = rng.normal(0, 1.0, (n, 6))

        ht = pt.sum(axis=1)
        lead = np.max(pt, axis=1)
        sorted_pt = np.sort(pt, axis=1)
        sub = sorted_pt[:, -2]
        # A resonance-like feature in a two-object invariant-mass proxy.
        mass = rng.normal(91.2 if signal else 65.0, 4.0 if signal else 28.0, n)
        dr = rng.uniform(0.2, 3.5, n)
        met = rng.exponential(25, n)
        sph = rng.uniform(0.05, 0.95, n)
        mask = np.arange(6)[None, :] < nobj[:, None]
        meaneta = np.sum(np.abs(eta) * mask, axis=1) / nobj
        # Generate a nonzero but bounded balance residual, mimicking
        # resolution.
        bx, by = rng.normal(0, 0.035, n), rng.normal(0, 0.035, n)
        return np.column_stack(
            [nobj, ht, met, lead, sub, mass, dr, sph, meaneta, bx, by])
    bg = sample(n_background, False)
    sig = sample(n_signal, True)
    x = sanitize_features(np.vstack([bg, sig]))
    y = np.concatenate([np.zeros(n_background, dtype=np.int8),
                       np.ones(n_signal, dtype=np.int8)])
    order = np.random.default_rng(seed + 1).permutation(len(y))
    return x[order], y[order]
