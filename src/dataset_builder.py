
"""Build a labelled, reproducible CMS benchmark dataset."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from src.data_loader import FEATURE_NAMES, load_root_events


def _load_class(
    uris: Sequence[str],
    label: int,
    max_events_per_class: int,
    max_events_per_file: int,
    apply_jet_selection: bool,
):
    """Load one class while respecting per-file and per-class limits."""
    feature_parts = []
    source_details = []
    total = 0

    for uri in uris:
        remaining = max_events_per_class - total

        if remaining <= 0:
            break

        entry_limit = min(max_events_per_file, remaining)

        features, _ = load_root_events(
            uri,
            max_events=entry_limit,
            apply_jet_selection=apply_jet_selection,
        )

        count = len(features)

        source_details.append({
            "uri": uri,
            "entry_limit": entry_limit,
            "selected_events": count,
        })

        if count == 0:
            continue

        feature_parts.append(features)
        total += count

    if not feature_parts:
        raise ValueError(
            f"No selected events found for class label {label}."
        )

    features = np.concatenate(feature_parts, axis=0)
    labels = np.full(len(features), label, dtype=np.int8)

    return features, labels, source_details


def build_dataset(
    background_uris: Sequence[str],
    signal_uris: Sequence[str],
    output_path: str = "data/processed/cms_benchmark.npz",
    max_events_per_class: int = 5000,
    max_events_per_file: int = 5000,
    apply_jet_selection: bool = True,
):
    """Build and save a small background-versus-signal benchmark."""

    if not background_uris or not signal_uris:
        raise ValueError("Both background and signal ROOT files are required.")

    if max_events_per_class < 1 or max_events_per_file < 1:
        raise ValueError("Event limits must be positive.")

    background_x, background_y, background_sources = _load_class(
        background_uris,
        label=0,
        max_events_per_class=max_events_per_class,
        max_events_per_file=max_events_per_file,
        apply_jet_selection=apply_jet_selection,
    )

    signal_x, signal_y, signal_sources = _load_class(
        signal_uris,
        label=1,
        max_events_per_class=max_events_per_class,
        max_events_per_file=max_events_per_file,
        apply_jet_selection=apply_jet_selection,
    )

    features = np.concatenate(
        [background_x, signal_x],
        axis=0,
    )

    labels = np.concatenate(
        [background_y, signal_y],
        axis=0,
    )

    # Deterministic shuffle.
    rng = np.random.default_rng(42)
    order = rng.permutation(len(labels))

    features = features[order].astype(np.float32)
    labels = labels[order].astype(np.int8)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output,
        features=features,
        labels=labels,
        feature_names=np.asarray(FEATURE_NAMES),
    )

    metadata = {
        "project": "CMS Physics-Informed VAE",
        "dataset_type": "restricted MC benchmark",
        "label_mapping": {
            "0": "QCD background",
            "1": "SUSY signal",
        },
        "total_events": int(len(labels)),
        "background_events": int(len(background_y)),
        "signal_events": int(len(signal_y)),
        "feature_count": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "jet_selection": {
            "enabled": apply_jet_selection,
            "jet_pt_min_GeV": 15.0,
            "jet_abs_eta_max": 2.4,
            "jet_id": "Tight",
            "minimum_jets": 2,
        },
        "sources": {
            "background": background_sources,
            "signal": signal_sources,
        },
        "random_seed": 42,
        "limitations": [
            "Restricted generator-level benchmark samples.",
            "Not suitable for discovery sensitivity claims.",
            "No absolute event-yield normalization is applied.",
        ],
    }

    metadata_path = output.with_name(
        output.stem + "_metadata.json"
    )

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("DATASET CREATED")
    print("=" * 45)
    print("Total events:", len(labels))
    print("Background:", len(background_y))
    print("Signal:", len(signal_y))
    print("Feature shape:", features.shape)
    print("Saved:", output)
    print("Metadata:", metadata_path)

    return features, labels, metadata
