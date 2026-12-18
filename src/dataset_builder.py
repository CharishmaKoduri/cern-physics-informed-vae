
"""Build a labelled, reproducible CMS benchmark dataset."""
from __future__ import annotations

import json
import uproot
from pathlib import Path
from typing import Sequence

import numpy as np

from src.data_loader import FEATURE_NAMES, load_root_events


def _sample_entry_start(
    total_entries: int,
    chunk_size: int,
    rng: np.random.Generator,
) -> int:
    """Choose a reproducible starting entry for a ROOT-file chunk."""
    if total_entries <= chunk_size:
        return 0

    return int(rng.integers(0, total_entries - chunk_size + 1))


def _get_entry_count(uri: str) -> int:
    """Return the number of entries in a ROOT Events tree."""
    with uproot.open(uri) as root_file:
        if "Events" not in root_file:
            raise KeyError(f"Events tree not found in {uri}")
        return int(root_file["Events"].num_entries)


def _load_class(
    uris: Sequence[str],
    label: int,
    max_events_per_class: int,
    max_events_per_file: int,
    apply_jet_selection: bool,
):
    """Build a reproducible, approximately balanced sample across ROOT files."""
    rng = np.random.default_rng(42 + label)
    chunk_size = 50_000

    file_samples = []
    source_details = []

    # Collect a uniform reservoir sample from each complete ROOT file.
    for uri in uris:
        total_entries = _get_entry_count(uri)
        reservoir = np.empty(
            (max_events_per_file, len(FEATURE_NAMES)),
            dtype=np.float32,
        )

        seen = 0
        entry_start = 0

        while entry_start < total_entries:
            current_chunk = min(
                chunk_size,
                total_entries - entry_start,
            )

            features, _ = load_root_events(
                uri,
                max_events=current_chunk,
                apply_jet_selection=apply_jet_selection,
                entry_start=entry_start,
            )

            entry_start += current_chunk

            for event in features:
                if seen < max_events_per_file:
                    reservoir[seen] = event
                else:
                    replacement = int(rng.integers(0, seen + 1))
                    if replacement < max_events_per_file:
                        reservoir[replacement] = event
                seen += 1

        available = min(seen, max_events_per_file)
        file_samples.append(reservoir[:available].copy())

        source_details.append({
            "uri": uri,
            "total_entries": total_entries,
            "eligible_events": seen,
            "available_events": available,
        })

    # Redistribute quotas fairly across files with available events.
    available_counts = [len(sample) for sample in file_samples]
    allocations = [0] * len(file_samples)
    remaining = min(max_events_per_class, sum(available_counts))

    while remaining > 0:
        active = [
            i for i, count in enumerate(available_counts)
            if allocations[i] < count
        ]

        if not active:
            break

        base, remainder = divmod(remaining, len(active))
        if base == 0:
            for i in active[:remainder]:
                allocations[i] += 1
            remaining -= remainder
            break

        distributed = 0
        for rank, i in enumerate(active):
            amount = min(
                base + (1 if rank < remainder else 0),
                available_counts[i] - allocations[i],
            )
            allocations[i] += amount
            distributed += amount

        remaining -= distributed

    # Select each file's allocated events.
    selected_parts = []

    for i, (sample, quota) in enumerate(zip(file_samples, allocations)):
        if quota == 0:
            selected_count = 0
        elif len(sample) > quota:
            indices = rng.choice(len(sample), size=quota, replace=False)
            selected_parts.append(sample[indices])
            selected_count = quota
        else:
            selected_parts.append(sample)
            selected_count = len(sample)

        source_details[i]["target_events"] = quota
        source_details[i]["selected_events"] = selected_count

    if not selected_parts:
        raise ValueError(
            f"No selected events found for class label {label}."
        )

    features = np.concatenate(selected_parts, axis=0)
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
    """Build and save a balanced, reproducible CMS benchmark."""

    if not background_uris or not signal_uris:
        raise ValueError("Both background and signal ROOT files are required.")

    if max_events_per_class < 1 or max_events_per_file < 1:
        raise ValueError("Event limits must be positive.")

    rng = np.random.default_rng(42)
    background_uris = list(background_uris)
    signal_uris = list(signal_uris)

    rng.shuffle(background_uris)
    rng.shuffle(signal_uris)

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

    features = np.concatenate([background_x, signal_x], axis=0)
    labels = np.concatenate([background_y, signal_y], axis=0)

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
            "Events are sampled with approximately balanced contributions per source file.",
        ],
    }

    metadata_path = output.with_name(output.stem + "_metadata.json")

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
