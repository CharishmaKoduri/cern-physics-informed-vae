
import json

import numpy as np

from src import dataset_builder


def test_build_dataset_creates_valid_files(tmp_path, monkeypatch):
    def fake_loader(uri, max_events, apply_jet_selection, entry_start=0):
        if "background" in uri:
            return np.ones((3, 11), dtype=np.float32), np.full(3, -1)
        return np.full((2, 11), 2, dtype=np.float32), np.full(2, -1)

    monkeypatch.setattr(dataset_builder, "load_root_events", fake_loader)

    def fake_entry_count(uri):
        return 3 if "background" in uri else 2

    monkeypatch.setattr(dataset_builder, "_get_entry_count", fake_entry_count)

    output = tmp_path / "benchmark.npz"

    features, labels, metadata = dataset_builder.build_dataset(
        background_uris=["background.root"],
        signal_uris=["signal.root"],
        output_path=str(output),
        max_events_per_class=10,
        max_events_per_file=10,
        apply_jet_selection=True,
    )

    assert features.shape == (5, 11)
    assert labels.shape == (5,)
    assert set(labels.tolist()) == {0, 1}

    assert np.sum(labels == 0) == 3
    assert np.sum(labels == 1) == 2

    assert output.exists()

    metadata_path = tmp_path / "benchmark_metadata.json"
    assert metadata_path.exists()

    saved = np.load(output)
    assert saved["features"].shape == (5, 11)
    assert set(saved["labels"].tolist()) == {0, 1}

    with metadata_path.open(encoding="utf-8") as file:
        saved_metadata = json.load(file)

    assert saved_metadata["total_events"] == 5
    assert saved_metadata["background_events"] == 3
    assert saved_metadata["signal_events"] == 2
