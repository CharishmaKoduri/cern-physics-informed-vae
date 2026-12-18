
"""Build the CMS benchmark from the documented ROOT manifest."""
from pathlib import Path
import pandas as pd

from src.dataset_builder import build_dataset


def main():
    manifest_path = Path("data/processed/dataset_manifest.csv")
    manifest = pd.read_csv(manifest_path)

    background_uris = manifest.loc[
        manifest["sample"] == "background", "root_uri"
    ].dropna().tolist()

    signal_uris = manifest.loc[
        manifest["sample"] == "signal", "root_uri"
    ].dropna().tolist()

    print(f"Background ROOT files: {len(background_uris)}")
    print(f"Signal ROOT files: {len(signal_uris)}")

    if len(background_uris) != 19 or len(signal_uris) != 9:
        raise ValueError("Unexpected ROOT source count in manifest.")

    build_dataset(
        background_uris=background_uris,
        signal_uris=signal_uris,
        output_path="data/processed/cms_benchmark_corrected.npz",
        max_events_per_class=5000,
        max_events_per_file=5000,
        apply_jet_selection=True,
    )


if __name__ == "__main__":
    main()
