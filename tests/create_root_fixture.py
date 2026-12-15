
"""Create a small NanoAOD-like ROOT file for ingestion testing."""
from pathlib import Path

import awkward as ak
import numpy as np
import uproot


OUTPUT_PATH = Path("tests/fixtures/nanoaod_like.root")


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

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

    with uproot.recreate(OUTPUT_PATH) as root_file:
        root_file["Events"] = events

    print(f"Created ROOT fixture: {OUTPUT_PATH}")
    print(f"Number of events: {len(events['MET_pt'])}")

    with uproot.open(OUTPUT_PATH) as root_file:
        tree = root_file["Events"]
        print(f"Tree entries: {tree.num_entries}")
        print("Branches:")
        for branch in tree.keys():
            print(f"  {branch}")


if __name__ == "__main__":
    main()
