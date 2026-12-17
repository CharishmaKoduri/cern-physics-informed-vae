import uproot
import numpy as np

url = (
    "https://opendata.cern.ch/eos/opendata/cms/mc/"
    "RunIISummer20UL16NanoAODv9/"
    "SUSY_GluGluH_01J_HToAATo4B_Pt150_M-60_"
    "TuneCP5_13TeV_madgraph_pythia8/"
    "NANOAODSIM/106X_mcRun2_asymptotic_v17-v1/"
    "2550000/04F4D86A-1619-FE4A-9BED-CC2EDA3CE72E.root"
)

with uproot.open(url) as root:
    tree = root["Events"]
    runs = root["Runs"]

    print("EVENTS:", tree.num_entries)
    print("\nLHE-related event branches:")

    for branch in tree.keys():
        if "LHE" in branch or "lhe" in branch:
            print(branch)

    print("\nRUNS branches:")
    for branch in runs.keys():
        print(branch)

    if "LHEWeight_originalXWGTUP" in tree:
        weights = tree["LHEWeight_originalXWGTUP"].array(
            library="np"
        )
        print("\nLHE ORIGINAL WEIGHT:")
        print("Shape:", weights.shape)
        print("Min:", np.min(weights))
        print("Max:", np.max(weights))
        print("Mean:", np.mean(weights))
        print("Sum:", np.sum(weights))
        print("Finite:", np.isfinite(weights).all())
    else:
        print("\nLHEWeight_originalXWGTUP not found.")
