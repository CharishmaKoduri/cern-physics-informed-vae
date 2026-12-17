import uproot

url = "https://opendata.cern.ch/eos/opendata/cms/mc/RunIISummer20UL16NanoAODv9/QCD_Pt-15To20_MuEnrichedPt5_TuneCP5_13TeV-pythia8/NANOAODSIM/106X_mcRun2_asymptotic_v17-v2/120000/473E257B-5244-2845-B38E-66F0F7CE7756.root"

with uproot.open(url) as f:
    tree = f["Events"]
    keys = set(tree.keys())

    required = [
        "Jet_pt", "Jet_eta", "Jet_phi", "Jet_mass",
        "Jet_jetId", "MET_pt", "MET_phi"
    ]

    print("EVENTS:", tree.num_entries)
    print("\nBRANCH AVAILABILITY:")
    for name in required:
        print(f"{name}: {name in keys}")
