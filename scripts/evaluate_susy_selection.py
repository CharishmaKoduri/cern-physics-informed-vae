
import awkward as ak
import uproot

url = (
    "https://opendata.cern.ch/eos/opendata/cms/mc/"
    "RunIISummer20UL16NanoAODv9/"
    "SUSY_GluGluH_01J_HToAATo4B_Pt150_M-60_TuneCP5_13TeV_madgraph_pythia8/"
    "NANOAODSIM/106X_mcRun2_asymptotic_v17-v1/2550000/"
    "04F4D86A-1619-FE4A-9BED-CC2EDA3CE72E.root"
)

with uproot.open(url) as f:
    a = f["Events"].arrays(
        ["Jet_pt", "Jet_eta", "Jet_jetId"],
        library="ak",
    )

pt = a["Jet_pt"]
eta = a["Jet_eta"]
jet_id = a["Jet_jetId"]

tight = (jet_id & 2) != 0
eta_ok = abs(eta) < 2.4

print("SUSY JET THRESHOLD COMPARISON")
print("=" * 65)

for threshold in [15, 20, 25, 30]:
    selected = tight & eta_ok & (pt > threshold)
    counts = ak.sum(selected, axis=1)
    events = int(ak.sum(counts >= 2))
    jets = int(ak.sum(counts))

    print(
        f"pT > {threshold:2} GeV | "
        f"events: {events:5} "
        f"({100 * events / len(pt):6.2f}%) | "
        f"selected jets: {jets:6}"
    )
