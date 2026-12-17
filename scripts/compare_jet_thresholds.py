
import awkward as ak
import uproot

url = (
    "https://opendata.cern.ch/eos/opendata/cms/mc/"
    "RunIISummer20UL16NanoAODv9/"
    "QCD_Pt-15To20_MuEnrichedPt5_TuneCP5_13TeV-pythia8/"
    "NANOAODSIM/106X_mcRun2_asymptotic_v17-v2/120000/"
    "473E257B-5244-2845-B38E-66F0F7CE7756.root"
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

total = len(pt)

print("JET THRESHOLD COMPARISON")
print("=" * 65)

for threshold in [15, 20, 25, 30]:
    selected = tight & eta_ok & (pt > threshold)
    counts = ak.sum(selected, axis=1)
    events = int(ak.sum(counts >= 2))
    jets = int(ak.sum(counts))

    print(
        f"pT > {threshold:2} GeV | "
        f"events: {events:5} ({100 * events / total:6.2f}%) | "
        f"selected jets: {jets:6}"
    )
