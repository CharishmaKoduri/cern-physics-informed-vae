
import awkward as ak
import numpy as np
import uproot

url = (
    "https://opendata.cern.ch/eos/opendata/cms/mc/"
    "RunIISummer20UL16NanoAODv9/"
    "QCD_Pt-15To20_MuEnrichedPt5_TuneCP5_13TeV-pythia8/"
    "NANOAODSIM/106X_mcRun2_asymptotic_v17-v2/120000/"
    "473E257B-5244-2845-B38E-66F0F7CE7756.root"
)

with uproot.open(url) as f:
    tree = f["Events"]
    a = tree.arrays(
        ["Jet_pt", "Jet_eta", "Jet_jetId"],
        library="ak"
    )

pt = a["Jet_pt"]
eta = a["Jet_eta"]
jet_id = a["Jet_jetId"]

tight = (jet_id & 2) != 0
pt_cut = pt > 30
eta_cut = abs(eta) < 2.4

selected_id = tight
selected_pt = tight & pt_cut
selected_eta = tight & pt_cut & eta_cut

stages = {
    "Original events": ak.num(pt, axis=1) >= 2,
    "At least 2 tight-ID jets": ak.sum(selected_id, axis=1) >= 2,
    "At least 2 tight-ID jets with pT > 30": (
        ak.sum(selected_pt, axis=1) >= 2
    ),
    "At least 2 jets after all cuts": (
        ak.sum(selected_eta, axis=1) >= 2
    ),
}

print("EVENT SELECTION CUT-FLOW")
print("=" * 55)

total = len(pt)

for name, mask in stages.items():
    count = int(ak.sum(mask))
    print(
        f"{name:<42} {count:>7} "
        f"({100 * count / total:6.2f}%)"
    )

print("\nTOTAL STORED JETS:", int(ak.sum(ak.num(pt, axis=1))))
print("TIGHT-ID JETS:", int(ak.sum(selected_id)))
print("JETS AFTER ALL CUTS:", int(ak.sum(selected_eta)))
