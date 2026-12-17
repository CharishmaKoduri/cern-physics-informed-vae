
import uproot
import numpy as np

URL = (
    "https://opendata.cern.ch/eos/opendata/cms/mc/"
    "RunIISummer20UL16NanoAODv9/"
    "SUSY_GluGluH_01J_HToAATo4B_Pt150_M-60_"
    "TuneCP5_13TeV_madgraph_pythia8/NANOAODSIM/"
    "106X_mcRun2_asymptotic_v17-v1/2550000/"
    "04F4D86A-1619-FE4A-9BED-CC2EDA3CE72E.root"
)


def main():
    tree = uproot.open(URL)["Events"]

    arrays = tree.arrays(
        ["GenPart_pdgId", "GenPart_genPartIdxMother"],
        library="ak",
    )

    pdgs = arrays["GenPart_pdgId"].to_list()
    mothers = arrays["GenPart_genPartIdxMother"].to_list()

    totals = {
        "Higgs": 0,
        "A": 0,
        "b": 0,
        "A_from_H": 0,
        "b_from_A": 0,
    }

    a_from_h_counts = []
    b_from_a_counts = []
    invalid_mothers = 0

    for particles, mother_indices in zip(pdgs, mothers):
        has_h = any(abs(pdg) == 25 for pdg in particles)
        has_a = any(abs(pdg) == 36 for pdg in particles)
        has_b = any(abs(pdg) == 5 for pdg in particles)

        totals["Higgs"] += has_h
        totals["A"] += has_a
        totals["b"] += has_b

        a_from_h = sum(
            1
            for i, pdg in enumerate(particles)
            if abs(pdg) == 36
            and 0 <= mother_indices[i] < len(particles)
            and abs(particles[mother_indices[i]]) == 25
        )

        b_from_a = sum(
            1
            for i, pdg in enumerate(particles)
            if abs(pdg) == 5
            and 0 <= mother_indices[i] < len(particles)
            and abs(particles[mother_indices[i]]) == 36
        )

        totals["A_from_H"] += a_from_h > 0
        totals["b_from_A"] += b_from_a > 0

        a_from_h_counts.append(a_from_h)
        b_from_a_counts.append(b_from_a)

        invalid_mothers += sum(
            1
            for index in mother_indices
            if index < -1 or index >= len(particles)
        )

    print("EVENTS:", len(pdgs))
    print("\nEVENTS CONTAINING PARTICLES / DIRECT DECAY LINKS:")

    for name, count in totals.items():
        print(f"{name}: {count}")

    print("\nINVALID MOTHER INDICES:", invalid_mothers)

    print("\nDIRECT A-FROM-H MULTIPLICITY:")
    print(np.unique(a_from_h_counts, return_counts=True))

    print("\nDIRECT B-FROM-A MULTIPLICITY:")
    print(np.unique(b_from_a_counts, return_counts=True))


if __name__ == "__main__":
    main()
