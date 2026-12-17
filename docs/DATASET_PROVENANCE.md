# Dataset Provenance and Benchmark Limitations

## 1. QCD Background Sample

- **Dataset:** QCD_Pt-15To20_MuEnrichedPt5
- **Campaign:** RunIISummer20UL16NanoAODv9
- **CERN record ID:** 63164
- **DOI:** 10.7483/OPENDATA.CMS.9GKI.4OVV
- **Format:** NanoAOD
- **Semantic ROOT file inspected:** 473E257B-5244-2845-B38E-66F0F7CE7756.root

This is a muon-enriched QCD sample with generator-level selection. It is not an inclusive QCD background sample.

## 2. SUSY Signal Sample

- **Dataset:** SUSY_GluGluH_01J_HToAATo4B_Pt150_M-60
- **Campaign:** RunIISummer20UL16NanoAODv9
- **CERN record ID:** 64949
- **DOI:** 10.7483/OPENDATA.CMS.CXDW.HFE5
- **Format:** NanoAOD
- **Semantic ROOT file inspected:** 04F4D86A-1619-FE4A-9BED-CC2EDA3CE72E.root

The signal sample represents a specific H → AA → 4b topology with a generator-level Higgs transverse-momentum filter.

## 3. Experimental Limitations

The two samples have different generator-level selections and phase-space biases.

Consequently:

- The benchmark is a restricted proof-of-concept comparison.
- The samples must not be interpreted as representative of all Standard Model backgrounds and SUSY signals.
- No discovery significance or model-independent sensitivity claim is made.
- Absolute event yields require verified cross sections, filter efficiencies, generated event counts, and luminosity normalization.
- Generator-level truth information is reserved for validation and is excluded from model inputs.

## 4. Record Inventory Caveat

The downloaded record JSON files identify the datasets and DOIs. Their `metadata.files` fields were empty in the inspected exports, while separate semantic JSON files identified ROOT file structures.

The complete dataset file inventory and downloadable URLs must be independently verified before large-scale data processing.

## 5. Scientific Objective

The experiment investigates whether physics-informed reconstruction constraints improve unsupervised anomaly detection compared with a conventional Variational Autoencoder under the same training and evaluation conditions.

No performance advantage is assumed in advance.