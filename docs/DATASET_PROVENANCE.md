# Dataset Provenance and Benchmark Limitations

## 1. Overview

This project uses two CMS Open Data Monte Carlo datasets to construct a restricted benchmark for comparing a conventional Variational Autoencoder (VAE) with a Physics-Informed Variational Autoencoder (PI-VAE).

The corrected benchmark contains:

| Sample | Events used |
|---|---:|
| QCD background | 5,000 |
| SUSY signal | 5,000 |
| **Total** | **10,000** |

The datasets are used for a proof-of-concept anomaly-detection experiment. They are not representative of inclusive Standard Model backgrounds and arbitrary new-physics signals.

## 2. QCD Background Sample

- **Dataset:** `QCD_Pt-15To20_MuEnrichedPt5`
- **Campaign:** `RunIISummer20UL16NanoAODv9`
- **CERN record ID:** 63164
- **DOI:** 10.7483/OPENDATA.CMS.9GKI.4OVV
- **Format:** NanoAODSIM
- **Catalogue events:** 4,529,975
- **Catalogue files:** 19
- **Approximate catalogue size:** 4.32 GiB
- **Benchmark events used:** 5,000

CERN record: https://opendata.cern.ch/record/cms-63164

This is a muon-enriched QCD sample with a restricted generator-level parton transverse-momentum range.

It must not be treated as an inclusive representation of Standard Model QCD backgrounds.

## 3. SUSY Signal Sample

- **Dataset:** `SUSY_GluGluH_01J_HToAATo4B_Pt150_M-60`
- **Campaign:** `RunIISummer20UL16NanoAODv9`
- **CERN record ID:** 64949
- **DOI:** 10.7483/OPENDATA.CMS.CXDW.HFE5
- **Format:** NanoAODSIM
- **Catalogue events:** 117,219
- **Catalogue files:** 9
- **Approximate catalogue size:** 271 MiB
- **ROOT file used for generator-level diagnostic:** `04F4D86A-1619-FE4A-9BED-CC2EDA3CE72E.root`
- **Benchmark events used:** 5,000

CERN record: https://opendata.cern.ch/record/cms-64949

The signal sample represents a specific H → AA → 4b topology and includes a generator-level Higgs transverse-momentum requirement.

It is one particular signal hypothesis, not a general representation of Beyond Standard Model physics.

## 4. File Inventory and Data Access

A dataset manifest was created at:

`data/processed/dataset_manifest.csv`

It contains 28 ROOT file entries:

- 19 QCD files.
- 9 SUSY files.

The manifest records sample name, CERN record ID, ROOT filename, file ID, file size, checksum, availability information and ROOT access URI.

**All 28 manifest files contributed events to the corrected benchmark:**

- All 19 QCD files contributed to the 5,000 background events.
- All 9 SUSY files contributed to the 5,000 signal events.

The corrected benchmark was constructed using reproducible, file-balanced reservoir sampling. ROOT files were scanned in chunks, and event contributions were distributed approximately evenly across the available source files within each class.

The resulting per-file contributions were:

| Sample | Number of files | Selected events per file |
|---|---:|---:|
| QCD | 19 | 263–264 |
| SUSY | 9 | 284–590 |

This sampling strategy reduces domination by a small number of large ROOT files. It does not represent the physical production rates or relative event yields of the original datasets.

ROOT files were accessed remotely using Uproot in a Docker-based CMS environment. The project did not require storing the complete multi-gigabyte QCD dataset locally.

The corrected benchmark is:

`data/processed/cms_benchmark_corrected.npz`

Associated metadata:

`data/processed/cms_benchmark_corrected_metadata.json`

The metadata records the contributing ROOT files, source information and selected event counts.

The benchmark is a selected and capped sample, not a complete copy of either original CMS dataset.

## 5. Reconstructed Event Selection

The same reconstructed jet requirements were applied to both samples:

- Tight jet identification using the CMS NanoAOD `Jet_jetId` bit.
- Jet transverse momentum pT > 15 GeV.
- Absolute pseudorapidity |eta| < 2.4.
- At least two selected jets per event.
- Event-level missing transverse momentum retained.

Eleven reconstructed event-level features were used:

1. Number of selected objects.
2. Scalar sum of transverse momentum (HT).
3. Missing transverse momentum (MET).
4. Leading-object transverse momentum.
5. Subleading-object transverse momentum.
6. Invariant mass of the leading pair.
7. Angular separation (delta R) of the leading pair.
8. Transverse sphericity.
9. Mean absolute pseudorapidity.
10. Normalized transverse momentum balance in x.
11. Normalized transverse momentum balance in y.

Generator-level truth information was not used as model input.

## 6. Generator-Level Signal Validation

A generator-level diagnostic was performed on one inspected SUSY ROOT file containing 6,630 events.

The diagnostic identified the intended H → AA → 4b decay topology in all 6,630 inspected events.

This is a validation of the inspected file, not an independent validation of every event in the full dataset.

Generator-level information is reserved for validation and interpretation. It is excluded from the unsupervised model inputs.

## 7. Preprocessing and Evaluation Split

The corrected benchmark contains:

- 5,000 QCD background events.
- 5,000 SUSY signal events.

Only background events were divided into training, validation and test subsets:

| Split | Background events |
|---|---:|
| Training | 3,500 |
| Validation | 750 |
| Background test | 750 |

All 5,000 signal events were reserved for evaluation.

A StandardScaler was fitted exclusively on the background training set and then applied to the remaining subsets.

Signal events were not used for model training, validation, or fitting preprocessing parameters.

## 8. Dataset Normalization

### QCD

The inspected QCD generator configuration specifies:

- Parton-level pThat range: 15–20 GeV.
- Muon enrichment requirement: muon pT above 5 GeV.
- Generator cross section: 847,500,000 pb.
- Generator filter efficiency: 0.0034.

The product of the configured cross section and filter efficiency is 2,881,500 pb.

This value has not been reconciled with the published dataset normalization.

### SUSY

The inspected SUSY file has unity generator weights.

An authoritative cross section and final filter efficiency have not been established for this analysis.

### Normalization policy

The current experiment uses anomaly scores and shape-based discrimination metrics.

It does not claim absolute expected event yields or discovery significance.

The file-balanced sampling strategy is for benchmark construction only; it is not physical event-rate weighting.

Such predictions would require verified cross sections, filter efficiencies, generated event counts, integrated luminosity and relevant correction factors.

## 9. Experimental Limitations

The two samples have different generator-level selections and phase-space biases.

Consequently:

- The benchmark is a restricted proof-of-concept comparison.
- The samples are not representative of all Standard Model backgrounds and SUSY signals.
- Applying identical reconstructed-level cuts does not remove generator-level selection differences.
- File-balanced sampling does not reproduce physical production rates.
- The high signal fraction in the evaluation set affects PR-AUC interpretation.
- The background test set contains only 750 events, limiting the statistical resolution of low false-positive-rate measurements.
- No discovery significance or model-independent sensitivity claim is made.
- Only one random seed and one signal benchmark were used.
- Systematic uncertainties and robustness across alternative background samples have not been evaluated.

The high discrimination metrics observed in this benchmark must be interpreted cautiously because they may partly reflect differences in the generation-level selections.

## 10. Scientific Objective and Reproducibility

The experiment investigates whether physics-informed reconstruction constraints improve unsupervised anomaly detection compared with a conventional VAE under the same training and evaluation conditions.

The implemented PI-VAE adds scale-normalized physical-domain penalties and a reconstruction-consistency constraint.

Two physics weights, 0.1 and 0.5, were evaluated.

The physics-informed loss was active during training, but neither tested weight produced a meaningful improvement in anomaly-ranking performance on the current benchmark.

Detailed results and interpretation are available in:

`reports/experimental_results.md`

The corrected consolidated comparison table is available in:

`reports/corrected_experiment_comparison.csv`

The corrected benchmark and its metadata are stored in `data/processed/`.

The project is a reproducible research prototype, not a validated particle-discovery system.