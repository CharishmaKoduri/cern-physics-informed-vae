# Experimental Design: Physics-Informed VAE

## 1. Research Objective

Investigate whether a Physics-Informed Variational Autoencoder (PI-VAE) can improve unsupervised anomaly detection in simulated CMS collision events by incorporating physical constraints into the reconstruction objective.

The project compares a conventional VAE with a PI-VAE trained on the same background-only training data.

The experiment measures the effect of the additional physics-informed loss rather than assuming that it improves performance.

## 2. Research Question

Can incorporating basic physical constraints into a Variational Autoencoder improve its ability to identify unusual collision events compared with a conventional VAE?

The study focuses on:

- Learning reconstructed event-feature distributions from background events.
- Identifying held-out signal events using reconstruction-based anomaly scores.
- Measuring the effect of physical-domain and kinematic-consistency penalties.
- Reporting both improvements and inconclusive results.

## 3. Experimental Strategy

The project uses an unsupervised training approach with a supervised benchmark for evaluation.

The experimental workflow is:

1. Obtain CMS NanoAOD Monte Carlo ROOT files.
2. Extract reconstructed event-level features.
3. Apply common reconstructed jet selection requirements.
4. Construct a reproducible, file-balanced benchmark.
5. Split background events into training, validation and test subsets.
6. Fit preprocessing parameters using background training events only.
7. Train a baseline VAE and physics-informed VAE.
8. Evaluate both models using held-out background and signal events.
9. Compare anomaly-ranking performance and validation losses.

Signal labels are used only for evaluation. They are not used to train the anomaly-detection models.

Real CMS collision data from Run2016H DoubleMuon were previously explored as a possible complementary application. The corrected benchmark results documented here are from Monte Carlo simulation; a real-data application study is not included in the reported comparison.

## 4. Dataset Roles

| Dataset | Purpose | Training |
|---|---|---|
| QCD Monte Carlo | Background distribution | Yes |
| QCD held-out subset | Background evaluation | No |
| SUSY Monte Carlo | Restricted signal benchmark | No |
| CMS Run2016H DoubleMuon | Potential real-data application | Not included in current comparison |

The training set contains only QCD background events.

All SUSY signal events are held out for evaluation.

## 5. Models

### 5.1 Baseline Variational Autoencoder

The baseline VAE learns a compressed latent representation of background events.

Architecture:

- Input dimension: 11 features.
- Encoder: 11 → 32 → 16.
- Latent dimension: 4.
- Decoder: 4 → 16 → 32 → 11.
- Activation: ReLU.
- Reconstruction objective: Mean Squared Error.
- Regularization: KL divergence.

The baseline objective is:

\[
\mathcal{L}_{VAE}
=
\mathcal{L}_{reconstruction}
+
\beta \mathcal{L}_{KL}
\]

### 5.2 Physics-Informed Variational Autoencoder

The PI-VAE uses the same architecture and base VAE objective.

It adds physical-domain penalties and a kinematic-consistency constraint.

The total objective is:

\[
\mathcal{L}_{PI-VAE}
=
\mathcal{L}_{VAE}
+
\lambda \mathcal{L}_{physics}
\]

The implemented constraints include:

- Non-negativity of selected kinematic quantities.
- Transverse sphericity within [0, 1].
- Leading-object transverse momentum greater than or equal to subleading-object transverse momentum.
- Scalar transverse momentum sum satisfying:

\[
H_T \geq p_{T,1}+p_{T,2}
\]

- At least two selected objects.
- Consistency of the reconstructed \(H_T-p_{T,1}-p_{T,2}\) relationship.

Constraints are evaluated in physical feature units after inverse standardization. Penalties are scale-normalized.

Two physics weights were tested:

- \(\lambda=0.1\)
- \(\lambda=0.5\)

The purpose is to determine whether these constraints improve anomaly ranking, not merely whether they increase the physics penalty.

## 6. Evaluation Principles

The evaluation follows these principles:

- Signal events are excluded from model training.
- Background training, validation and test subsets are kept separate.
- The StandardScaler is fitted only on background training events.
- Labels are used for evaluation, not unsupervised training.
- Anomaly scores are calculated using per-event reconstruction error.
- Baseline and PI-VAE use the same benchmark and evaluation split.

The primary metrics are:

- ROC-AUC.
- PR-AUC.
- Signal efficiency at 1% background false-positive rate.
- Signal efficiency at 5% background false-positive rate.

Validation loss and its reconstruction, KL and physics components are also examined.

PR-AUC is interpreted cautiously because the evaluation sample has a high signal fraction.

## 7. Scientific Limitations

The current experiment has important limitations:

- The QCD sample is muon-enriched and restricted in generator-level parton transverse momentum.
- The SUSY sample represents one specific H → AA → 4b signal topology with a generator-level Higgs transverse-momentum requirement.
- Identical reconstructed-level cuts do not remove generation-level selection differences.
- The file-balanced benchmark does not reproduce physical event production rates.
- The evaluation uses only 750 background test events and 5,000 signal events.
- The high signal fraction affects PR-AUC interpretation.
- Only one random seed and one signal benchmark have been evaluated.
- Systematic uncertainties and alternative background samples have not been studied.
- No absolute event-yield, discovery-significance or model-independent sensitivity claim is made.

High discrimination metrics on this restricted benchmark do not establish general anomaly-detection performance on CMS collision data.

## 8. Implementation and Experimental Status

The principal implementation and benchmark experiments are complete.

| Component | Status |
|---|---|
| NanoAOD ROOT ingestion | Completed |
| Event selection and feature extraction | Completed |
| Corrected file-balanced benchmark | Completed |
| Background-only preprocessing and splitting | Completed |
| Baseline VAE | Completed |
| Physics-informed loss and constraints | Completed |
| Anomaly scoring and evaluation | Completed |
| Physics-weight comparisons | Completed |
| Experimental results documentation | Completed |

The corrected benchmark contains 10,000 events, with 5,000 QCD background events and 5,000 SUSY signal events.

The comparison tested the baseline VAE and PI-VAE at physics weights 0.1 and 0.5.

The physics penalty was active during PI-VAE training. However, the tested weights produced only extremely small changes in ROC-AUC and PR-AUC, with no change in the reported signal efficiencies at the selected false-positive rates.

The current results therefore do not demonstrate a meaningful anomaly-ranking improvement from the implemented physics constraints.

Detailed numerical results are reported in `reports/experimental_results.md`.

## 9. CMS Dataset Provenance

### 9.1 Background Monte Carlo

- Dataset: `QCD_Pt-15To20_MuEnrichedPt5`
- Format: NanoAODSIM
- Campaign: `RunIISummer20UL16NanoAODv9`
- Events in catalogue: 4,529,975
- Files: 19
- CERN record: https://opendata.cern.ch/record/cms-63164
- DOI: `10.7483/OPENDATA.CMS.9GKI.4OVV`
- Events selected for benchmark: 5,000

This is a muon-enriched QCD sample, not an inclusive Standard Model background sample.

### 9.2 Signal Monte Carlo

- Dataset: `SUSY_GluGluH_01J_HToAATo4B_Pt150_M-60`
- Format: NanoAODSIM
- Campaign: `RunIISummer20UL16NanoAODv9`
- Events in catalogue: 117,219
- Files: 9
- CERN record: https://opendata.cern.ch/record/cms-64949
- DOI: `10.7483/OPENDATA.CMS.CXDW.HFE5`
- Events selected for benchmark: 5,000

The sample represents the specific H → AA → 4b topology with a generator-level Higgs transverse-momentum requirement.

### 9.3 File inventory and sampling

The source manifest is:

`data/processed/dataset_manifest.csv`

It contains 28 ROOT files:

- 19 QCD files.
- 9 SUSY files.

All 28 files contributed to the corrected benchmark.

A reproducible file-balanced reservoir-sampling procedure was used to distribute selected events approximately evenly across source files.

The selected event counts per file were:

- QCD: 263–264 events per file.
- SUSY: 284–590 events per file.

This strategy reduces domination by individual large ROOT files. It is not physical cross-section or event-rate weighting.

The corrected benchmark and metadata are:

- `data/processed/cms_benchmark_corrected.npz`
- `data/processed/cms_benchmark_corrected_metadata.json`

Further provenance details are documented in `docs/DATASET_PROVENANCE.md`.

## 10. Generator-Level Signal Validation

A generator-level diagnostic was performed on one inspected SUSY ROOT file containing 6,630 events.

The diagnostic identified:

- A Higgs boson (PDG ID 25).
- Two direct A-boson daughters (PDG ID 36).
- Four bottom/anti-bottom quark daughters (absolute PDG ID 5) from the A bosons.
- No invalid generator mother indices.

The intended H → AA → 4b topology was identified in all 6,630 inspected events.

Reconstructed-level information is distinct from generator ancestry:

- Every inspected event had at least one reconstructed jet with `Jet_hadronFlavour = 5`.
- 930 events (14.0%) had at least four such reconstructed jets.

Generator ancestry and reconstructed jet flavour are not equivalent.

This validation covers one inspected ROOT file, not every event in the full SUSY dataset. Generator-level truth information is excluded from model inputs.

## 11. Dataset Normalization and Limitations

### 11.1 QCD background

The inspected QCD generator configuration specifies:

- Parton-level pThat range: 15–20 GeV.
- Muon enrichment requirement: muon pT above 5 GeV.
- Generator cross section: 847,500,000 pb.
- Generator filter efficiency: 0.0034.

The product of the configured cross section and filter efficiency is 2,881,500 pb.

This value has not been reconciled with the published dataset normalization.

### 11.2 SUSY signal

The inspected SUSY file has unity generator weights.

An authoritative cross section and final filter efficiency have not been established for this analysis.

### 11.3 Normalization policy

The current study uses anomaly scores and shape-based discrimination metrics.

It does not claim absolute expected event yields or discovery significance.

File-balanced sampling is used only to construct the benchmark. It must not be interpreted as physical event-rate normalization.

Absolute yield predictions would require verified cross sections, filter efficiencies, generated event counts, integrated luminosity and relevant correction factors.

## 12. Reconstructed Jet Selection

### 12.1 Working selection

The same reconstructed jet requirements were applied to both benchmark samples:

- Tight jet identification using the CMS NanoAOD `Jet_jetId` bit.
- Jet transverse momentum pT > 15 GeV.
- Absolute pseudorapidity |eta| < 2.4.
- At least two selected jets per event.
- Event-level missing transverse momentum retained.

### 12.2 Selection efficiency study

The selection was initially evaluated on one inspected ROOT file from each candidate sample.

Fraction of events retaining at least two selected jets:

| Jet pT threshold | QCD | SUSY |
|---|---:|---:|
| 15 GeV | 46.46% | 99.50% |
| 20 GeV | 13.29% | 98.99% |
| 25 GeV | 3.46% | 98.43% |
| 30 GeV | 1.28% | 97.72% |

The 15 GeV threshold was selected because higher thresholds removed a large fraction of the inspected QCD events.

These efficiencies refer to one inspected ROOT file per sample. They are not full-dataset selection efficiency measurements.

### 12.3 Feature extraction

Eleven reconstructed event-level features are used:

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

Generator-level truth information is not used as model input.

### 12.4 Preprocessing and data split

The corrected benchmark contains 5,000 background and 5,000 signal events.

The background split is:

| Subset | Events |
|---|---:|
| Training | 3,500 |
| Validation | 750 |
| Background test | 750 |
| Signal test | 5,000 |

The StandardScaler is fitted only on the 3,500 background training events. The fitted transformation is then applied to the validation, background test and signal test subsets.