# Experimental Design: Physics-Informed VAE

## 1. Research Objective

Investigate whether incorporating basic physical constraints into a Variational Autoencoder (VAE) improves its ability to identify unusual particle-collision events compared with a conventional VAE.

The project uses unsupervised learning: models are trained using background Monte Carlo events without exposure to the held-out signal sample.

## 2. Research Question

Can physics-informed representation learning improve anomaly detection performance compared with a conventional Variational Autoencoder?

The experiment tests this question empirically. A performance improvement is not assumed.

## 3. Experimental Strategy

The completed benchmark compares:

- A conventional Variational Autoencoder (VAE).
- A Physics-Informed Variational Autoencoder (PI-VAE).

The background sample is divided into training, validation and test subsets. The signal sample is excluded from training and validation and used only for evaluation.

Both models use the same preprocessing, background splits and evaluation events.

The completed study uses restricted CMS Monte Carlo samples. A complementary real-data application study has not been completed and is outside the scope of the current results.

## 4. Dataset Roles

| Dataset | Purpose | Usage |
|---|---|---|
| QCD_Pt-15To20_MuEnrichedPt5 | Background benchmark | Training, validation and background testing |
| SUSY_GluGluH_01J_HToAATo4B_Pt150_M-60 | Held-out signal benchmark | Evaluation only |

The constructed benchmark contains 10,000 selected events:

- 5,000 QCD background events.
- 5,000 SUSY signal events.

**Important:** These samples have different generation-level selection requirements. The benchmark is restricted and must not be interpreted as representative of inclusive Standard Model background or general new-physics signals.

## 5. Models

### Baseline VAE

A conventional Variational Autoencoder trained using reconstruction loss and KL divergence.

### Physics-Informed VAE

Uses the same basic architecture as the baseline VAE, with an additional differentiable physics-consistency objective.

The PI-VAE was evaluated using physics weights of 0.1 and 0.5.

## 6. Evaluation Principles

- Signal events must not be used for model training or validation.
- Preprocessing parameters must be fitted only on background training events.
- Labels are used for evaluation, not unsupervised training.
- Evaluate ROC-AUC and PR-AUC.
- Measure signal efficiency at selected background false-positive rates.
- Report the evaluation sample size and class composition.
- Interpret results in the context of dataset selection bias.
- Report negative and inconclusive results honestly.

## 7. Scientific Limitations

- Monte Carlo simulation does not perfectly reproduce detector data.
- The selected QCD sample is muon-enriched and restricted in parton-level transverse momentum.
- The SUSY sample has a generator-level Higgs transverse-momentum requirement.
- The two samples are not representative of inclusive background and signal populations.
- Signal efficiency depends on the selected signal benchmark.
- High signal prevalence in the evaluation set affects PR-AUC interpretation.
- Anomaly scores do not establish the presence of new physics.
- The current experiment does not establish model-independent discovery sensitivity.

## 8. Implementation and Experimental Status

The main experimental pipeline is implemented:

- NanoAOD ROOT ingestion using Uproot and Awkward Array.
- Reconstructed event selection and feature engineering.
- Dataset construction and provenance tracking.
- Background-only preprocessing and splitting.
- Baseline VAE and PI-VAE implementation.
- Differentiable physics constraints.
- Training, checkpointing and anomaly-score evaluation.
- Automated tests.

The benchmark contains 10,000 selected events, with 5,000 events per class.

The full automated test suite has passed 56 tests in the latest recorded run.

See `reports/experimental_results.md` for the completed experiment, numerical results and interpretation.

## 9. CMS Dataset Provenance

### 9.1 Background Monte Carlo

- Dataset: `QCD_Pt-15To20_MuEnrichedPt5`
- Format: NanoAODSIM
- Campaign: `RunIISummer20UL16NanoAODv9`
- Events listed: 4,529,975
- Files listed: 19
- Approximate size: 4.32 GiB
- CERN Open Data record: https://opendata.cern.ch/record/cms-63164
- DOI: 10.7483/OPENDATA.CMS.9GKI.4OVV

This is a muon-enriched QCD sample with a restricted generator-level pThat range. It is not an inclusive Standard Model background sample.

### 9.2 Signal Monte Carlo

- Dataset: `SUSY_GluGluH_01J_HToAATo4B_Pt150_M-60`
- Format: NanoAODSIM
- Campaign: `RunIISummer20UL16NanoAODv9`
- Events listed: 117,219
- Files listed: 9
- Approximate size: 271 MiB
- CERN Open Data record: https://opendata.cern.ch/record/cms-64949
- DOI: 10.7483/OPENDATA.CMS.CXDW.HFE5

The intended signal topology is H -> AA -> 4b, with a generator-level Higgs transverse-momentum requirement.

### 9.3 Dataset manifest

The project maintains a manifest containing 28 ROOT file entries:

- 19 QCD files.
- 9 SUSY files.

The manifest records dataset identifiers, filenames, file IDs, file sizes, checksums, availability and ROOT URIs.

See `data/processed/dataset_manifest.csv` and `docs/DATASET_PROVENANCE.md`.

## 10. Generator-Level Signal Validation

A generator-level diagnostic was performed on one inspected SUSY ROOT file containing 6,630 events.

The diagnostic found:

- All 6,630 events contain a Higgs boson (PDG ID 25).
- All 6,630 events contain two direct A-boson daughters (PDG ID 36) from a Higgs boson.
- All 6,630 events contain four direct bottom/anti-bottom quark daughters (absolute PDG ID 5) from A bosons.
- No invalid generator mother indices were detected.

This supports the intended H -> AA -> 4b topology in the inspected file. It does not establish that every event in the full dataset has been independently validated.

Generator-level information is reserved for validation and is not supplied to the anomaly-detection models.

## 11. Dataset Normalization and Limitations

### 11.1 QCD background

The inspected QCD generator configuration specifies:

- Parton-level pThat range: 15–20 GeV.
- Muon enrichment requirement: muon pT above 5 GeV.
- Generator cross section: 847,500,000 pb.
- Generator filter efficiency: 0.0034.

The product of the configured cross section and filter efficiency is 2,881,500 pb. This value has not been reconciled with the published dataset normalization.

The sample is therefore used as a restricted benchmark, not as an inclusive representation of Standard Model backgrounds.

### 11.2 SUSY signal

The inspected SUSY sample has the generator-level topology H -> AA -> 4b and a Higgs pT requirement above 150 GeV.

The inspected file contains 6,630 events. The dataset catalogue lists 117,219 events across nine files.

Generator weights were unity in the inspected file. An authoritative cross section and final filter efficiency have not been established.

No absolute signal-yield prediction is made.

### 11.3 Normalization policy

The experiment focuses on:

- Event-level anomaly scores.
- Shape-based comparisons.
- Background false-positive rates.
- Signal-versus-background discrimination metrics.

Absolute expected event yields and discovery significance are not claimed without validated cross sections, filter efficiencies, integrated luminosity and correction factors.

## 12. Reconstructed Jet Selection

The common reconstructed-object selection is:

- Tight jet identification using the CMS NanoAOD `Jet_jetId` bit.
- Jet transverse momentum pT > 15 GeV.
- Absolute pseudorapidity |eta| < 2.4.
- At least two selected jets per event.
- Retention of event-level MET.

The same reconstructed-object requirements are applied to both samples.

### 12.1 Selection efficiency study

A preliminary selection study was performed using one inspected ROOT file from each sample.

Fraction of events retaining at least two selected jets:

| Jet pT threshold | QCD | SUSY |
|---|---:|---:|
| 15 GeV |