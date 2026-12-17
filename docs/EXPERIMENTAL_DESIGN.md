

\# Experimental Design: Physics-Informed VAE



\## 1. Research Objective



Investigate whether a Physics-Informed Variational Autoencoder (PI-VAE) can learn the feature distribution of Standard Model collision events and identify anomalous events without exposure to a specific Beyond Standard Model signal during training.



\## 2. Research Question



Can physics-informed representation learning improve model-independent anomaly detection compared with a conventional Variational Autoencoder?



\## 3. Experimental Strategy



The project will use an unsupervised learning approach.



A Standard Model Monte Carlo background sample will be used to train the anomaly-detection models. Independent background and signal Monte Carlo samples will be reserved for evaluation.



Real CMS collision data will be used for a complementary application study.



\## 4. Dataset Roles



| Dataset | Purpose | Training |

|---|---|---|

| Standard Model MC | Learn background distribution | Yes |

| Independent Standard Model MC | Background evaluation | No |

| Beyond Standard Model signal MC | Anomaly sensitivity evaluation | No |

| CMS Run2016H DoubleMuon | Real-data application study | No |



\## 5. Models



\- Conventional Variational Autoencoder (VAE)

\- Physics-Informed Variational Autoencoder (PI-VAE)



Both models will use consistent data splits and comparable evaluation procedures.



\## 6. Evaluation Principles



\- Signal samples must not be used for model training.

\- Test samples must remain independent of training.

\- Labels are used for evaluation, not unsupervised training.

\- Evaluate background rejection and signal efficiency.

\- Compare ROC-AUC and PR-AUC while accounting for class imbalance.

\- Investigate simulation-to-data differences.

\- Report negative and inconclusive results honestly.



\## 7. Scientific Limitations



\- Monte Carlo simulation does not perfectly reproduce detector data.

\- Real collision data are not guaranteed to be signal-free.

\- Anomaly scores do not automatically establish the presence of new physics.

\- Signal efficiency depends on the chosen signal benchmark.

\- Model-independent sensitivity must be tested across multiple signal hypotheses.



\## 8. Current Status



Research strategy defined provisionally.



Dataset selection, event selection, preprocessing, and data splitting remain to be completed.





\## 9. Candidate CMS Datasets



\### Real collision data



\- Dataset: DoubleMuon Run2016H

\- Format: NanoAOD

\- Campaign: UL2016 NanoAODv9

\- Purpose: Real-data application and anomaly-score study.

\- CERN record: https://opendata.cern.ch/record/cms-30555



\### Background Monte Carlo candidate



\- Dataset: QCD\_Pt-15To20\_MuEnrichedPt5

\- Format: NanoAODSIM

\- Campaign: RunIISummer20UL16NanoAODv9

\- Events: 4,529,975

\- Files: 19

\- Size: 4.3 GiB

\- Purpose: Candidate Standard Model background.

\- CERN record: https://opendata.cern.ch/record/cms-63164

\- Caveat: Muon-enriched generation; suitability for the final event selection must be validated.



\### Signal Monte Carlo candidate



\- Dataset: SUSY\_GluGluH\_01J\_HToAATo4B\_Pt150\_M-60

\- Format: NanoAODSIM

\- Campaign: RunIISummer20UL16NanoAODv9

\- Events: 117,219

\- Files: 9

\- Size: 270.9 MiB

\- Purpose: Held-out signal benchmark.

\- CERN record: https://opendata.cern.ch/record/cms-64949



\### Selection status



All three are candidate datasets, not yet approved for the final experiment.


#### Generator-level signal topology validation

Inspected the CERN Open Data SUSY ROOT file containing 6,630 events.

The generator-level decay-chain diagnostic found:

- All 6,630 events contain a Higgs boson (PDG ID 25).
- All 6,630 events contain two direct A-boson daughters (PDG ID 36) from a Higgs boson.
- All 6,630 events contain four direct bottom/anti-bottom quark daughters (|PDG ID| = 5) from A bosons.
- No invalid generator mother indices were detected.

This confirms the intended H -> AA -> 4b decay topology at generator level in the inspected file.

Reconstructed-level validation is different:
- Every event has at least one reconstructed jet with `Jet_hadronFlavour = 5`.
- 930 events (14.0%) have at least four such reconstructed jets.
- Generator ancestry and reconstructed jet flavour must not be treated as equivalent.

The generator-level information is reserved for validation and evaluation, not as input to the unsupervised anomaly-detection model.

**Limitation:** This validation covers one ROOT file, not every file in the full SUSY dataset.


Pending checks:

\- Verify compatible event and object branches.

\- Inspect generator weights and cross sections.

\- Check trigger and selection compatibility.

\- Validate background composition and signal topology.

\- Confirm that the chosen event selection is appropriate for all samples.


## 10. Dataset normalization and limitations

### QCD background candidate

The inspected QCD sample is the
`QCD_Pt-15To20_MuEnrichedPt5` dataset.

Its generator configuration specifies:
- Parton-level pT-hat range: 15–20 GeV.
- Muon enrichment requirement: muon pT above 5 GeV.
- Generator cross section: 847,500,000 pb.
- Generator filter efficiency: 0.0034.

The product of the configured cross section and filter efficiency
is 2,881,500 pb. This value requires reconciliation with the
published dataset normalization before any absolute event-yield
prediction is attempted.

This sample is a restricted QCD component, not an inclusive
representation of Standard Model backgrounds. It will not be
treated as the sole representative background for final
scientific conclusions.

### SUSY signal candidate

The inspected SUSY sample has the generator-level topology
H -> AA -> 4b, with a Higgs boson pT requirement above 150 GeV.

The inspected file contains 6,630 events. The full dataset
catalogue lists 117,219 events across nine files.

The generator event weights are unity in the inspected file.
An authoritative cross section and final filter efficiency
have not yet been established.

The sample will be treated as a held-out signal benchmark.
No absolute signal-yield prediction will be made.

### Normalization policy

The initial anomaly-detection study will focus on:
- Event-level anomaly scores.
- Shape-based comparisons.
- Background false-positive rates.
- Signal-versus-background discrimination metrics.

Absolute expected event yields and discovery significance
will not be claimed without validated cross sections,
filter efficiencies, luminosity and correction factors.

All generator-level signal information will be reserved
for validation and evaluation, not used as model inputs.

These limitations will be revisited if additional
normalization information becomes available.


## 11. Reconstructed jet selection study

### Working selection

The initial common reconstructed-jet selection is:

- Tight jet identification using the CMS NanoAOD `Jet_jetId` bit.
- Jet transverse momentum pT > 15 GeV.
- Absolute pseudorapidity |eta| < 2.4.
- At least two selected jets per event.
- Retain event-level MET.

The same reconstructed-object requirements will be applied to
background and signal samples.

### Selection efficiency study

The selection was evaluated on one inspected ROOT file
from each candidate sample.

Fraction of events retaining at least two selected jets:

| Jet pT threshold | QCD | SUSY |
|---|---:|---:|
| 15 GeV | 46.46% | 99.50% |
| 20 GeV | 13.29% | 98.99% |
| 25 GeV | 3.46% | 98.43% |
| 30 GeV | 1.28% | 97.72% |

The 15 GeV threshold is provisionally preferred because
higher thresholds remove a large fraction of the inspected
QCD events.

### Important sample-comparability limitation

The QCD candidate is a muon-enriched pThat 15–20 GeV
sample. The SUSY candidate requires a generator-level
Higgs boson pT above 150 GeV.

Their generator-level selections are therefore substantially
different. Identical reconstructed-object cuts do not remove
this generation-level bias.

Consequently, signal-versus-background results using these
samples will be described as restricted benchmark results,
not as model-independent discovery sensitivity.

### Scope

The selection efficiencies above refer to one inspected
ROOT file per sample. They are not full-dataset efficiency
measurements.
