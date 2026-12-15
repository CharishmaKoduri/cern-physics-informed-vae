# Phase 1.4 — Physics Definitions, Units and Data Quality

## 1. Dataset under validation

- Experiment: CMS
- Source: CERN Open Data
- Dataset: Run2016H / DoubleMuon
- Format: NanoAOD, UL2016, NanoAODv9
- ROOT tree: Events
- File entries: 2,147,195
- Validation sample: first 1,000 entries, plus diagnostic windows
  [1,000, 2,000), [10,000, 11,000), and [100,000, 101,000).
- Event labels: -1 (unlabelled real collision data).

The 1,000-event sample is a pipeline validation sample, not a statistically
representative analysis of the full dataset.

## 2. Input collection and units

The loader currently prefers the Jet collection when Jet branches are
available, otherwise it can use the configured alternative object collection.

For this Run-2 NanoAODv9 sample, Jet represents AK4 PF CHS jets with
jet-energy corrections applied. The stored collection has a basic
transverse-momentum threshold of approximately 15 GeV.

| Input | Meaning | Unit |
|---|---|---|
| Jet_pt | Jet transverse momentum | GeV |
| Jet_eta | Jet pseudorapidity | Dimensionless |
| Jet_phi | Jet azimuthal angle | Radians |
| Jet_mass | Jet invariant mass | GeV |
| MET_pt | Missing transverse momentum magnitude | GeV |
| MET_phi | Missing transverse momentum azimuth | Radians |
| PuppiMET_pt/phi | Alternative PUPPI MET representation | GeV / radians |

The current loader selects a complete MET branch pair. It prefers
MET_pt + MET_phi and falls back to PuppiMET_pt + PuppiMET_phi when the
standard pair is incomplete.

The current baseline therefore uses standard MET when both definitions
are available. PUPPI MET is reserved for a later controlled comparison.

## 3. Derived feature definitions

| Feature | Definition | Unit |
|---|---|---|
| n_objects | Number of objects in the selected collection | Count |
| ht | Scalar sum of selected-object pT | GeV |
| met | Selected MET magnitude | GeV |
| leading_pt | Highest selected-object pT | GeV |
| subleading_pt | Second-highest selected-object pT | GeV |
| leading_pair_mass | Invariant mass of the two highest-pT objects | GeV |
| delta_r | sqrt((delta_eta)^2 + (delta_phi)^2) for the leading pair | Dimensionless |
| sphericity | Transverse momentum-tensor sphericity | Dimensionless |
| mean_abs_eta | Mean absolute pseudorapidity of selected objects | Dimensionless |
| balance_x | Normalized x component of selected-object plus MET transverse momentum | Dimensionless |
| balance_y | Normalized y component of selected-object plus MET transverse momentum | Dimensionless |

The leading pair is defined after sorting objects by descending pT.
The invariant mass uses the stored object masses when available. If a mass
branch is absent, the current loader uses zero mass as an approximation.
This approximation must be disclosed in any results produced from such a file.

The balance variables use the selected object collection and MET:
the numerator is the vector sum of the selected objects' transverse
momenta and the MET vector; the denominator is HT + MET + epsilon.

These variables are not a complete event-level transverse momentum
conservation test. The selected collection may omit other reconstructed
objects and soft activity, and the MET definition has its own reconstruction
and correction conventions.

## 4. Undefined feature conventions

Some observables are not physically defined for every event.

| Observable | Minimum multiplicity | Current convention if undefined |
|---|---:|---|
| leading_pt | 1 | 0 |
| subleading_pt | 2 | 0 |
| leading_pair_mass | 2 | 0 |
| delta_r | 2 | 0 |
| sphericity | 1 | 0 |
| mean_abs_eta | 1 | 0 |
| balance_x/y | Current implementation uses selected-object convention | 0 for zero-object events |

A zero in these columns is therefore not always a measured physical zero.
In particular, a zero pair mass or delta-R can indicate that fewer than
two objects were available. A zero sphericity can indicate an empty event.

The current feature matrix retains these conventions for compatibility.
A later experimental-design phase should evaluate explicit validity masks
or another missing-observable treatment before model training.

## 5. First 1,000-event data-quality findings

The actual CERN ROOT file was read successfully through Uproot using
remote access. The loader returned:

- Feature matrix shape: (1000, 11)
- Label shape: (1000,)
- Real-data labels: -1
- All feature values finite: True
- Events with zero stored jets: 67
- Events with at least one stored jet: 933
- Maximum stored jet multiplicity: 29
- MET range: approximately 0.348 to 227.856 GeV

The zero-object events have zero-filled undefined sphericity and balance
features under the current implementation. This is a documented convention,
not evidence that those events have physically zero sphericity.

The first-1,000-event feature distribution was recorded during Phase 1.3.
It is a diagnostic snapshot and should not be treated as a full-dataset
distribution.

## 6. Jet identification diagnostics

For the first 1,000 events:

- Total stored jets: 7,651
- Jet_jetId values:
  - 0: 4,015
  - 2: 4
  - 6: 3,632
- Jets passing the tight-ID bit: 3,636
- Tight-ID jet fraction: approximately 47.52%
- Events with at least one original jet: 933
- Events with at least one tight-ID jet: 853
- Events losing all jets after tight ID: 80
- Events with zero tight-ID jets: 147

For the UL2016 mapping documented by CMS, value 2 passes tight ID but
not tight-lepton-veto ID; value 6 passes both. Value 0 fails the tight
working point.

This is a large enough change to the selected event content that jet-ID
selection must be treated as an explicit analysis choice, not an invisible
preprocessing step.

The current ingestion baseline does not apply an additional Jet_jetId cut.
A later baseline-selection study should compare inclusive and tight-ID
samples and report changes in event retention, jet multiplicity, and
feature distributions.

## 7. Pileup-ID policy

Jet_puId is present in the source. CMS documentation specifically warns
that NanoAODv9 UL2016 production requires special care because of a
pileup-ID production bug.

No generic Jet_puId threshold is applied in this project at this stage.
The exact UL2016 prescription must be verified before using pileup ID
as a selection requirement.

## 8. Primary-vertex diagnostic

PV_npvs and PV_npvsGood were inspected in four separate 1,000-entry windows.

For entries 0-999:
- 985 events have PV_npvs = 1.
- The same 985 events have PV_npvsGood = 0.
- The window contains only 16 unique PV positions.

For entries 1,000-1,999:
- PV multiplicities vary substantially.
- All 1,000 events have unique PV positions.

For entries 10,000-10,999:
- PV multiplicities vary substantially.
- All 1,000 events have unique PV positions.

For entries 100,000-100,999:
- PV multiplicities vary substantially.
- The observed multiplicities are again not concentrated at one vertex.

CMS defines a good primary vertex using:
!isFake, ndof > 4, abs(z) <= 24, and transverse position rho <= 2.

Consequently, PV_npvs = 1 and PV_npvsGood = 0 are not inherently
contradictory. The unusual concentration in the first 1,000 entries is
recorded as a local sample anomaly requiring follow-up, not proof of
whole-file corruption.

These four windows do not establish the quality of every event in the file.

## 9. Selection policy at the end of Phase 1

The current baseline is intentionally conservative:

1. Read the stored NanoAOD object collection.
2. Sort selected objects by descending pT for leading-object features.
3. Use a complete MET branch pair.
4. Do not silently impose an additional pT, eta, jet-ID, or pileup-ID cut.
5. Preserve unlabelled real-data labels as -1.
6. Keep zero-filled undefined features documented as such.
7. Do not interpret the selected-object-plus-MET balance as exact
   full-event momentum conservation.

Phase 2 must define and justify the analysis selection before finalizing
the experimental dataset. It should compare inclusive and tight-ID
selection and assess standard MET versus PUPPI MET as controlled variants.

## 10. Known limitations

- The first 1,000 events are not a representative full-file sample.
- The selected collection is already subject to NanoAOD object storage
  and preselection requirements.
- No additional jet-lepton overlap cleaning is currently applied.
- No additional jet-ID or pileup-ID selection is currently applied.
- Missing object mass is approximated as zero if the branch is unavailable.
- Undefined observables are represented by zero without separate validity
  indicators in the current 11-feature matrix.
- The transverse balance features do not enforce full event conservation.
- DoubleMuon data has dataset and trigger selection biases.
- Real collision data are unlabelled and are not pure Standard Model
  background labels.

## 11. References

1. CMS WorkBookNanoAOD:
   https://twiki.cern.ch/twiki/bin/view/CMSPublic/WorkBookNanoAOD

2. CMS Open Data Workshop — Physics Objects: Jets and MET:
   https://cms-opendata-workshop.github.io/workshop2024-lesson-physics-objects/instructor/04-jetmet.html

3. CERN Open Data NanoAOD dataset semantics:
   https://opendata.cern.ch/eos/opendata/cms/dataset-semantics/

4. CMS NanoAOD primary-vertex selection implementation:
   https://github.com/cms-sw/cmssw/blob/master/PhysicsTools/NanoAOD/python/vertices_cff.py

## 12. Phase 1.4 conclusion

Physics feature meanings, units, multiplicity-dependent validity,
MET branch pairing, jet-ID behavior, pileup-ID caveats, and primary-vertex
quality observations have been reviewed and documented.

The ingestion pipeline is validated on a 1,000-event real CERN sample,
with separate NanoAOD-like fixture tests.

No new physics selection is silently introduced during this validation
phase. The pipeline is ready to proceed to Phase 2: experimental dataset
design and explicit selection strategy.
