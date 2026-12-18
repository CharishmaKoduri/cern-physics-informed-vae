# Experimental Results: Physics-Informed VAE for CMS Collision Events

## 1. Research Question

Can incorporating basic physical constraints into a Variational Autoencoder (VAE) improve its ability to identify unusual particle-collision events compared with a conventional VAE?

This experiment compares a baseline VAE with a Physics-Informed VAE (PI-VAE) using a restricted CMS Monte Carlo benchmark.

The central objective is to investigate whether adding physical consistency constraints changes anomaly-detection performance.

## 2. Dataset and Provenance

The benchmark combines two CMS Open Data Monte Carlo samples:

| Sample | CMS dataset | Events used |
|---|---|---:|
| Background | QCD_Pt-15To20_MuEnrichedPt5 | 5,000 |
| Signal | SUSY_GluGluH_01J_HToAATo4B_Pt150_M-60 | 5,000 |
| **Total** | | **10,000** |

Sources:
- QCD: CERN Open Data record 63164, DOI: 10.7483/OPENDATA.CMS.9GKI.4OVV
- SUSY: CERN Open Data record 64949, DOI: 10.7483/OPENDATA.CMS.CXDW.HFE5

### Source-file sampling

The corrected benchmark was constructed using all 28 ROOT files listed in the dataset manifest:

- 19 QCD background files.
- 9 SUSY signal files.

A reproducible reservoir-sampling procedure was used to sample eligible events from each complete ROOT file. Sampling quotas were approximately balanced across source files, with unused allocations redistributed where necessary.

All 28 files contributed to the final benchmark.

| Sample | Files contributing | Events per file |
|---|---:|---:|
| QCD background | 19 | 263–264 |
| SUSY signal | 9 | 284–590 |

The resulting dataset contains exactly 5,000 events per class.

**Important sampling limitation:** The benchmark is approximately balanced by source file, not weighted according to the physical production rates of the original datasets. It must not be interpreted as a physically representative mixture of CMS collision events.

**Important dataset limitation:** Both samples have generation-level selection biases. The QCD sample is muon-enriched and restricted to a low transverse-momentum range, while the SUSY sample has a generator-level Higgs transverse-momentum requirement.

Consequently, this benchmark does not represent general inclusive Standard Model background and signal distributions.

The results should be interpreted as a restricted benchmark comparison, not as evidence of model-independent new-physics discovery capability.

## 3. Event Selection and Feature Engineering

Events were processed from NanoAOD ROOT files using Uproot and Awkward Array.

The selected jet requirements were:
- Tight jet identification.
- Transverse momentum greater than 15 GeV.
- Absolute pseudorapidity below 2.4.
- At least two selected jets per event.

Eleven reconstructed event-level features were used:

1. Number of selected objects (`n_objects`).
2. Scalar sum of transverse momentum (`ht`).
3. Missing transverse momentum (`met`).
4. Leading-object transverse momentum (`leading_pt`).
5. Subleading-object transverse momentum (`subleading_pt`).
6. Invariant mass of the leading pair (`leading_pair_mass`).
7. Angular separation of the leading pair (`delta_r`).
8. Transverse sphericity (`sphericity`).
9. Mean absolute pseudorapidity (`mean_abs_eta`).
10. Normalized transverse momentum balance in x (`balance_x`).
11. Normalized transverse momentum balance in y (`balance_y`).

Generator-level information was not used as model input.

## 4. Data Preprocessing and Splitting

The corrected benchmark contains 5,000 background events and 5,000 signal events.

Only background events were divided into training, validation and test sets:

| Split | Background events |
|---|---:|
| Training (70%) | 3,500 |
| Validation (15%) | 750 |
| Background test (15%) | 750 |

All 5,000 signal events were reserved for evaluation.

A StandardScaler was fitted exclusively on the background training set. The fitted transformation was then applied to validation, background test and signal test data.

This prevents signal information from influencing training or preprocessing.

The final evaluation set contains 5,750 events:
- 750 held-out background events.
- 5,000 held-out signal events.

## 5. Model Architecture

Both models use the same VAE architecture:

- Input dimension: 11.
- Hidden dimensions: 32 and 16.
- Latent dimension: 4.
- Encoder: 11 → 32 → 16 → latent parameters.
- Decoder: latent representation → 16 → 32 → 11.
- Activation: ReLU.
- Reconstruction objective: mean squared error.
- Regularization: KL divergence.

The baseline VAE uses the conventional reconstruction-plus-KL objective.

## 6. Physics-Informed Objective

The PI-VAE adds a differentiable physics constraint to the conventional VAE loss.

The constraint includes:

- Non-negativity of selected physical quantities.
- Sphericity bounded between zero and one.
- Leading-object momentum not smaller than subleading-object momentum.
- HT greater than or equal to the sum of leading and subleading transverse momenta.
- Minimum selected-object multiplicity of two.
- Consistency between the original and reconstructed HT residual.

The total objective is:

\[
L_{\mathrm{PI-VAE}} =
L_{\mathrm{VAE}} +
\lambda L_{\mathrm{physics}}
\]

The physics loss combines scale-normalized domain penalties and reconstruction consistency.

Two physics weights were evaluated:

- λ = 0.1
- λ = 0.5

The physics-informed loss was non-zero during training for both configurations.

## 7. Training Configuration

| Parameter | Value |
|---|---:|
| Data-sampling random seed | 42 |
| Data-splitting random seed | 42 |
| Model random seed | 7 |
| Maximum epochs | 30 |
| Batch size | 256 |
| Learning rate | 0.001 |
| Beta (KL weight) | 1.0 |
| Early stopping patience | 6 |
| Device | CPU |
| Physics weights | 0.1 and 0.5 |

All models used the same background training and validation data.

Training outcomes:

- Baseline VAE: 17 epochs.
- PI-VAE, weight 0.1: 17 epochs.
- PI-VAE, weight 0.5: 13 epochs.

The best validation checkpoints occurred at epoch 11 for the baseline and PI-VAE with weight 0.1, and epoch 7 for PI-VAE with weight 0.5.

## 8. Evaluation Methodology

Anomaly scores were calculated using per-event reconstruction mean squared error.

The models were evaluated on:
- 750 held-out background events.
- 5,000 held-out SUSY signal events.

Evaluation metrics included:
- ROC-AUC.
- Precision-Recall AUC.
- Signal efficiency at 1% background false-positive rate.
- Signal efficiency at 5% background false-positive rate.

The evaluation set contains 5,750 events, of which approximately 86.96% are signal.

Therefore, its PR-AUC should not be interpreted as representative of a realistic collision-event prevalence.

## 9. Experimental Results

### 9.1 Corrected benchmark comparison

The following results were obtained using the corrected 10,000-event benchmark.

| Model | Physics weight | ROC-AUC | PR-AUC |
|---|---:|---:|---:|
| Baseline VAE | 0.0 | 0.9991867 | 0.9998860 |
| PI-VAE | 0.1 | 0.9991880 | 0.9998862 |
| PI-VAE | 0.5 | 0.9991888 | 0.9998862 |

Signal efficiencies:

| Model | Signal efficiency at 1% FPR | Signal efficiency at 5% FPR |
|---|---:|---:|
| Baseline VAE | 0.9972 | 0.9980 |
| PI-VAE (0.1) | 0.9972 | 0.9980 |
| PI-VAE (0.5) | 0.9972 | 0.9980 |

All models were evaluated on the same 5,750 events.

The AUC differences between the baseline and PI-VAE configurations are extremely small. Both physics weights produce identical signal efficiencies at the reported operating points.

### 9.2 Training observations

The best-checkpoint training results were:

| Model | Best epoch | Best validation loss | Reconstruction loss | KL loss | Physics loss |
|---|---:|---:|---:|---:|---:|
| Baseline VAE | 11 | 0.889997 | 0.888505 | 0.001492 | 0 |
| PI-VAE (0.1) | 11 | 0.929329 | 0.888580 | 0.001505 | 0.392437 |
| PI-VAE (0.5) | 7 | 1.086525 | 0.888294 | 0.002756 | 0.390949 |

The physics loss is non-zero for both PI-VAE configurations, confirming that the additional objective contributes to training.

The total validation objective includes the weighted physics penalty for PI-VAE. Therefore, total validation losses should not be compared directly as if they were identical reconstruction-only objectives.

The reconstruction losses remain very close across all three models.

### 9.3 Interpretation of the comparison

Increasing the physics weight from 0.1 to 0.5 did not produce a meaningful improvement in the reported signal efficiencies.

Although the PI-VAE configurations have marginally higher ROC-AUC and PR-AUC values, these differences are too small to establish a meaningful performance advantage.

The results indicate that the physics-informed objective changes the training process without substantially changing the anomaly-discrimination performance on this benchmark.

### 9.4 Historical benchmark results

An earlier experiment used a sequentially sampled benchmark with less balanced contributions from individual ROOT files.

Its results are retained in `reports/experiment_comparison.csv` for historical reference.

Those results are not combined with the corrected benchmark results and are not used for the primary conclusions of this report.

## 10. Interpretation

The corrected experiment demonstrates that the implemented physics-consistency objective is active during training.

However, neither tested physics weight produced a meaningful improvement in anomaly discrimination on this benchmark.

The near-identical reconstruction losses and evaluation metrics suggest that the additional constraint had limited influence on the relative discrimination between the selected background and signal samples.

This is a useful null result: incorporating a physics-informed term does not automatically improve anomaly detection performance.

The effectiveness of such constraints depends on the chosen physical relationships, dataset composition, model architecture and training procedure.

The extremely high discrimination metrics must also be interpreted in the context of the different generator-level selections applied to the two samples. They do not establish general-purpose anomaly-detection performance on real CMS collision data.

## 11. Limitations

1. **Generation-level bias:** The QCD and SUSY samples have different generator-level selection requirements and are not representative of inclusive background and signal populations.

2. **File-balanced sampling:** Events were approximately balanced across source files rather than weighted according to physical event production rates.

3. **Restricted benchmark:** Only one background sample and one signal benchmark were used.

4. **Limited background test size:** The background test set contains 750 events. This limits the statistical resolution of low false-positive-rate measurements.

5. **Class prevalence:** The evaluation set contains a high signal fraction. PR-AUC is consequently not representative of realistic collision-event prevalence.

6. **No absolute normalization:** Cross sections, filter efficiencies, integrated luminosity and event-weight corrections were not established for a defensible yield calculation. No absolute event yields or discovery significance are claimed.

7. **Single random seed:** Results were obtained using one fixed training and data-splitting seed. Variability across independent runs has not been measured.

8. **Limited constraint study:** Only one physics-consistency formulation and two physics weights were evaluated.

9. **No systematic uncertainty study:** Detector, reconstruction and modelling systematic uncertainties were not evaluated.

10. **No real-data anomaly validation:** The experiment does not establish the behaviour of the trained models on an independent real-data sample.

These limitations restrict the conclusions to the implemented benchmark and experimental setup.

## 12. Conclusion

A conventional VAE and a physics-informed VAE were implemented and evaluated using a restricted CMS Monte Carlo benchmark containing 10,000 events.

The corrected benchmark uses 5,000 QCD background events and 5,000 SUSY signal events, sampled from all 28 ROOT source files using an approximately file-balanced procedure.

The PI-VAE incorporated scale-normalized physical-domain penalties and a reconstruction-consistency constraint.

The additional physics loss was active during training, but the two tested physics weights did not produce a meaningful improvement in anomaly-ranking performance relative to the baseline VAE.

The experiment therefore does not establish a performance advantage for the implemented PI-VAE.

Instead, it provides a reproducible comparison and highlights the importance of dataset provenance, sampling methodology, physically meaningful constraints and independent evaluation in scientific machine learning.

## 13. Future Work

Potential extensions include:

- Testing more representative and independently selected background samples.
- Repeating experiments across multiple random seeds.
- Investigating alternative physics constraints and their effect on reconstruction quality.
- Evaluating robustness across different event selections.
- Incorporating verified event weights and normalization where appropriate.
- Comparing against additional unsupervised anomaly-detection methods.
- Testing the trained models on independent real CMS collision data where appropriate.

## 14. Reproducibility and Project Artifacts

The repository includes:
- ROOT data ingestion and event feature extraction.
- Dataset construction and preprocessing.
- Baseline VAE and PI-VAE implementations.
- Physics constraint functions.
- Training and checkpoint evaluation pipelines.
- Automated tests.
- Dataset provenance and experimental-design documentation.
- Corrected benchmark metadata and source manifest.
- Consolidated comparison table and research outputs.

The corrected benchmark and metadata are available in:

- `data/processed/cms_benchmark_corrected.npz`
- `data/processed/cms_benchmark_corrected_metadata.json`
- `data/processed/dataset_manifest.csv`

Corrected experiment outputs are available in:

- `results_corrected_weight_01/`
- `results_corrected_weight_05/`
- `reports/corrected_experiment_comparison.csv`

The historical experiment outputs are retained separately.

The project is intended as a reproducible research prototype, not a validated particle-discovery system.
