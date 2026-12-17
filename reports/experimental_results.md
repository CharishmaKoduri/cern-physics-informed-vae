# Experimental Results: Physics-Informed VAE for CMS Collision Events

## 1. Research Question

Can incorporating basic physical constraints into a Variational Autoencoder (VAE) improve its ability to identify unusual particle-collision events compared with a conventional VAE?

This experiment compares a baseline VAE with a Physics-Informed VAE (PI-VAE) using a restricted CMS Monte Carlo benchmark.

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

**Important dataset limitation:** Both samples have generation-level selection biases. The QCD sample is muon-enriched and restricted to a low transverse-momentum range, while the SUSY sample has a generator-level Higgs transverse-momentum requirement. Consequently, this benchmark does not represent general inclusive Standard Model background and signal distributions.

The results should be interpreted as a restricted benchmark comparison, not as evidence of model-independent new-physics discovery capability.

## 3. Event Selection and Feature Engineering

Events were processed from NanoAOD ROOT files using Uproot and Awkward Array.

The selected jet requirements were:
- Tight jet identification.
- Transverse momentum greater than 15 GeV.
- Absolute pseudorapidity below 2.4.
- At least two selected jets per event.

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

Generator-level information was not used as model input.

## 4. Data Preprocessing and Splitting

The benchmark contains 5,000 background events and 5,000 signal events.

Only background events were divided into training, validation and test sets:

| Split | Background events |
|---|---:|
| Training (70%) | 3,500 |
| Validation (15%) | 750 |
| Background test (15%) | 750 |

All 5,000 signal events were reserved for evaluation.

A StandardScaler was fitted exclusively on the background training set. The fitted transformation was then applied to validation, background test and signal test data.

This prevents signal information from influencing training or preprocessing.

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

where the physics loss combines scale-normalized domain penalties and reconstruction consistency.

Two physics weights were evaluated:

- lambda = 0.1
- lambda = 0.5

The physics-informed loss was active during training.

## 7. Training Configuration

| Parameter | Value |
|---|---:|
| Random seed | 7 |
| Maximum epochs | 30 |
| Batch size | 256 |
| Learning rate | 0.001 |
| Beta (KL weight) | 1.0 |
| Early stopping patience | 6 |
| Device | CPU |
| Physics weights | 0.1 and 0.5 |

All models used the same background training and validation data.

Early stopping terminated training after 14 epochs. The best validation checkpoint occurred at epoch 8.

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

The evaluation set contains 5,750 events, of which approximately 86.96% are signal. Therefore, its PR-AUC should not be interpreted as representative of a realistic collision-event prevalence.

## 9. Experimental Results

### 9.1 Model comparison

| Model | Physics weight | ROC-AUC | PR-AUC |
|---|---:|---:|---:|
| Baseline VAE | 0.0 | 0.9995381 | 0.9999309 |
| PI-VAE | 0.1 | 0.9995381 | 0.9999309 |
| PI-VAE | 0.5 | 0.9995376 | 0.9999308 |

The signal efficiencies were:

| Model | Signal efficiency at 1% FPR | Signal efficiency at 5% FPR |
|---|---:|---:|
| Baseline VAE | 0.9942 | 0.999 |
| PI-VAE (0.1) | 0.9942 | 0.999 |
| PI-VAE (0.5) | 0.9942 | 0.999 |

All models were evaluated on the same 5,750 events.

### 9.2 Training observations

All three experiments reached their best validation checkpoint at epoch 8 and stopped after 14 epochs.

The physics loss was non-zero for the PI-VAE, confirming that the additional objective contributed to training.

At the best checkpoint:

| Model | Reconstruction loss | KL loss | Physics loss |
|---|---:|---:|---:|
| Baseline VAE | 1.166395 | 0.002771 | 0 |
| PI-VAE (0.1) | 1.166367 | 0.002789 | 0.557604 |
| PI-VAE (0.5) | 1.166411 | 0.003058 | 0.556939 |

The total validation objective includes the physics penalty for PI-VAE. Therefore, total validation losses should not be compared directly as if they were identical reconstruction-only objectives.

### 9.3 Anomaly-score comparison

For physics weight 0.1, the PI-VAE produced slightly different anomaly scores from the baseline:

- Maximum absolute score difference: approximately 1.7173.
- Mean absolute score difference: approximately 0.0340.
- Score correlation: approximately 0.999999998.

Despite changes in absolute scores, the event ranking was almost unchanged.

The ROC-AUC and signal-efficiency metrics also remained effectively unchanged.

## 10. Interpretation

The experiment demonstrates that adding the implemented physics-consistency objective changes the optimization objective and produces non-zero physics loss.

However, neither tested physics weight produced a measurable improvement in anomaly discrimination on this benchmark.

The near-identical reconstruction losses and anomaly-ranking metrics suggest that the additional constraint had limited influence on the relative ordering of events.

This is a useful null result: incorporating a physics-informed term does not automatically improve anomaly detection performance. The effectiveness of such constraints depends on the chosen physical relationships, dataset composition, model architecture and training procedure.

The extremely high discrimination metrics must also be interpreted in the context of the different generator-level selections applied to the two samples.

## 11. Limitations

1. **Generation-level bias:** The QCD and SUSY samples have different generator-level selection requirements and are not representative of inclusive background and signal populations.

2. **Restricted benchmark:** Only one background sample and one signal benchmark were used.

3. **Limited background test size:** The background test set contains 750 events. This limits the statistical resolution of low false-positive-rate measurements.

4. **Class prevalence:** The evaluation set contains a high signal fraction. PR-AUC is consequently not representative of realistic collision-event prevalence.

5. **No absolute normalization:** Cross sections, filter efficiencies, integrated luminosity and event-weight corrections were not established for a defensible yield calculation. No absolute event yields or discovery significance are claimed.

6. **Single random seed:** Results were obtained using one fixed training and data-splitting seed. Variability across independent runs has not been measured.

7. **Limited constraint study:** Only one physics-consistency formulation and two physics weights were evaluated.

8. **No systematic uncertainty study:** Detector, reconstruction and modelling systematic uncertainties were not evaluated.

These limitations restrict the conclusions to the implemented benchmark and experimental setup.

## 12. Conclusion

A conventional VAE and a physics-informed VAE were implemented and evaluated using a restricted CMS Monte Carlo benchmark.

The PI-VAE incorporated scale-normalized physical-domain penalties and a reconstruction-consistency constraint. The additional physics loss was active during training, but the two tested physics weights did not improve anomaly-ranking performance relative to the baseline VAE.

The experiment therefore does not establish a performance advantage for the implemented PI-VAE. Instead, it provides a reproducible comparison and highlights the importance of dataset provenance, physically meaningful constraints and independent evaluation in scientific machine learning.

## 13. Future Work

Potential extensions include:

- Testing more representative and independently selected background samples.
- Repeating experiments across multiple random seeds.
- Investigating alternative physics constraints and their effect on reconstruction quality.
- Evaluating robustness across different event selections.
- Incorporating verified event weights and normalization where appropriate.
- Comparing against additional unsupervised anomaly-detection methods.

## 14. Reproducibility and Project Artifacts

The repository includes:
- ROOT data ingestion and event feature extraction.
- Dataset construction and preprocessing.
- Baseline VAE and PI-VAE implementations.
- Physics constraint functions.
- Training and checkpoint evaluation pipelines.
- Automated tests.
- Dataset provenance and experimental-design documentation.
- Consolidated comparison table and research figures.

The consolidated experimental outputs are available in:

- `reports/experiment_comparison.csv`
- `reports/figures/roc_comparison.png`
- `reports/figures/pr_comparison.png`
- `reports/figures/validation_loss_comparison.png`
- `reports/figures/score_distributions.png`

The project is intended as a reproducible research prototype, not a validated particle-discovery system.