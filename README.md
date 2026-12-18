# Physics-Informed Variational Autoencoder for CMS Collision-Event Anomaly Detection

A reproducible research prototype testing whether physics-informed constraints improve unsupervised anomaly detection in simulated CMS collision events.

**Status:** Corrected experimental benchmark completed
**Language:** Python 3.10  
**Frameworks:** PyTorch, Uproot, Awkward, NumPy, scikit-learn, Matplotlib, pytest

> **Scientific scope:** This is an independent research prototype using selected CMS Open Data Monte Carlo samples. It is not an official CERN or CMS analysis. The benchmark does not establish discovery sensitivity or model-independent performance on collision data.

## 1. Research question

Can incorporating basic physical constraints into a Variational Autoencoder (VAE) improve its ability to identify unusual collision events compared with a conventional VAE?

The project compares:
- A baseline Variational Autoencoder.
- A Physics-Informed Variational Autoencoder (PI-VAE) with physical-domain and kinematic-consistency penalties.

The aim is to measure the effect of the additional physics-informed loss, not to assume that it improves performance.

## 2. Methodology

### Data pipeline

NanoAOD ROOT files are processed using Uproot and Awkward. The pipeline extracts 11 event-level features:

1. Object multiplicity
2. Scalar transverse momentum sum (HT)
3. Missing transverse momentum (MET)
4. Leading and subleading object transverse momentum
5. Leading-pair invariant mass
6. Angular separation (Delta R)
7. Transverse sphericity
8. Mean absolute pseudorapidity
9. Normalized transverse momentum-balance components

The benchmark applies reconstructed-object selection, including jet identification, transverse momentum and pseudorapidity requirements, and a minimum selected-object multiplicity.

### Model architecture

Both models use the same compact architecture:
- Input: 11 features
- Encoder: 11 → 32 → 16
- Latent dimension: 4
- Decoder: 4 → 16 → 32 → 11

The baseline VAE minimizes reconstruction and KL-divergence losses. The PI-VAE adds a physics-informed penalty:

\[
\mathcal{L}_{PI-VAE}
=
\mathcal{L}_{reconstruction}
+\beta\mathcal{L}_{KL}
+\lambda\mathcal{L}_{physics}
\]

The physics-informed component penalizes selected feature-domain violations and inconsistencies in the reconstructed kinematic relationship:

\[
H_T \geq p_{T,1}+p_{T,2}
\]

Constraints are evaluated after inverse standardization with scale normalization.

### Training and evaluation

- Training uses background events only.
- The scaler is fitted on background training data only.
- Signal events are held out from model training.
- Anomaly scores use per-event reconstruction error.
- Evaluation includes ROC-AUC, PR-AUC, and signal efficiency at fixed background false-positive rates.

## 3. CMS datasets and provenance

The benchmark combines two CMS Open Data Monte Carlo samples:

| Sample | Purpose | Events used |
|---|---|---:|
| QCD pT-15-to-20 MuEnriched | Background benchmark | 5,000 |
| SUSY H-to-AA-to-4b | Signal benchmark | 5,000 |
| **Total** | | **10,000** |

Dataset records:
- QCD: [CERN Open Data record 63164](https://doi.org/10.7483/OPENDATA.CMS.9GKI.4OVV)
- SUSY: [CERN Open Data record 64949](https://doi.org/10.7483/OPENDATA.CMS.CXDW.HFE5)

The dataset manifest documents all 28 contributing source files: 19 QCD and 9 SUSY files.

Events were selected using file-balanced sampling, with approximately equal contributions from the source files within each class. This makes the benchmark reproducible but does not represent physical event-rate weighting.

The processed benchmark and metadata are included in `data/processed/`.

### Dataset limitations

These samples have different generation-level filters. They are not representative of an unbiased Standard Model background and arbitrary new-physics signal.

Therefore:
- The benchmark supports a restricted methodological comparison only.
- Results must not be interpreted as general CMS anomaly-detection performance.
- The high signal fraction affects PR-AUC.
- No absolute event yields or discovery significance are reported.
- Cross-section, filter-efficiency, luminosity, and detector-correction information has not been established sufficiently for physics-yield claims.

## 4. Experimental configuration

| Parameter | Configuration |
|---|---|
| Random seed | 7 |
| Maximum training epochs | 30 |
| Batch size | 256 |
| Learning rate | 0.001 |
| KL coefficient (beta) | 1.0 |
| Early-stopping patience | 6 |
| Physics weights (lambda) | 0.1 and 0.5 |
| Evaluation | Held-out background and signal samples |

Background split:

| Subset | Events |
|---|---:|
| Training | 3,500 |
| Validation | 750 |
| Background test | 750 |
| Signal test | 5,000 |

The evaluation set contains 5,750 events, with a signal fraction of approximately 86.96%.

## 5. Corrected experimental results

The baseline VAE and PI-VAE configurations were evaluated on the corrected benchmark using the same data split and training seed.

| Model | Physics weight | ROC-AUC | PR-AUC | Signal efficiency at 1% FPR |
|---|---:|---:|---:|---:|
| Baseline VAE | 0.0 | 0.9991867 | 0.9998860 | 99.72% |
| PI-VAE | 0.1 | 0.9991880 | 0.9998862 | 99.72% |
| PI-VAE | 0.5 | 0.9991888 | 0.9998862 | 99.72% |

Signal efficiency at 5% FPR was 99.8% for all three configurations.

### Interpretation

The physics-informed penalty was active during training, but neither tested physics weight produced a meaningful improvement in anomaly-ranking performance. ROC-AUC and PR-AUC changed only marginally, while signal efficiencies at the evaluated false-positive rates remained unchanged.

This is an important experimental result: adding a physics-informed objective does not automatically improve anomaly detection.

The very high benchmark scores require caution. The selected QCD and SUSY samples have different generation-level filters and potentially strong topology differences. The evaluation set also has a high signal fraction and a relatively small background test sample. These results do not demonstrate generalization to an unbiased collision-event population.

See [the complete experimental report](reports/experimental_results.md) for detailed metrics, methodology, interpretation, and limitations.

## 6. Repository structure

```text
cern-physics-informed-vae/
|-- data/
|   `-- processed/
|       |-- cms_benchmark_corrected.npz
|       |-- cms_benchmark_corrected_metadata.json
|       `-- dataset_manifest.csv
|-- docs/
|   |-- DATASET_PROVENANCE.md
|   `-- EXPERIMENTAL_DESIGN.md
|-- reports/
|   |-- experimental_results.md
|   `-- corrected_experiment_comparison.csv
|-- src/
|   |-- data_loader.py
|   |-- dataset_builder.py
|   |-- preprocessing.py
|   |-- physics_features.py
|   |-- physics_constraints.py
|   |-- vae.py
|   |-- trainer.py
|   |-- experiment.py
|   `-- evaluate.py
|-- tests/
|-- main.py
|-- requirements.txt
`-- README.md
```

## 7. Setup and tests

Create and activate a Python virtual environment (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Run the test suite:

```powershell
python -m pytest -v
```

The test suite covers data processing, feature construction, physics constraints, VAE behavior, training, dataset building, and evaluation.

Flake8 is also used for code-quality checks.

## 8. Reproducibility and artifacts

The repository includes:
- Corrected processed CMS benchmark and metadata.
- Source-file manifest.
- Dataset provenance and experimental design documentation.
- Corrected model comparison metrics.
- Automated tests.

Model checkpoints and temporary intermediate experiment outputs are intentionally excluded from version control.

## 9. Limitations and future work

The current study uses one data split and one training seed. Further work should investigate:

1. Stability across multiple random seeds and data splits.
2. More representative and comparable background and signal samples.
3. Alternative physically motivated constraints.
4. Performance under different event selections and detector conditions.
5. Appropriate event weighting and systematic uncertainties.
6. Independent validation before making broader physics claims.

## 10. Research focus

This project explores the intersection of:
- High-energy particle physics
- Unsupervised machine learning
- Variational autoencoders
- Physics-informed neural networks
- Scientific Python and reproducible data analysis

The central contribution is a reproducible experimental comparison testing the effect of adding physical constraints to a VAE, including the possibility of a null performance improvement.
