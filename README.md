\# Physics-Informed Variational Autoencoder for CMS Collision-Event Anomaly Detection



A reproducible research prototype investigating whether physics-informed constraints improve unsupervised anomaly detection in simulated CMS collision events.



**Status:** Experimental benchmark completed

**Language:** Python 3.10

**Frameworks:** PyTorch, Uproot, Awkward, NumPy, scikit-learn, Matplotlib, pytest



\## 1. Research question



Can incorporating basic physical constraints into a Variational Autoencoder (VAE) improve its ability to identify unusual collision events compared with a conventional VAE?



The project implements and evaluates:



\- A baseline Variational Autoencoder.

\- A Physics-Informed Variational Autoencoder (PI-VAE) with additional physical-domain and kinematic-consistency penalties.

\- A controlled comparison using a restricted CMS Monte Carlo benchmark.



The objective is to test whether the additional physics-informed loss improves anomaly-ranking performanceâ€”not to assume that it does.



> **Scientific scope:** This is an independent research prototype using selected CMS Open Data Monte Carlo samples. It is not an official CERN or CMS analysis, and its results do not establish discovery sensitivity or model-independent performance on collision data.



\## 2. Methodology



\### Data pipeline



The pipeline processes NanoAOD ROOT files using Uproot and Awkward.



It extracts 11 event-level features:



\- Object multiplicity

\- Scalar transverse momentum sum (\\(H\_T\\))

\- Missing transverse momentum (\\(p\_T^{miss}\\))

\- Leading and subleading object transverse momentum

\- Leading-pair invariant mass

\- Angular separation (\\(\\Delta R\\))

\- Transverse sphericity

\- Mean absolute pseudorapidity

\- Normalized transverse momentum-balance components



The benchmark applies a consistent reconstructed-object selection, including jet identification, transverse momentum and pseudorapidity requirements, and a minimum selected-object multiplicity.



\### Model architecture



Both models use the same compact neural architecture:



\- 11 input features

\- Encoder: 11 â†’ 32 â†’ 16

\- Latent dimension: 4

\- Decoder: 4 â†’ 16 â†’ 32 â†’ 11



The baseline VAE minimizes reconstruction and KL-divergence losses.



The PI-VAE adds a physics-informed penalty to the conventional VAE objective:



\\\[

\\mathcal{L}\_{PI-VAE}

=

\\mathcal{L}\_{reconstruction}

\+

\\beta\\mathcal{L}\_{KL}

\+

\\lambda\\mathcal{L}\_{physics}

\\]



The physics-informed component penalizes violations of selected feature-domain constraints and inconsistencies in the reconstructed kinematic relationship:



\\\[

H\_T \\geq p\_{T,1}+p\_{T,2}

\\]



The constraints are evaluated after inverse standardization, with scale normalization.



\### Training and evaluation



\- Training uses background events only.

\- The scaler is fitted on background training data only.

\- Signal events are held out from model training.

\- Anomaly scores are calculated using per-event reconstruction error.

\- Evaluation includes ROC-AUC, PR-AUC, and signal efficiency at fixed background false-positive rates.



\## 3. CMS datasets and provenance



The benchmark combines two CMS Open Data Monte Carlo samples:



| Sample | Purpose | Events used |

|---|---|---:|

| QCD \\(p\_T\\)-15â€“20 MuEnriched | Background benchmark | 5,000 |

| SUSY \\(H\\rightarrow AA\\rightarrow 4b\\) | Signal benchmark | 5,000 |

| **Total** | | **10,000** |



Dataset records:



\- QCD: \[CERN Open Data record 63164](https://doi.org/10.7483/OPENDATA.CMS.9GKI.4OVV)

\- SUSY: \[CERN Open Data record 64949](https://doi.org/10.7483/OPENDATA.CMS.CXDW.HFE5)



The dataset manifest documents 28 source files: 19 QCD and 9 SUSY files.



The processed benchmark and metadata are included in `data/processed/`.



\### Important dataset limitations



These samples have different generation-level filters and are not representative of an unbiased Standard Model background and arbitrary new-physics signal.



Consequently:



\- The benchmark is suitable for a restricted methodological comparison.

\- Its results must not be interpreted as general CMS anomaly-detection performance.

\- The high signal fraction affects PR-AUC.

\- No absolute event yields or discovery significance are reported.

\- Cross-section, filter-efficiency, luminosity and detector-correction information has not been established sufficiently for physics-yield claims.



\## 4. Experimental configuration



| Parameter | Configuration |

|---|---|

| Random seed | 7 |

| Training epochs | Maximum 30 |

| Batch size | 256 |

| Learning rate | 0.001 |

| KL coefficient (\\(\\beta\\)) | 1.0 |

| Early-stopping patience | 6 |

| Physics weights (\\(\\lambda\\)) | 0.1 and 0.5 |

| Evaluation | Held-out background and signal samples |



Background split:



| Subset | Events |

|---|---:|

| Training | 3,500 |

| Validation | 750 |

| Background test | 750 |

| Signal test | 5,000 |



The evaluation set therefore contains 5,750 events.



\## 5. Experimental results



The baseline VAE and PI-VAE models were evaluated using the same data split and training seed.



| Model | Physics weight | ROC-AUC | PR-AUC | Signal efficiency at 1% FPR |

|---|---:|---:|---:|---:|

| Baseline VAE | 0.0 | 0.9995381 | 0.9999309 | 99.42% |

| PI-VAE | 0.1 | 0.9995381 | 0.9999309 | 99.42% |

| PI-VAE | 0.5 | 0.9995376 | 0.9999308 | 99.42% |



Signal efficiency at 5% FPR was 99.9% for all three configurations.



\### Interpretation



The physics-informed penalty was active during training, but neither tested physics weight produced a measurable improvement in anomaly-ranking performance.



The ROC-AUC and PR-AUC remained almost unchanged across the configurations.



This is an important experimental finding: adding a physics-informed objective does not automatically improve anomaly detection.



The very high benchmark scores must also be interpreted cautiously because the selected QCD and SUSY samples have different generation-level filters and potentially strong topology differences. These results do not demonstrate generalization to an unbiased collision-event population.



\## 6. Visual results



\### ROC comparison



!\[ROC comparison](reports/figures/roc\_comparison.png)



\### Precision-recall comparison



!\[Precision-recall comparison](reports/figures/pr\_comparison.png)



\### Anomaly-score distributions



!\[Anomaly score distributions](reports/figures/score\_distributions.png)



\### Validation-loss comparison



!\[Validation loss comparison](reports/figures/validation\_loss\_comparison.png)



The complete experimental discussion is available in \[`reports/experimental\_results.md`](reports/experimental\_results.md).



\## 7. Repository structure



```text

cern-physics-informed-vae/

â”œâ”€â”€ data/

â”‚   â””â”€â”€ processed/

â”‚       â”œâ”€â”€ cms\_benchmark.npz

â”‚       â”œâ”€â”€ cms\_benchmark\_metadata.json

â”‚       â””â”€â”€ dataset\_manifest.csv

â”œâ”€â”€ docs/

â”‚   â”œâ”€â”€ DATASET\_PROVENANCE.md

â”‚   â””â”€â”€ EXPERIMENTAL\_DESIGN.md

â”œâ”€â”€ reports/

â”‚   â”œâ”€â”€ experimental\_results.md

â”‚   â”œâ”€â”€ experiment\_comparison.csv

â”‚   â””â”€â”€ figures/

â”œâ”€â”€ src/

â”‚   â”œâ”€â”€ data\_loader.py

â”‚   â”œâ”€â”€ dataset\_builder.py

â”‚   â”œâ”€â”€ preprocessing.py

â”‚   â”œâ”€â”€ physics\_features.py

â”‚   â”œâ”€â”€ physics\_constraints.py

â”‚   â”œâ”€â”€ vae.py

â”‚   â”œâ”€â”€ trainer.py

â”‚   â”œâ”€â”€ experiment.py

â”‚   â””â”€â”€ evaluate.py

â”œâ”€â”€ tests/

â”œâ”€â”€ main.py

â”œâ”€â”€ requirements.txt

â””â”€â”€ README.md

```



\## 8. Setup and tests



Create and activate a Python virtual environment:



```powershell

python -m venv .venv

.venv\\Scripts\\activate

```



Install dependencies:



```powershell

python -m pip install -r requirements.txt

```



Run the test suite:



```powershell

python -m pytest -v

```



The completed test suite contains 56 passing tests covering data processing, feature construction, physics constraints, VAE behavior, training and evaluation.



The project also uses Flake8 for code-quality checks.



\## 9. Reproducibility and artifacts



The repository includes:



\- Processed CMS benchmark and metadata.

\- Source-file manifest.

\- Dataset provenance documentation.

\- Experimental design documentation.

\- Model comparison metrics.

\- Research figures.

\- Automated tests.



Model checkpoints and temporary intermediate experiment outputs are intentionally excluded from version control.



\## 10. Limitations and future work



The current study uses one data split and one training seed. Further work should investigate:



1\. Stability across multiple random seeds and data splits.

2\. More representative and comparable background and signal samples.

3\. Alternative physically motivated constraints.

4\. Performance under different event selections and detector conditions.

5\. Appropriate event weighting and systematic uncertainties.

6\. Independent validation before making broader physics claims.



\## 11. Author's research focus



This project explores the intersection of:



\- High-energy particle physics

\- Unsupervised machine learning

\- Variational autoencoders

\- Physics-informed neural networks

\- Scientific Python and reproducible data analysis



The central contribution is a reproducible experimental comparison that tests the effect of adding physical constraints to a VAE, including the possibility of a null performance improvement.
