# Physics-Informed Variational Autoencoder (PI-VAE)
## Model-independent anomaly detection on CERN Open Data

**Status:** research prototype / reproducible student project  
**Stack:** Python · PyTorch · Uproot 5 · Awkward 2 · scikit-learn · pytest · Docker

### Research objective

Investigate whether a background-trained β-Variational Autoencoder can learn common collider-event structure and rank unusual events without using signal labels during training. The project combines native ROOT ingestion, relativistic kinematics, an event-level transverse-balance regularizer, stochastic inference, and conventional anomaly-detection baselines.

> Scientific scope: this is a research prototype, not an endorsed CERN/CMS analysis or a validated discovery tool. The built-in simulator is for software testing only. Results on real data require dataset-specific object definitions, trigger/selection requirements, certified luminosity masks where applicable, detector corrections, and physics review.

## Architecture

```mermaid
flowchart TD
  A[CERN Open Data ROOT] --> B[Uproot 5 + Awkward 2]
  B --> C[Jagged object collections]
  C --> D[Relativistic event features]
  D --> E[Quality checks + scaling]
  E --> F[Background-only beta-VAE]
  F --> G[Reconstruction + KL + physics penalty]
  G --> H[MC Dropout inference]
  H --> I[Anomaly score + epistemic spread]
  I --> J[Metrics + PCA latent plots]
  E --> K[Isolation Forest baseline]
  K --> J
```

## Physics representation

For a particle with transverse momentum \(p_T\), pseudorapidity \(\eta\), azimuth \(\phi\), and mass \(m\):

\[
p_x=p_T\cos\phi,\quad p_y=p_T\sin\phi,\quad
p_z=p_T\sinh\eta
\]
\[
E=\sqrt{p_x^2+p_y^2+p_z^2+m^2}
\]

For a pair of objects, the invariant mass is:

\[
m_{12}^2=(E_1+E_2)^2-
|\vec p_1+\vec p_2|^2
\]

The transverse angular distance is:

\[
\Delta R=\sqrt{(\Delta\eta)^2+(\Delta\phi)^2}
\]

The event feature vector includes object multiplicity, scalar \(H_T\), missing transverse momentum, leading-object transverse momenta, leading-pair invariant-mass proxy, \(\Delta R\), transverse sphericity, mean absolute pseudorapidity, and normalized transverse-balance residuals.

### Physics-informed objective

\[
\mathcal{L} =
\underbrace{\|x-\hat{x}\|_2^2}_{\mathcal{L}_{reco}}
+\beta\underbrace{D_{KL}(q_\phi(z|x)\|p(z))}_{\mathcal{L}_{KL}}
+\lambda_p\underbrace{\left(\hat b_x^2+\hat b_y^2\right)}_{\mathcal{L}_{balance}}
\]

Here \(b_x,b_y\) are normalized event-level transverse momentum balance residual features. This is a soft regularizer, not an assertion that all detector-level events have exact measured momentum closure. The proton-proton initial state has unknown partonic longitudinal momentum fractions; detector acceptance and resolution also matter. The penalty is only meaningful when the chosen object collection and MET definition are consistent.

### Anomaly score and uncertainty

For \(T\) stochastic dropout passes, let \(s_t(x)\) be the per-event reconstruction error:

\[
\bar{s}(x)=\frac{1}{T}\sum_{t=1}^{T}s_t(x),\qquad
u_{\mathrm{epi}}(x)=
\sqrt{\frac{1}{T-1}\sum_t(s_t(x)-\bar{s}(x))^2}
\]

The standard deviation is an approximate epistemic uncertainty indicator under the dropout approximation. It is not a calibrated confidence interval or a complete uncertainty budget. The default ranking score is mean reconstruction error; uncertainty is reported separately.

## Data and provenance

Use CMS NanoAOD-like ROOT files, not CMS AOD EDM files. Start with the schema notes in [`data/README.md`](data/README.md). Public documentation:
- [CMS NanoAOD Open Data guide](https://opendata.cern.ch/docs/cms-getting-started-nanoaod)
- [CMS NanoAODRun1 analysis examples](https://opendata.cern.ch/record/cms-12506)
- [CMS DoubleMuParked NanoAOD-derived data record](https://opendata.cern.ch/record/12341)

The loader accepts an `Events` tree with `Jet_*` branches or a `Muon_*` fallback and optional `MET_pt/MET_phi`. Branch names and object semantics must be checked against the exact file record. Do not assume a generic loader can read every ROOT file.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest -q
python main.py --mode full --epochs 30 --max-events 12000
```

The default run uses the clearly labelled synthetic development sample so the entire software path can be exercised without network access. To read a public ROOT file:

```bash
python main.py --mode full \
  --input-root "root://eospublic.cern.ch//eos/opendata/cms/..." \
  --tree Events --max-events 50000 --epochs 30
```

For XRootD, install `fsspec-xrootd` in the environment and configure the client/network. Do not use the AOD example URL as if it were NanoAOD.

## Outputs

`results/` is created at runtime and contains:
- `beta_vae.pt` — model weights, feature names, and scaler parameters
- `metrics.json` — metrics only when truth labels exist; real unlabelled data never receives invented ROC-AUC
- `anomaly_score.png`, `roc_curve.png`, `uncertainty.png`, `latent_embedding.png` — UMAP embedding when available, otherwise PCA
- `latent_means.npy` — real-data latent means
- `training_history.json` — training diagnostics for labelled demo runs

## Evaluation protocol

The model is trained only on background-labelled events in the synthetic development mode. Evaluation includes ROC-AUC, average precision (PR-AUC), signal efficiency at 1% and 5% false-positive rate, and an Isolation Forest reference. These metrics are not meaningful for unlabelled real collision data unless a defensible truth/control sample is supplied.

The `signal` class in the simulator is a simple resonance-like toy distribution, not a Z/Higgs/J/ψ detector simulation. A real resonance search needs carefully defined object selection, invariant-mass reconstruction, background modelling, sidebands/control regions, and systematic uncertainties. Do not call a peak “Higgs” based on a latent-space plot.

UMAP is listed as an optional analysis dependency, while the baseline publication plot uses deterministic PCA. UMAP can be added as an exploratory nonlinear embedding after checking stability across seeds and hyperparameters; visual separation is not a discovery metric.

## Tests and continuous integration

The pytest suite covers four-vector construction and invariant mass, Lorentz-boost invariance, angular wrapping, \(\Delta R\), transverse sphericity bounds, kinematic cuts, VAE loss/shape validity, and NaN/Inf sanitization. GitHub Actions runs pytest and flake8 on pushes and pull requests.

## Docker

```bash
docker build -t pi-vae .
docker run --rm -v "${PWD}/results:/app/results" pi-vae
```

## Research limitations and next steps

1. Replace the generic branch mapping with a dataset-specific, documented object definition and selection.
2. Add generator-level truth and a separate simulated signal sample for controlled closure tests; keep it out of training.
3. Validate the balance term against an ablation study (\(\lambda_p=0\) versus nonzero).
4. Compare reconstruction-only, β-VAE, physics-informed β-VAE, and Isolation Forest under identical splits.
5. Scan hyperparameters without using the held-out signal labels to select the anomaly model.
6. Quantify stability across random seeds, event weights, pileup conditions, and detector-era splits.
7. Use calibrated control regions and systematic variations before making physics claims.

## Suggested CV description

**Physics-Informed β-VAE for Collider Anomaly Detection** — Built a modular unsupervised-learning pipeline for jagged collider-event data using Uproot/Awkward, PyTorch, relativistic kinematics, event-level transverse-balance regularization, MC-dropout uncertainty diagnostics, and Isolation Forest benchmarking; added reproducible training, ROOT-schema validation, Docker, and CI tests.

Only claim real-data analysis, measured performance, or physics conclusions after running and validating the workflow on the cited dataset.

## Citation

Cite the exact CERN Open Data record and CMS collaboration documentation corresponding to the data actually analysed. Record dataset DOI, file identifiers, selection configuration, and software versions in your final report.
