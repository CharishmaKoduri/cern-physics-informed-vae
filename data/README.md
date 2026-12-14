# CERN Open Data input

This repository reads ROOT files directly; it does not convert event collections to CSV.

## Supported input contract

`src.data_loader.load_root_events` currently targets a NanoAOD-like `Events` TTree:
- Preferential object collection: `Jet_pt`, `Jet_eta`, `Jet_phi`, optional `Jet_mass`.
- Fallback object collection: `Muon_pt`, `Muon_eta`, `Muon_phi`, optional `Muon_mass`.
- Optional missing transverse momentum: `MET_pt` + `MET_phi` (or `PuppiMET_pt` + `PuppiMET_phi`).

The loader is deliberately explicit about this branch contract. CMS AOD is a different EDM format and is not directly equivalent to NanoAOD. Use CMS NanoAOD or derived NanoAOD-format open data for this reader. Check the record's branch schema before running.

## Suggested public starting points

- CMS NanoAOD documentation: https://opendata.cern.ch/docs/cms-getting-started-nanoaod
- CMS NanoAODRun1 examples: https://opendata.cern.ch/record/cms-12506
- A public dimuon NanoAOD-derived dataset: https://opendata.cern.ch/record/12341

Example:
```bash
python main.py --mode full --input-root "root://eospublic.cern.ch//path/to/file.root" --tree Events --max-events 50000
```

For `root://` access, install the optional XRootD client plugin supported by Uproot (`fsspec-xrootd`) and ensure network access to CERN EOS. HTTP(S) files can be passed directly when the server supports range requests.

## Physics and provenance

Real collision data are not automatically labelled as background or signal. The real-ROOT workflow therefore performs score-distribution and latent diagnostics but does not calculate ROC-AUC or claim signal efficiency. The bundled simulator is a controlled software-validation fixture, not a detector simulation, not Geant4, and not CERN data. Its labels exist only to test evaluation code.
