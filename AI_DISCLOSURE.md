# AI Assistance Disclosure & Audit Log

This project was developed for the **Perihelion Winter Projects Initiative** — *Higgs Boson Reconstruction in the Diphoton Channel ($H \to \gamma\gamma$)* using ATLAS 13 TeV Gamma-Gamma educational open data (2020 release).

In accordance with the project's scientific integrity guidelines, all AI-assisted steps, automated code generation, design decisions, and human verification checks are logged below.

## Summary of AI-Assisted Steps

| Component | AI Contribution | Scientific Guardrail Enforced |
|---|---|---|
| Environment & data ingestion (`src/io_loader.py`) | Scaffolded Parquet/ROOT loader, schema validation, unit check (`MeV -> GeV`), MC weight formula | Preserved negative NLO MC weights; never assigned truth labels to real data; flagged 4/4/3 corrupted `|phi| > pi` rows |
| Kinematics (`src/kinematics.py`) | Implemented `m(gg)` in `float64` with explicit `delta_phi` wrapping into `[-pi, pi]` and 4-vector cross-check | Checked non-negativity, finiteness, and median/max difference vs full `(E, px, py, pz)` formula |
| Selection & cut-flow (`src/selection.py`) | Implemented sequential photon selection cuts (`trigP`, valid 4-momenta, `|eta| < 2.37`, crack veto, `pT > 40/30 GeV`, `isTightID`, `ptcone30/pT < 0.065`, `etcone20/pT < 0.065`) | Identical cuts applied to data and MC; monotonic cut-flow assertion; cuts motivated by detector/trigger physics rather than tuning on 125 GeV |
| Statistical fitting (`src/fitting.py`) | Implemented MC Gaussian core resolution fit and 4-model binned Poisson ML (`exp_poly1`, `exp_poly2`, `power_law`, `bernstein3`) with Hessian uncertainties | Floated `mu` freely in `[115, 135]` GeV via multi-start scan (no hard-coded 125 GeV); labelled significance strictly as **local, statistics-only** |
| Robustness sweeps (`src/systematics.py`) | Automated sweeps over background models, fit windows, bin widths, and selection cut variations | Checked whether peak persists, shifts, or shrinks under reasonable changes |
| Optional Level 3 ML (`src/ml_extension.py`) | Implemented mass-agnostic `HistGradientBoostingClassifier` prototype comparing MC signal vs real-data sidebands (`[105, 118] U [132, 160]` GeV) | Excluded `m(gg)` and raw `E1/E2` from features; explicitly documented missing continuum background MC and MC-vs-data domain-shift caveat |
| Notebooks & driver (`run_pipeline.py`, `notebooks/`) | Built deterministic end-to-end driver generating all plots and machine-readable CSV/JSON tables | Zero manual plot edits; every figure regenerates cleanly from `python run_pipeline.py` |

## Data Quirks & Open Uncertainties Discovered

1. **Corrupted azimuthal angles (`|phi| > pi`)**: Found 4 events in `data.parquet`, 4 in `ggH125_MC.parquet`, and 3 in `VBFH125_MC.parquet` with unphysical `phi` (e.g. `-63.66`, `-569.03`). Explicitly removed in the `Valid 4-momenta & |phi| <= pi` step AND wrapped `delta_phi` in `src/kinematics.py`.
2. **All-false `photon_truthMatched` branch**: Both `ggH125_MC` and `VBFH125_MC` contain `0` events with `photon_truthMatched_1 & photon_truthMatched_2 == True` in this Open Data extract. Reported transparently rather than assumed.
3. **No continuum background MC in starter pack**: `HG Starter` contains `data.parquet` plus signal MC (`ggH125_MC`, `VBFH125_MC`) only. Therefore, continuum background is modeled smoothly directly from data (`exp_poly1`, `exp_poly2`, `power_law`, `bernstein3`), and the optional Level 3 ML prototype uses real-data mass sidebands as a background proxy (not truth-labelled background MC).
4. **Statistical-only significance**: Reported local `Z` values come from Wilks' theorem (`sqrt(2 * delta_NLL)`) and do **not** include background-function spurious-signal systematics, photon energy scale/resolution uncertainties, trigger/ID scale-factor uncertainties, or the look-elsewhere effect.
5. **Leading two photons only**: The starter Parquet tables store only the two leading photons per event (`photon_n >= 2`). Events with 3–4 photons (~0.3% of data) are not re-paired using the sub-subleading photons; the advanced `load_root_diphoton` helper supports reading the original ROOT files directly if needed.

## Human Verification Checklist (For Defense Q&A)

Before final submission, the student should independently verify and be prepared to explain:
- [ ] Re-run `python run_pipeline.py` from a fresh shell and confirm all CSV/JSON/PNG outputs regenerate cleanly.
- [ ] Derive `m^2(gg) = 2 pT1 pT2 [cosh(eta1 - eta2) - cos(dphi)]` from massless photon 4-vectors `(pT cos phi, pT sin phi, pT sinh eta, pT cosh eta)`.
- [ ] Explain why the observed Higgs width (`sigma_MC ~ 1.6-1.8 GeV`) is ~400x wider than the natural Standard Model width (`Gamma_H ~ 4.1 MeV`).
- [ ] Explain why the diphoton continuum background falls smoothly and steeply with mass (falling parton luminosity PDFs + QCD `t`-channel exchange + trigger turn-on above ~80 GeV).
- [ ] Explain each cut in `results/cutflow_table.csv` and justify why `pT > 40/30 GeV` and isolation `< 0.065` were chosen independently of the 125 GeV region.
- [ ] Interpret the difference between `N_S` fitted from data vs the SM expected yield from `ggH125 + VBFH125` MC (e.g. missing `VH` and `ttH` production modes, statistical fluctuation, background-model sensitivity).
- [ ] Discuss honestly what could fail in this analysis (spurious signal from mis-modeled background, lack of diphoton categorization by barrel/endcap/convertedness, no systematic covariance propagation).
