# Technical Report Outline, Slide Plan & Q&A Defense Notes

## 1. Suggested 4–6 Page Technical Report Structure

1. **Title, Abstract & Educational Disclaimer (0.4 page)**
   - Goal: Reconstruct $H \to \gamma\gamma$ invariant-mass spectrum in ATLAS 13 TeV Open Data (10 fb⁻¹) with an auditable, reproducible Python pipeline.
   - Core result: Excess observed near $\hat{\mu} = 124.45 \pm 1.08$ GeV with $\hat{N}_S = 321 \pm 136$ events (local $Z = 2.37\sigma$, stat. only) on `exp_poly2`, consistent in position and yield with SM `ggH+VBF` expectation (394.9 events), while demonstrating how a poor background model (`power_law`, $p = 1.5\times10^{-4}$) inflates significance to $4.43\sigma$.
   - Explicit disclaimer: Educational exercise; no discovery claim or ATLAS/CERN endorsement.

2. **Physics Motivation & Channel Overview (0.6 page)**
   - Higgs mechanism (brief), primary LHC production modes (`ggH`, `VBF`, `VH`, `ttH`).
   - Why $H \to \gamma\gamma$: rare branching fraction ($\approx 0.227\%$, ~1 in 400 Higgs decays) traded for clean two-photon EM calorimeter signature and sharp mass resolution.
   - Invariant mass derivation for massless photons:
     $$m^2(\gamma\gamma) = (p_1 + p_2)^2 = 2 p_{T,1} p_{T,2}[\cosh(\eta_1 - \eta_2) - \cos(\Delta\varphi)]$$

3. **Dataset Provenance, Units & Data Quality Audit (0.7 page)**
   - ATLAS 2020 Open Data (`10.7483/OPENDATA.ATLAS.B5BJ.3SGS`), starter tier `higgs_starter_full`.
   - Table of event counts (`data`: 7.80M, `ggH125_MC`: 1.05M, `VBFH125_MC`: 0.50M) and MC normalization recipe:
     $$w_{\text{lumi}} = \text{mcWeight} \cdot \text{SF}_{\gamma} \cdot \text{SF}_{\text{trig}} \cdot \text{SF}_{\text{PU}} \cdot \frac{\sigma[\text{pb}] \cdot 1000 \cdot L[\text{fb}^{-1}]}{\sum w}$$
   - Real anomalies discovered: MeV units, 4/4/3 corrupted `|phi| > pi` rows, `photon_truthMatched` all `False`, negative NLO MC weights preserved (2,247 in `ggH`, 845 in `VBF`), `trigP` already 100% `True`, no continuum background MC in starter pack.

4. **Level 1: Photon Selection & Cut-Flow (1.0 page)**
   - Justification of each cut (no tuning on 125 GeV): trigger match, valid 4-momenta, `|eta| < 2.37`, crack veto `1.37 < |eta| < 1.52`, `pT > 40/30 GeV`, `isTightID`, `ptcone30/pT < 0.065`, `etcone20/pT < 0.065`.
   - Insert `results/cutflow_table.csv` + Figures `01_eda_pt_eta_distributions.png`, `02_eda_isolation_distributions.png`, `03_cutflow_efficiency.png`, `04_mass_before_after_selection.png`.
   - Discuss why data efficiency (3.09%) differs dramatically from signal MC efficiency (~67%): real data is dominated by non-prompt jets/$\pi^0$ fakes rejected by `isTightID` and isolation.

5. **Level 2: Mass Reconstruction, Statistical Fitting & Systematics (1.6 pages)**
   - Validation of `m(gg)` calculation: `n_nonfinite = 0`, `n_negative = 0`, median diff vs `(E, px, py, pz)` $< 6\times10^{-6}$ GeV.
   - MC detector resolution (`05_mc_signal_resolution.png`): $\sigma_{\text{MC}} = 2.14$ GeV (FWHM = 5.04 GeV).
   - Binned Poisson ML (Baker-Cousins deviance) comparing B-only vs S+B (`06_mass_spectrum_sb_fit.png`, `07_background_model_comparison.png`).
   - Robustness sweeps (`08_systematics_summary.png`):
     - **Background models**: `exp_poly1` ($2.16\sigma$), `exp_poly2` ($2.37\sigma$), `bernstein3` ($2.68\sigma$) agree closely; `power_law` fails goodness-of-fit ($\chi^2/\text{ndof}=1.86$, $p=0.00015$) and inflates $Z$ to $4.43\sigma$!
     - **Fit windows** (`[100,160]` to `[105,170]` GeV): $\hat{\mu}$ stays tightly between $124.37$ and $124.47$ GeV; $\hat{N}_S$ ranges $297$–$393$ events ($Z = 2.21$–$2.75\sigma$).
     - **Binning** ($0.5$–$2.0$ GeV): $\hat{N}_S$ ranges $289$–$357$ events ($Z = 2.12$–$2.57\sigma$).
     - **Cut variations**: tightening isolation (`<0.040`) lowers yield and data background together ($\hat{N}_S = 226 \pm 118$, $\hat{\mu} = 125.37$ GeV, $Z = 1.92\sigma$); adding `pT/m > 0.35/0.25` shifts $\hat{\mu}$ slightly lower to $123.38$ GeV ($Z = 2.75\sigma$); removing `isTightID` inflates background 2x and drops $Z$ to $1.71\sigma$ (`N_S = 327 ± 193`).

6. **Optional Level 3 Prototype & "Where This Analysis Is Weak" (0.7 page)**
   - Mass-agnostic sideband-proxy BDT (`09_level3_ml_roc.png`): `ROC-AUC = 0.972`, `1.51×` lower sideband acceptance at matched classical signal efficiency (`0.700`). Clearly state domain-shift caveat.
   - Plain, honest list of weaknesses: no background MC, spurious signal risk, stat-only local $Z$, no event categorization, missing `VH`/`ttH` MC, leading two photons only.

7. **Conclusion & References (0.2 page)**
   - Cite ATLAS Open Data (2020), ATLAS 2012 Higgs discovery paper (*Phys. Lett. B* 716, 1–29), ATLAS Run 2 $H \to \gamma\gamma$ properties paper (*Phys. Rev. D* 98, 052005), ROOT `df104` tutorial, NumPy/SciPy/Matplotlib/Pandas/Uproot/scikit-learn.

---

## 2. Slide Deck Outline (8–10 Slides)

1. Title & Educational Scope (disclaimer)
2. Why $H \to \gamma\gamma$? (decay signature + invariant mass equation)
3. Dataset Audit & Quirks Caught (MeV units, 4/4/3 bad `phi`, all-false `truthMatched`, negative MC weights)
4. Level 1 Selection Cuts & Why (EDA plots `01` & `02`)
5. Cut-Flow Story: 7.80M → 241k Data vs ~67% Signal MC (`03` & `04`)
6. Detector Resolution: Why a 4 MeV Particle Looks ~5 GeV Wide (`05`)
7. Baseline Mass Fit & Residual Bump (`06`)
8. The Crucial Trap: Background Model Choice (`07` — `power_law` $4.43\sigma$ vs `exp_poly2` $2.37\sigma$)
9. Robustness Sweeps & Honest Weaknesses (`08`)
10. Optional Level 3 ML Prototype & Defense Summary (`09`)

---

## 3. Q&A Defense Talking Points (Problem Statement Core Questions)

1. **The Higgs natural width is ~4.1 MeV — why is the observed peak several GeV wide?**
   - Our detector does not measure photon energies and angles infinitely precisely. Electromagnetic calorimeter energy resolution (stochastic term $\sim a/\sqrt{E}$, noise term, and constant term $\sim c$), shower leakage/material in front of the calorimeter, and primary-vertex position uncertainty smear the reconstructed invariant mass. Convolving a 4 MeV Breit-Wigner with a ~2 GeV detector resolution yields a ~2.14 GeV Gaussian core (FWHM $\approx 5.04$ GeV) in this uncategorized educational sample — roughly **500× wider** than the natural width. (Full ATLAS analyses achieve ~1.1–1.7 GeV by using photon categorization, MVA energy calibration, and vertex reconstruction.)

2. **Why does the background fall steeply with mass, and why can a smooth function describe it?**
   - Most diphoton pairs come from non-resonant Standard Model processes ($\gamma\gamma$ continuum from $q\bar{q}/gg$, plus $\gamma$+jet and dijet events where jets fake photons). Because parton distribution functions (PDFs) fall steeply with increasing momentum fraction $x \sim m/\sqrt{s}$ and the differential cross section drops with $m$, the continuum falls smoothly and monotonically above the trigger threshold (~80 GeV). Because there are no other narrow resonances near 125 GeV, a smooth empirical function (`exp_poly1`, `exp_poly2`, `bernstein3`) describes it well over `[105, 160]` GeV.

3. **If you slide your fit window by a few GeV, does the peak move, shrink, or vanish?**
   - Across `[100,160]`, `[105,160]`, `[108,160]`, `[110,160]`, `[105,150]`, and `[105,170]` GeV with `exp_poly2`, the peak position $\hat{\mu}$ is remarkably stable (`124.37`–`124.47` GeV), and $\hat{N}_S$ remains positive (`297`–`393` events, $Z = 2.21$–$2.75\sigma$). However, shrinking the upper edge to `150 GeV` increases the fitted yield from `321` to `393` events because the high-mass tail constrains the background curvature less tightly.

4. **What happens if you tighten photon isolation?**
   - Tightening `ptcone30/pT` and `etcone20/pT` from `<0.065` to `<0.040` cuts the selected data in `[105, 160]` GeV from `81,376` to `62,471` events (~23% reduction) while reducing expected SM signal from `394.9` to `339.8` events (~14% reduction). The fitted yield moves from `321 ± 136` ($\hat{\mu}=124.45$, $Z=2.37\sigma$) to `226 ± 118` ($\hat{\mu}=125.37$, $Z=1.92\sigma$) — consistent within 1$\sigma$ statistical errors, illustrating finite-sample fluctuation at 10 fb⁻¹.

5. **Why shouldn't we trust the `power_law` fit giving $4.43\sigma$?**
   - Its background-only $\chi^2/\text{ndof}$ is `1.86` ($p = 0.00015$), and its AIC is ~27 points worse than `exp_poly1`/`exp_poly2`. A rigid 2-parameter power law systematically undershoots the data near 120–130 GeV and overshoots at the edges, forcing the Gaussian signal component to absorb ~220 events of mis-modeled background (spurious signal). Always check goodness-of-fit and pulls before interpreting $Z$!
