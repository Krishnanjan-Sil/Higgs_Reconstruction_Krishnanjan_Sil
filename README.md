# Higgs Boson Reconstruction in the Diphoton Channel ($H \to \gamma\gamma$)

**Author:** Krishnanjan Sil ([github.com/Krishnanjan-Sil](https://github.com/Krishnanjan-Sil))  
**Program:** Perihelion Winter Projects Initiative (Equinox IITG × APC IITP)

Educational, reproducible, end-to-end reconstruction pipeline using the **ATLAS 13 TeV Gamma-Gamma Open Data (2020 release)** starter pack (`higgs_starter_full`).

**Key deliverables:** [report.pdf](report.pdf) (6-page technical report) · [presentation.pdf](presentation.pdf) (12-slide defense deck) · [AI_DISCLOSURE.md](AI_DISCLOSURE.md) · [run_pipeline.py](run_pipeline.py)

> **Educational disclaimer:** This repository is strictly an educational reconstruction exercise. It does **not** claim a new Higgs boson discovery or measurement, and implies **no** endorsement by ATLAS or CERN.

## Dataset Provenance & Citation

- **Primary source:** ATLAS Collaboration (2020), *ATLAS 13 TeV samples collection Gamma-Gamma, for 2020 Open Data release*, CERN Open Data Portal, DOI: `10.7483/OPENDATA.ATLAS.B5BJ.3SGS` (CC0 1.0).
- **Starter pack used:** `higgs_starter_full` (10 fb⁻¹ across periods A–D), containing processed flat Parquet tables derived from the original `mini` ROOT trees (`photon_n >= 2`, two leading photons stored):
  - `data.parquet`: **7,798,424** real collision events (no truth labels)
  - `ggH125_MC.parquet`: **1,054,711** simulated gluon-fusion Higgs events (`channelNumber = 343981`, `XSection = 0.102 pb`, `SumWeights = 55,922,616`)
  - `VBFH125_MC.parquet`: **497,468** simulated vector-boson-fusion Higgs events (`channelNumber = 345041`, `XSection = 0.008519 pb`, `SumWeights = 3,441,426.25`)
- **Units:** Raw momenta, energies, and isolation cones are in **MeV**; converted explicitly to **GeV** inside `src/io_loader.py`.

## Repository Structure

```text
Higgs_Reconstruction/
├── README.md
├── AI_DISCLOSURE.md          # Complete log of AI-assisted steps, quirks & defense checklist
├── requirements.txt
├── run_pipeline.py           # Deterministic end-to-end runner (regenerates all tables & plots)
├── report_outline.md         # 4–6 page report outline, slides plan & Q&A defense notes
├── notebooks/
│   ├── 01_eda_and_selection.ipynb
│   └── 02_mass_fit_and_systematics.ipynb
├── src/
│   ├── io_loader.py          # Parquet/ROOT ingestion, schema/unit checks, MC weights
│   ├── kinematics.py         # Wrapped delta_phi, m(gg) in float64, 4-vec cross-check
│   ├── selection.py          # Physics-justified photon cuts & monotonic cut-flow logger
│   ├── fitting.py            # MC Gaussian resolution + 4-model Poisson ML fits
│   ├── systematics.py        # Model, fit-window, binning, and selection-cut sweeps
│   └── ml_extension.py       # Optional Level 3 mass-agnostic sideband-proxy prototype
└── results/
    ├── audit_summary.json
    ├── cutflow_table.csv
    ├── fit_models_comparison.csv
    ├── fit_window_sweep.csv
    ├── fit_binning_sweep.csv
    ├── fit_cut_variations.csv
    ├── level3_ml_summary.json
    ├── pipeline_summary.json
    └── plots/                # 01_..09_ reproducible PNG figures
```

## Setup & Exact Run Commands

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Reproduce every table, JSON summary, and figure from scratch (~78 s on full 7.8M data)
python run_pipeline.py

# Or skip the optional Level 3 ML prototype
python run_pipeline.py --skip-ml
```

## Key Verified Results (Full 10 fb⁻¹ Starter Dataset)

### Level 1 — Cut-Flow Summary

| Step | Data Events | Data Cum. Eff. | `ggH125` MC (w. eff.) | `VBFH125` MC (w. eff.) |
|---|---:|---:|---:|---:|
| Raw preselected (`photon_n >= 2`) | 7,798,424 | 100.0% | 100.0% (543.6 exp.) | 100.0% (45.9 exp.) |
| Trigger `trigP` | 7,798,424 | 100.0% | 100.0% | 100.0% |
| Valid 4-momenta & `\|phi\| <= pi` | 7,798,420 | 100.00% | 100.00% | 100.00% |
| Trigger-matched photons | 7,796,159 | 99.97% | 99.99% | 99.96% |
| Acceptance `\|eta\| < 2.37` | 7,761,064 | 99.52% | 98.51% | 98.53% |
| Crack veto (`1.37 < \|eta\| < 1.52`) | 7,385,356 | 94.70% | 92.00% | 91.95% |
| `pT_1 > 40`, `pT_2 > 30` GeV | 4,506,922 | 57.79% | 86.79% | 84.79% |
| Tight photon ID (both) | 621,433 | 7.97% | 75.27% | 73.35% |
| Track iso `ptcone30/pT < 0.065` | 294,979 | 3.78% | 69.90% | 68.85% |
| Calo iso `etcone20/pT < 0.065` | **241,283** | **3.09%** | **67.08%** (364.6 exp.) | **66.35%** (30.4 exp.) |

### Level 2 — MC Resolution & Data Mass Spectrum Fits (`[105, 160]` GeV, 1 GeV bins)

- **MC core Gaussian resolution (`ggH125 + VBFH125`):** $\mu_{\text{MC}} = 124.98$ GeV, $\sigma_{\text{MC}} = 2.14$ GeV (FWHM = $5.04$ GeV).
- **Expected SM Higgs yield (`10 fb⁻¹`, `[105, 160]` GeV, after baseline cuts):** **394.9 events** (from `ggH125 + VBFH125` only; `VH` and `ttH` are not in the starter pack).
- **Baseline S+B fit (`exp_poly2`, freely floated $\mu \in [115, 135]$ GeV):**
  - $\hat{\mu} = 124.45 \pm 1.08$ GeV
  - $\hat{N}_S = 321.0 \pm 136.0$ events
  - Local significance $Z = 2.37\sigma$ (**statistics-only**, no systematic uncertainties or look-elsewhere effect).

| Background Model | $\hat{N}_S$ | $\hat{\mu}$ [GeV] | $\chi^2/\text{ndof}$ (B-only) | $p$-value (B-only) | Local $Z$ (stat.) |
|---|---:|---:|---:|---:|---:|
| `exp_poly1` | $266.9 \pm 124.5$ | $124.40 \pm 1.19$ | 1.34 (71.0/53) | 0.050 | $2.16\sigma$ |
| `exp_poly2` (baseline) | $321.0 \pm 136.0$ | $124.45 \pm 1.08$ | 1.37 (71.0/52) | 0.041 | $2.37\sigma$ |
| `bernstein3` | $391.1 \pm 146.9$ | $124.40 \pm 0.97$ | 1.39 (70.8/51) | 0.035 | $2.68\sigma$ |
| `power_law` (poor fit!) | $542.7 \pm 124.1$ | $124.58 \pm 0.80$ | **1.86** (98.4/53) | **0.00015** | $4.43\sigma$ (biased!) |

## Honest Limitations

1. **No continuum background MC** in `HG Starter` — background shape is modeled parametrically from real data.
2. **Spurious signal sensitivity** — as demonstrated by `power_law` ($\chi^2/\text{ndof} = 1.86$, $Z = 4.43\sigma$ vs $2.16$–$2.68\sigma$ for well-fitting models), poor background modeling can manufacture ~2$\sigma$ of artificial excess.
3. **Statistics-only local significance** — experimental systematics (photon energy scale/resolution, ID/isolation/trigger scale factors), spurious-signal uncertainty, and the look-elsewhere effect are not propagated.
4. **Uncategorized inclusive fit** — real ATLAS analyses split diphotons into barrel/endcap, converted/unconverted, and $p_{T,t}$ categories to sharpen resolution and improve sensitivity.
5. **Missing minor production modes** (`VH`, `ttH`) in the MC expectation comparison.
6. **Optional Level 3 ML caveat** — `src/ml_extension.py` uses real-data sidebands (`[105, 118] ∪ [132, 160]` GeV) as a background proxy (`ROC-AUC = 0.972`, `1.51×` lower sideband acceptance at matched classical signal efficiency of `0.700`), which may be inflated by MC-vs-data domain shift.

See [AI_DISCLOSURE.md](AI_DISCLOSURE.md) and [report_outline.md](report_outline.md) for full details.
