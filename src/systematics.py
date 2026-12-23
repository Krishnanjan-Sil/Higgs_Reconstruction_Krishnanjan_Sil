"""Robustness and systematic-sensitivity sweeps for H -> gamma gamma.

Tests how the reconstructed signal yield, fitted mass, and local significance
respond to:
  1. Alternative smooth background models (exp_poly1, exp_poly2, power_law, bernstein3)
  2. Sliding fit windows (shifting [m_min, m_max])
  3. Alternative binning (0.5, 1.0, 2.0 GeV)
  4. Tightened / loosened photon isolation cuts and optional pT/m(gg) relative cuts
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .fitting import fit_spectrum_model, summarize_fit_result
from .selection import SelectionConfig, build_selection_steps, run_cutflow


def sweep_background_models(
    masses_gev: np.ndarray,
    sigma_mc: float,
    models: List[str] | None = None,
    m_min: float = 105.0,
    m_max: float = 160.0,
    bin_width: float = 1.0,
) -> Tuple[pd.DataFrame, Dict[str, Dict]]:
    """Fit all requested background models on the same spectrum and compare."""
    if models is None:
        models = ["exp_poly1", "exp_poly2", "power_law", "bernstein3"]
    rows = []
    full_results: Dict[str, Dict] = {}
    for mname in models:
        res = fit_spectrum_model(
            masses_gev,
            model_name=mname,
            m_min=m_min,
            m_max=m_max,
            bin_width=bin_width,
            sigma_fixed=sigma_mc,
            mu_fixed=None,
        )
        full_results[mname] = res
        rows.append(summarize_fit_result(res))
    return pd.DataFrame(rows), full_results


def sweep_fit_windows(
    masses_gev: np.ndarray,
    sigma_mc: float,
    model_name: str = "exp_poly2",
    windows: List[Tuple[float, float]] | None = None,
    bin_width: float = 1.0,
) -> pd.DataFrame:
    """Slide and resize the invariant-mass fit window to test peak stability."""
    if windows is None:
        windows = [
            (100.0, 160.0),
            (105.0, 160.0),
            (108.0, 160.0),
            (110.0, 160.0),
            (105.0, 150.0),
            (105.0, 170.0),
        ]
    rows = []
    for m_lo, m_hi in windows:
        res = fit_spectrum_model(
            masses_gev,
            model_name=model_name,
            m_min=m_lo,
            m_max=m_hi,
            bin_width=bin_width,
            sigma_fixed=sigma_mc,
            mu_fixed=None,
        )
        row = summarize_fit_result(res)
        row["window"] = f"[{m_lo:.0f}, {m_hi:.0f}]"
        rows.append(row)
    return pd.DataFrame(rows)


def sweep_binning(
    masses_gev: np.ndarray,
    sigma_mc: float,
    model_name: str = "exp_poly2",
    bin_widths: List[float] | None = None,
    m_min: float = 105.0,
    m_max: float = 160.0,
) -> pd.DataFrame:
    """Check sensitivity to histogram bin width."""
    if bin_widths is None:
        bin_widths = [0.5, 1.0, 1.5, 2.0]
    rows = []
    for bw in bin_widths:
        res = fit_spectrum_model(
            masses_gev,
            model_name=model_name,
            m_min=m_min,
            m_max=m_max,
            bin_width=bw,
            sigma_fixed=sigma_mc,
            mu_fixed=None,
        )
        rows.append(summarize_fit_result(res))
    return pd.DataFrame(rows)


def sweep_selection_variations(
    df_data: pd.DataFrame,
    df_mc_signal: pd.DataFrame,
    sigma_mc: float,
    model_name: str = "exp_poly2",
    m_min: float = 105.0,
    m_max: float = 160.0,
) -> pd.DataFrame:
    """Vary isolation, pT, and relative pT/m(gg) cuts; compare yields & fits."""
    variants = {
        "Baseline (iso<0.065, pT>40/30)": SelectionConfig(),
        "Tight iso (<0.040)": SelectionConfig(rel_ptcone30_max=0.040, rel_etcone20_max=0.040),
        "Loose iso (<0.100)": SelectionConfig(rel_ptcone30_max=0.100, rel_etcone20_max=0.100),
        "Higher pT (>45/35 GeV)": SelectionConfig(pt1_min_gev=45.0, pt2_min_gev=35.0),
        "With pT/m > 0.35/0.25": SelectionConfig(use_rel_pt_over_mass=True),
        "No tight ID (diagnostic)": SelectionConfig(require_tight_id=False),
    }
    rows = []
    for label, cfg in variants.items():
        steps = build_selection_steps(cfg)
        _, mask_d = run_cutflow(df_data, steps, weight_col="weight_lumi", sample_name="data")
        _, mask_mc = run_cutflow(
            df_mc_signal, steps, weight_col="weight_lumi", sample_name="signal_mc"
        )
        masses_d = df_data.loc[mask_d, "m_gg_GeV"].to_numpy(dtype=np.float64)
        mc_w = df_mc_signal.loc[mask_mc, "weight_lumi"].to_numpy(dtype=np.float64)
        mc_m = df_mc_signal.loc[mask_mc, "m_gg_GeV"].to_numpy(dtype=np.float64)
        mc_in_win = (mc_m >= m_min) & (mc_m <= m_max)

        fit_res = fit_spectrum_model(
            masses_d,
            model_name=model_name,
            m_min=m_min,
            m_max=m_max,
            bin_width=1.0,
            sigma_fixed=sigma_mc,
            mu_fixed=None,
        )
        row = summarize_fit_result(fit_res)
        row["variant"] = label
        row["n_data_selected"] = int(mask_d.sum())
        row["mc_expected_10fb_in_window"] = float(mc_w[mc_in_win].sum())
        rows.append(row)
    return pd.DataFrame(rows)
