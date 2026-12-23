"""Photon candidate definitions, physics-justified selection cuts, and cut-flow logging.

Design principles (anti-tuning guardrail):
  - Cuts are motivated by ATLAS detector geometry, trigger turn-on thresholds,
    shower-shape photon ID, and track/calorimeter isolation — NOT tuned on the
    real-data 125 GeV signal region.
  - Identical cuts are applied to real collision data and simulated signal MC.
  - MC weights are used ONLY for simulation yields, never for real data.
  - Cut-flow counts are strictly non-increasing (asserted programmatically).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SelectionConfig:
    """Configurable selection thresholds with ATLAS-standard physics defaults."""

    eta_max: float = 2.37
    crack_low: float = 1.37
    crack_high: float = 1.52
    pt1_min_gev: float = 40.0
    pt2_min_gev: float = 30.0
    rel_ptcone30_max: float = 0.065
    rel_etcone20_max: float = 0.065
    require_trigger: bool = True
    require_trig_matched: bool = True
    require_tight_id: bool = True
    # Optional relative pT/m(gg) cut (disabled in baseline to avoid sculpting discussion)
    use_rel_pt_over_mass: bool = False
    rel_pt1_mass_min: float = 0.35
    rel_pt2_mass_min: float = 0.25


def build_selection_steps(
    cfg: SelectionConfig = SelectionConfig(),
) -> List[Tuple[str, str, Callable[[pd.DataFrame], np.ndarray]]]:
    """Return ordered list of (step_name, physics_reason, boolean_mask_fn)."""
    steps: List[Tuple[str, str, Callable[[pd.DataFrame], np.ndarray]]] = []

    if cfg.require_trigger:
        steps.append(
            (
                "Diphoton trigger (trigP)",
                "Event passed ATLAS online diphoton trigger preselection",
                lambda d: d["trigP"].to_numpy(dtype=bool),
            )
        )

    steps.append(
        (
            "Valid 4-momenta & |phi| <= pi",
            "Remove non-finite, non-positive pT/E, or corrupted |phi| > pi entries",
            lambda d: (
                np.isfinite(d["photon_pt_1_GeV"].to_numpy(dtype=np.float64))
                & np.isfinite(d["photon_pt_2_GeV"].to_numpy(dtype=np.float64))
                & np.isfinite(d["photon_eta_1"].to_numpy(dtype=np.float64))
                & np.isfinite(d["photon_eta_2"].to_numpy(dtype=np.float64))
                & np.isfinite(d["photon_phi_1"].to_numpy(dtype=np.float64))
                & np.isfinite(d["photon_phi_2"].to_numpy(dtype=np.float64))
                & (d["photon_pt_1_GeV"].to_numpy(dtype=np.float64) > 0.0)
                & (d["photon_pt_2_GeV"].to_numpy(dtype=np.float64) > 0.0)
                & (d["photon_E_1_GeV"].to_numpy(dtype=np.float64) > 0.0)
                & (d["photon_E_2_GeV"].to_numpy(dtype=np.float64) > 0.0)
                & (np.abs(d["photon_phi_1"].to_numpy(dtype=np.float64)) <= np.pi + 1e-4)
                & (np.abs(d["photon_phi_2"].to_numpy(dtype=np.float64)) <= np.pi + 1e-4)
            ),
        )
    )

    if cfg.require_trig_matched:
        steps.append(
            (
                "Trigger-matched photons",
                "Require both leading photons to match the fired diphoton trigger objects",
                lambda d: (
                    d["photon_trigMatched_1"].to_numpy(dtype=bool)
                    & d["photon_trigMatched_2"].to_numpy(dtype=bool)
                ),
            )
        )

    steps.append(
        (
            f"Acceptance |eta| < {cfg.eta_max:.2f}",
            "Keep photons within the precision-tracking EM calorimeter coverage",
            lambda d: (
                (np.abs(d["photon_eta_1"].to_numpy(dtype=np.float64)) < cfg.eta_max)
                & (np.abs(d["photon_eta_2"].to_numpy(dtype=np.float64)) < cfg.eta_max)
            ),
        )
    )

    steps.append(
        (
            f"Crack veto ({cfg.crack_low:.2f} < |eta| < {cfg.crack_high:.2f})",
            "Exclude barrel-endcap LAr transition region with degraded energy resolution",
            lambda d: (
                ~(
                    (np.abs(d["photon_eta_1"].to_numpy(dtype=np.float64)) > cfg.crack_low)
                    & (np.abs(d["photon_eta_1"].to_numpy(dtype=np.float64)) < cfg.crack_high)
                )
                & ~(
                    (np.abs(d["photon_eta_2"].to_numpy(dtype=np.float64)) > cfg.crack_low)
                    & (np.abs(d["photon_eta_2"].to_numpy(dtype=np.float64)) < cfg.crack_high)
                )
            ),
        )
    )

    steps.append(
        (
            f"pT_1 > {cfg.pt1_min_gev:.0f} GeV, pT_2 > {cfg.pt2_min_gev:.0f} GeV",
            "Place both photons safely on the diphoton trigger efficiency plateau",
            lambda d: (
                (d["photon_pt_1_GeV"].to_numpy(dtype=np.float64) > cfg.pt1_min_gev)
                & (d["photon_pt_2_GeV"].to_numpy(dtype=np.float64) > cfg.pt2_min_gev)
            ),
        )
    )

    if cfg.require_tight_id:
        steps.append(
            (
                "Tight photon ID (both)",
                "Reject jets faking photons using calorimeter shower-shape requirements",
                lambda d: (
                    d["photon_isTightID_1"].to_numpy(dtype=bool)
                    & d["photon_isTightID_2"].to_numpy(dtype=bool)
                ),
            )
        )

    steps.append(
        (
            f"Track isolation (ptcone30/pT < {cfg.rel_ptcone30_max:.3f})",
            "Suppress non-prompt photons inside hadronic jets via nearby track pT",
            lambda d: (
                (
                    d["photon_ptcone30_1"].to_numpy(dtype=np.float64)
                    / d["photon_pt_1"].to_numpy(dtype=np.float64)
                    < cfg.rel_ptcone30_max
                )
                & (
                    d["photon_ptcone30_2"].to_numpy(dtype=np.float64)
                    / d["photon_pt_2"].to_numpy(dtype=np.float64)
                    < cfg.rel_ptcone30_max
                )
            ),
        )
    )

    steps.append(
        (
            f"Calo isolation (etcone20/pT < {cfg.rel_etcone20_max:.3f})",
            "Suppress neutral-hadron/pi0 backgrounds via calorimeter cone energy",
            lambda d: (
                (
                    d["photon_etcone20_1"].to_numpy(dtype=np.float64)
                    / d["photon_pt_1"].to_numpy(dtype=np.float64)
                    < cfg.rel_etcone20_max
                )
                & (
                    d["photon_etcone20_2"].to_numpy(dtype=np.float64)
                    / d["photon_pt_2"].to_numpy(dtype=np.float64)
                    < cfg.rel_etcone20_max
                )
            ),
        )
    )

    if cfg.use_rel_pt_over_mass:
        def _rel_pt_mass_mask(d: pd.DataFrame) -> np.ndarray:
            m = d["m_gg_GeV"].to_numpy(dtype=np.float64)
            pt1 = d["photon_pt_1_GeV"].to_numpy(dtype=np.float64)
            pt2 = d["photon_pt_2_GeV"].to_numpy(dtype=np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                r1 = np.where(m > 0.0, pt1 / m, -1.0)
                r2 = np.where(m > 0.0, pt2 / m, -1.0)
            return (r1 > cfg.rel_pt1_mass_min) & (r2 > cfg.rel_pt2_mass_min)

        steps.append(
            (
                f"pT1/m > {cfg.rel_pt1_mass_min:.2f}, pT2/m > {cfg.rel_pt2_mass_min:.2f}",
                "ATLAS-style relative pT cuts to suppress low-mass continuum background",
                _rel_pt_mass_mask,
            )
        )

    return steps


def run_cutflow(
    df: pd.DataFrame,
    steps: List[Tuple[str, str, Callable[[pd.DataFrame], np.ndarray]]],
    weight_col: str = "weight_lumi",
    sample_name: str = "data",
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Apply cuts sequentially, log raw & weighted yields, and assert monotonicity."""
    mask = np.ones(len(df), dtype=bool)
    w = (
        df[weight_col].to_numpy(dtype=np.float64)
        if weight_col in df.columns
        else np.ones(len(df), dtype=np.float64)
    )

    rows = [
        {
            "sample": sample_name,
            "step_idx": 0,
            "cut": "Raw preselected (photon_n >= 2)",
            "reason": "Starter table baseline (no selection applied yet)",
            "events": int(len(df)),
            "weighted": float(w.sum()),
            "step_eff_raw": 1.0,
            "cum_eff_raw": 1.0,
            "step_eff_weighted": 1.0,
            "cum_eff_weighted": 1.0,
        }
    ]

    prev_raw = int(len(df))
    prev_w = float(w.sum())
    start_raw = prev_raw
    start_w = prev_w

    for idx, (name, reason, fn) in enumerate(steps, start=1):
        step_mask = np.asarray(fn(df), dtype=bool)
        if len(step_mask) != len(df):
            raise ValueError(f"Mask length mismatch at step '{name}'")
        mask &= step_mask
        cur_raw = int(mask.sum())
        cur_w = float(w[mask].sum())

        if cur_raw > prev_raw:
            raise RuntimeError(
                f"Cut-flow bookkeeping bug at '{name}': {cur_raw} > {prev_raw}"
            )

        rows.append(
            {
                "sample": sample_name,
                "step_idx": idx,
                "cut": name,
                "reason": reason,
                "events": cur_raw,
                "weighted": cur_w,
                "step_eff_raw": cur_raw / prev_raw if prev_raw > 0 else np.nan,
                "cum_eff_raw": cur_raw / start_raw if start_raw > 0 else np.nan,
                "step_eff_weighted": cur_w / prev_w if prev_w != 0 else np.nan,
                "cum_eff_weighted": cur_w / start_w if start_w != 0 else np.nan,
            }
        )
        prev_raw = cur_raw
        prev_w = cur_w

    return pd.DataFrame(rows), mask
