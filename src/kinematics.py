"""Diphoton kinematics and invariant-mass calculations.

For two massless photons (m_1 = m_2 = 0):
    m^2(gg) = 2 * pT1 * pT2 * [cosh(eta1 - eta2) - cos(delta_phi)]
where delta_phi is wrapped strictly into [-pi, pi].

An independent cross-check using full 4-vector components (E, px, py, pz) is
also provided to verify numerical consistency.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd


def wrap_delta_phi(phi1: np.ndarray, phi2: np.ndarray) -> np.ndarray:
    """Wrap azimuthal difference (phi1 - phi2) strictly into [-pi, pi]."""
    dphi = np.asarray(phi1, dtype=np.float64) - np.asarray(phi2, dtype=np.float64)
    return (dphi + np.pi) % (2.0 * np.pi) - np.pi


def compute_diphoton_mass_ptetaphi(
    pt1_gev: np.ndarray,
    eta1: np.ndarray,
    phi1: np.ndarray,
    pt2_gev: np.ndarray,
    eta2: np.ndarray,
    phi2: np.ndarray,
    clamp_neg_eps: float = 1e-12,
) -> Tuple[np.ndarray, Dict]:
    """Compute m(gg) [GeV] from (pT, eta, phi) with explicit angular wrapping and checks.

    Uses float64 throughout to avoid float32 cancellation errors for small opening angles.
    """
    pt1 = np.asarray(pt1_gev, dtype=np.float64)
    pt2 = np.asarray(pt2_gev, dtype=np.float64)
    e1 = np.asarray(eta1, dtype=np.float64)
    e2 = np.asarray(eta2, dtype=np.float64)
    p1 = np.asarray(phi1, dtype=np.float64)
    p2 = np.asarray(phi2, dtype=np.float64)

    deta = e1 - e2
    dphi = wrap_delta_phi(p1, p2)

    # Guard against cosh overflow for unphysical extreme |deta|
    with np.errstate(over="ignore", invalid="ignore"):
        m2 = 2.0 * pt1 * pt2 * (np.cosh(deta) - np.cos(dphi))

    n_total = int(len(m2))
    n_nonfinite = int((~np.isfinite(m2)).sum())
    n_negative_strict = int((m2 < -clamp_neg_eps).sum())
    n_tiny_negative = int(((m2 < 0.0) & (m2 >= -clamp_neg_eps)).sum())

    m2_safe = np.where(np.isfinite(m2) & (m2 >= -clamp_neg_eps), np.maximum(m2, 0.0), np.nan)
    m_gg = np.sqrt(m2_safe)

    diagnostics = {
        "n_total": n_total,
        "n_nonfinite": n_nonfinite,
        "n_negative_strict": n_negative_strict,
        "n_tiny_negative_clamped": n_tiny_negative,
        "max_abs_dphi_after_wrap": float(np.nanmax(np.abs(dphi))) if n_total else 0.0,
        "m_gg_min_gev": float(np.nanmin(m_gg)) if n_total else np.nan,
        "m_gg_median_gev": float(np.nanmedian(m_gg)) if n_total else np.nan,
        "m_gg_max_gev": float(np.nanmax(m_gg)) if n_total else np.nan,
    }
    return m_gg, diagnostics


def compute_diphoton_mass_4vec(
    pt1_gev: np.ndarray,
    eta1: np.ndarray,
    phi1: np.ndarray,
    E1_gev: np.ndarray,
    pt2_gev: np.ndarray,
    eta2: np.ndarray,
    phi2: np.ndarray,
    E2_gev: np.ndarray,
) -> np.ndarray:
    """Independent cross-check: m(gg) from (E, px, py, pz) four-momentum addition."""
    px1 = pt1_gev * np.cos(phi1)
    py1 = pt1_gev * np.sin(phi1)
    pz1 = pt1_gev * np.sinh(eta1)
    px2 = pt2_gev * np.cos(phi2)
    py2 = pt2_gev * np.sin(phi2)
    pz2 = pt2_gev * np.sinh(eta2)

    E = E1_gev + E2_gev
    px = px1 + px2
    py = py1 + py2
    pz = pz1 + pz2
    m2 = E * E - (px * px + py * py + pz * pz)
    return np.sqrt(np.maximum(m2, 0.0))


def add_kinematic_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """Attach m_gg_GeV, delta_phi, delta_eta, delta_R, and diphoton pT/y to dataframe."""
    out = df.copy()
    pt1 = out["photon_pt_1_GeV"].to_numpy(dtype=np.float64)
    pt2 = out["photon_pt_2_GeV"].to_numpy(dtype=np.float64)
    eta1 = out["photon_eta_1"].to_numpy(dtype=np.float64)
    eta2 = out["photon_eta_2"].to_numpy(dtype=np.float64)
    phi1 = out["photon_phi_1"].to_numpy(dtype=np.float64)
    phi2 = out["photon_phi_2"].to_numpy(dtype=np.float64)

    m_gg, diag = compute_diphoton_mass_ptetaphi(pt1, eta1, phi1, pt2, eta2, phi2)
    deta = eta1 - eta2
    dphi = wrap_delta_phi(phi1, phi2)
    dR = np.sqrt(deta * deta + dphi * dphi)

    px = pt1 * np.cos(phi1) + pt2 * np.cos(phi2)
    py = pt1 * np.sin(phi1) + pt2 * np.sin(phi2)
    pt_gg = np.sqrt(px * px + py * py)

    # Four-vector consistency check on up to 50k valid events
    n_chk = min(len(out), 50_000)
    if n_chk > 0 and "photon_E_1_GeV" in out.columns:
        m_4v = compute_diphoton_mass_4vec(
            pt1[:n_chk],
            eta1[:n_chk],
            phi1[:n_chk],
            out["photon_E_1_GeV"].to_numpy(dtype=np.float64)[:n_chk],
            pt2[:n_chk],
            eta2[:n_chk],
            phi2[:n_chk],
            out["photon_E_2_GeV"].to_numpy(dtype=np.float64)[:n_chk],
        )
        diff = np.abs(m_gg[:n_chk] - m_4v)
        diag["fourvec_crosscheck_max_abs_diff_gev"] = float(np.nanmax(diff))
        diag["fourvec_crosscheck_median_abs_diff_gev"] = float(np.nanmedian(diff))

    out["m_gg_GeV"] = m_gg
    out["delta_eta"] = deta
    out["delta_phi"] = dphi
    out["delta_R"] = dR
    out["pt_gg_GeV"] = pt_gg
    out["rel_ptcone30_1"] = out["photon_ptcone30_1"].to_numpy(dtype=np.float64) / out[
        "photon_pt_1"
    ].to_numpy(dtype=np.float64)
    out["rel_ptcone30_2"] = out["photon_ptcone30_2"].to_numpy(dtype=np.float64) / out[
        "photon_pt_2"
    ].to_numpy(dtype=np.float64)
    out["rel_etcone20_1"] = out["photon_etcone20_1"].to_numpy(dtype=np.float64) / out[
        "photon_pt_1"
    ].to_numpy(dtype=np.float64)
    out["rel_etcone20_2"] = out["photon_etcone20_2"].to_numpy(dtype=np.float64) / out[
        "photon_pt_2"
    ].to_numpy(dtype=np.float64)
    return out, diag
