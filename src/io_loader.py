"""Data and simulation ingestion for ATLAS 13 TeV Gamma-Gamma Open Data.

Supports:
  - Processed starter Parquet files (data.parquet, ggH125_MC.parquet, VBFH125_MC.parquet)
  - Optional CSV extracts (for quick schema/sanity checks)
  - Optional direct ROOT reading via `uproot` (tree `mini`) for the advanced route

All momenta and energies in the source files are in MeV. This loader keeps raw
values intact or explicitly converts to GeV with suffix checks and schema audits.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Default integrated luminosity of the full 4-period (A+B+C+D) 2020 Open Data release
DEFAULT_LUMI_FB_INV: float = 10.0
MEV_TO_GEV: float = 1e-3

REQUIRED_COMMON_COLS: List[str] = [
    "runNumber",
    "eventNumber",
    "trigP",
    "photon_n",
    "photon_pt_1",
    "photon_eta_1",
    "photon_phi_1",
    "photon_E_1",
    "photon_isTightID_1",
    "photon_ptcone30_1",
    "photon_etcone20_1",
    "photon_trigMatched_1",
    "photon_convType_1",
    "photon_pt_2",
    "photon_eta_2",
    "photon_phi_2",
    "photon_E_2",
    "photon_isTightID_2",
    "photon_ptcone30_2",
    "photon_etcone20_2",
    "photon_trigMatched_2",
    "photon_convType_2",
]

REQUIRED_MC_COLS: List[str] = [
    "mcWeight",
    "scaleFactor_PHOTON",
    "scaleFactor_PhotonTRIGGER",
    "scaleFactor_PILEUP",
    "channelNumber",
    "XSection",
    "SumWeights",
]

ENERGY_MOMENTUM_COLS: List[str] = [
    "photon_pt_1",
    "photon_E_1",
    "photon_ptcone30_1",
    "photon_etcone20_1",
    "photon_pt_2",
    "photon_E_2",
    "photon_ptcone30_2",
    "photon_etcone20_2",
]


def load_manifest(manifest_path: str | Path) -> Dict:
    """Load and return the starter pack MANIFEST.json dictionary."""
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def validate_schema(df: pd.DataFrame, is_mc: bool, sample_name: str = "") -> Dict:
    """Validate required columns, check nulls, unit range, and angular anomalies."""
    required = REQUIRED_COMMON_COLS + (REQUIRED_MC_COLS if is_mc else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"[{sample_name}] Missing required columns: {missing}")

    null_counts = {c: int(v) for c, v in df[required].isna().sum().items() if v > 0}
    pt1_med = float(np.median(df["photon_pt_1"]))
    # Sanity check: ATLAS 13 TeV diphoton median leading pT is ~50 GeV (50,000 MeV)
    if pt1_med < 1_000.0:
        unit_warning = (
            f"Median photon_pt_1 = {pt1_med:.2f} looks too small for MeV; "
            "verify whether input is already in GeV!"
        )
    else:
        unit_warning = None

    bad_phi = int(
        (
            (df["photon_phi_1"].abs() > np.pi + 1e-4)
            | (df["photon_phi_2"].abs() > np.pi + 1e-4)
        ).sum()
    )
    out_of_eta = int(
        ((df["photon_eta_1"].abs() > 2.37) | (df["photon_eta_2"].abs() > 2.37)).sum()
    )
    in_crack = int(
        (
            ((df["photon_eta_1"].abs() > 1.37) & (df["photon_eta_1"].abs() < 1.52))
            | ((df["photon_eta_2"].abs() > 1.37) & (df["photon_eta_2"].abs() < 1.52))
        ).sum()
    )
    non_pos_pt_e = int(
        (
            (df["photon_pt_1"] <= 0)
            | (df["photon_pt_2"] <= 0)
            | (df["photon_E_1"] <= 0)
            | (df["photon_E_2"] <= 0)
        ).sum()
    )

    report = {
        "sample": sample_name,
        "is_mc": bool(is_mc),
        "n_events": int(len(df)),
        "n_columns": int(len(df.columns)),
        "null_counts": null_counts,
        "unit_check_pt1_median_raw": round(pt1_med, 2),
        "unit_warning": unit_warning,
        "n_abs_phi_gt_pi": bad_phi,
        "n_abs_eta_gt_2p37": out_of_eta,
        "n_in_crack_1p37_1p52": in_crack,
        "n_non_positive_pt_or_E": non_pos_pt_e,
        "trigP_true_fraction": float(df["trigP"].mean()),
        "trigMatched_both_fraction": float(
            (df["photon_trigMatched_1"] & df["photon_trigMatched_2"]).mean()
        ),
        "tightID_both_fraction": float(
            (df["photon_isTightID_1"] & df["photon_isTightID_2"]).mean()
        ),
    }

    if is_mc and "photon_truthMatched_1" in df.columns:
        report["truthMatched_both_count"] = int(
            (df["photon_truthMatched_1"] & df["photon_truthMatched_2"]).sum()
        )
    if is_mc:
        report["channelNumber_unique"] = [int(x) for x in df["channelNumber"].unique()]
        report["XSection_pb_unique"] = [float(x) for x in df["XSection"].unique()]
        report["SumWeights_unique"] = [float(x) for x in df["SumWeights"].unique()]
    return report


def compute_mc_weights(
    df: pd.DataFrame, lumi_fb_inv: float = DEFAULT_LUMI_FB_INV
) -> Tuple[np.ndarray, np.ndarray]:
    """Return per-event MC weights (raw product and luminosity-normalised).

    Raw weight:
        w_evt = mcWeight * scaleFactor_PHOTON * scaleFactor_PhotonTRIGGER * scaleFactor_PILEUP
    Luminosity-normalised weight (for expected yield in L fb^-1):
        w_lumi = w_evt * (XSection [pb] * 1000 [pb^-1/fb^-1] * L [fb^-1]) / SumWeights

    Note: Negative NLO MC weights are preserved (never clipped or dropped).
    """
    w_evt = (
        df["mcWeight"].to_numpy(dtype=np.float64)
        * df["scaleFactor_PHOTON"].to_numpy(dtype=np.float64)
        * df["scaleFactor_PhotonTRIGGER"].to_numpy(dtype=np.float64)
        * df["scaleFactor_PILEUP"].to_numpy(dtype=np.float64)
    )
    xsec_pb = df["XSection"].to_numpy(dtype=np.float64)
    sum_w = df["SumWeights"].to_numpy(dtype=np.float64)
    lumi_pb_inv = lumi_fb_inv * 1000.0
    w_lumi = w_evt * (xsec_pb * lumi_pb_inv / sum_w)
    return w_evt, w_lumi


def convert_mev_to_gev_columns(df: pd.DataFrame, inplace: bool = False) -> pd.DataFrame:
    """Create explicit `*_GeV` columns for photon momenta, energies, and isolation."""
    out = df if inplace else df.copy()
    for col in ENERGY_MOMENTUM_COLS:
        if col in out.columns:
            out[f"{col}_GeV"] = out[col].to_numpy(dtype=np.float64) * MEV_TO_GEV
    return out


def load_parquet_sample(
    path: str | Path,
    is_mc: bool,
    sample_name: str,
    columns: Optional[List[str]] = None,
    add_gev_cols: bool = True,
    lumi_fb_inv: float = DEFAULT_LUMI_FB_INV,
) -> Tuple[pd.DataFrame, Dict]:
    """Load a starter Parquet file, validate schema/units, and attach GeV & weight columns."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Sample file not found: {p}")
    df = pd.read_parquet(p, columns=columns)
    audit = validate_schema(df, is_mc=is_mc, sample_name=sample_name)
    if add_gev_cols:
        df = convert_mev_to_gev_columns(df, inplace=True)
    if is_mc:
        w_evt, w_lumi = compute_mc_weights(df, lumi_fb_inv=lumi_fb_inv)
        df["weight_evt"] = w_evt
        df["weight_lumi"] = w_lumi
        audit["sum_weight_evt"] = float(w_evt.sum())
        audit["sum_weight_lumi_10fb"] = float(w_lumi.sum())
        audit["weight_evt_min"] = float(w_evt.min())
        audit["weight_evt_max"] = float(w_evt.max())
        audit["n_negative_weights"] = int((w_evt < 0).sum())
    else:
        # Real collision data always carries unit weight (no truth labels)
        df["weight_evt"] = np.ones(len(df), dtype=np.float64)
        df["weight_lumi"] = np.ones(len(df), dtype=np.float64)
    return df, audit


def load_root_diphoton(
    root_path: str | Path,
    tree_name: str = "mini",
    is_mc: bool = False,
    max_events: Optional[int] = None,
) -> pd.DataFrame:
    """Advanced route: read two leading photons directly from an ATLAS Open Data ROOT file."""
    import uproot
    import awkward as ak

    branches = [
        "runNumber",
        "eventNumber",
        "trigP",
        "photon_n",
        "photon_pt",
        "photon_eta",
        "photon_phi",
        "photon_E",
        "photon_isTightID",
        "photon_ptcone30",
        "photon_etcone20",
        "photon_trigMatched",
        "photon_convType",
    ]
    if is_mc:
        branches += [
            "mcWeight",
            "scaleFactor_PHOTON",
            "scaleFactor_PhotonTRIGGER",
            "scaleFactor_PILEUP",
            "channelNumber",
            "XSection",
            "SumWeights",
        ]

    with uproot.open(f"{root_path}:{tree_name}") as tree:
        arr = tree.arrays(branches, entry_stop=max_events)

    arr = arr[arr["photon_n"] >= 2]
    data: Dict[str, np.ndarray] = {}
    for col in branches:
        if col.startswith("photon_") and col != "photon_n":
            data[f"{col}_1"] = ak.to_numpy(arr[col][:, 0])
            data[f"{col}_2"] = ak.to_numpy(arr[col][:, 1])
        else:
            data[col] = ak.to_numpy(arr[col])
    df = pd.DataFrame(data)
    return convert_mev_to_gev_columns(df, inplace=True)
