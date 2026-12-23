"""Optional Level 3 ML extension (strictly separated from core cuts-and-fit baseline).

Important scientific caveat for THIS starter dataset:
  - The HG Starter pack provides simulated SIGNAL MC (ggH125, VBFH125) and real
    collision data, but does NOT include simulated continuum diphoton background MC.
  - Real collision data are NOT truth-labelled. Therefore, we explicitly DO NOT
    pretend real data have ground-truth labels.
  - Instead, we demonstrate a **mass-agnostic sideband-proxy study** as an
    educational Level 3 prototype:
      * Signal proxy (y = 1): simulated ggH125 + VBFH125 events passing preselection
      * Background proxy (y = 0): real-data events strictly in the invariant-mass
        SIDEBANDS ([105, 118] GeV U [132, 160] GeV), where signal contamination
        is negligible (< 0.1%).
      * Features EXCLUDE m_gg_GeV (and raw E1/E2) so the classifier cannot cheat
        by sculpting a bump at 125 GeV!
  - We report held-out ROC-AUC, efficiency comparison against the classical
    cut-based baseline, and explicitly document the domain-shift limitation
    (MC vs data differences can bias a data-vs-MC classifier!).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

ML_FEATURES: List[str] = [
    "rel_ptcone30_1",
    "rel_ptcone30_2",
    "rel_etcone20_1",
    "rel_etcone20_2",
    "photon_isTightID_1",
    "photon_isTightID_2",
    "photon_eta_1",
    "photon_eta_2",
    "delta_R",
    "photon_convType_1",
    "photon_convType_2",
]


def run_level3_sideband_prototype(
    df_sig_mc: pd.DataFrame,
    df_data: pd.DataFrame,
    max_per_class: int = 200_000,
    seed: int = 42,
) -> Tuple[Dict, Dict[str, np.ndarray]]:
    """Train/evaluate a mass-agnostic BDT proxy classifier and compare with cuts."""
    rng = np.random.default_rng(seed)

    # Strict sideband mask for background proxy (never touch [118, 132] GeV during training)
    m_d = df_data["m_gg_GeV"].to_numpy(dtype=np.float64)
    sideband_mask = ((m_d >= 105.0) & (m_d <= 118.0)) | ((m_d >= 132.0) & (m_d <= 160.0))
    df_bkg_pool = df_data.loc[sideband_mask]

    n_sig = min(len(df_sig_mc), max_per_class)
    n_bkg = min(len(df_bkg_pool), max_per_class)

    idx_sig = rng.choice(len(df_sig_mc), size=n_sig, replace=False)
    idx_bkg = rng.choice(len(df_bkg_pool), size=n_bkg, replace=False)

    X_sig = df_sig_mc.iloc[idx_sig][ML_FEATURES].astype(np.float32).to_numpy()
    X_bkg = df_bkg_pool.iloc[idx_bkg][ML_FEATURES].astype(np.float32).to_numpy()

    X = np.vstack([X_sig, X_bkg])
    y = np.concatenate([np.ones(n_sig, dtype=np.int32), np.zeros(n_bkg, dtype=np.int32)])

    # Classical baseline pass flag (TightID + rel isolation < 0.065) on same sample
    def _classical_flag(frame: pd.DataFrame) -> np.ndarray:
        return (
            frame["photon_isTightID_1"].to_numpy(dtype=bool)
            & frame["photon_isTightID_2"].to_numpy(dtype=bool)
            & (frame["rel_ptcone30_1"].to_numpy(dtype=np.float64) < 0.065)
            & (frame["rel_ptcone30_2"].to_numpy(dtype=np.float64) < 0.065)
            & (frame["rel_etcone20_1"].to_numpy(dtype=np.float64) < 0.065)
            & (frame["rel_etcone20_2"].to_numpy(dtype=np.float64) < 0.065)
        )

    c_sig = _classical_flag(df_sig_mc.iloc[idx_sig])
    c_bkg = _classical_flag(df_bkg_pool.iloc[idx_bkg])
    c_flag = np.concatenate([c_sig, c_bkg])

    X_tr, X_te, y_tr, y_te, c_tr, c_te = train_test_split(
        X, y, c_flag, test_size=0.30, random_state=seed, stratify=y
    )

    clf = HistGradientBoostingClassifier(
        max_iter=150,
        max_depth=5,
        learning_rate=0.08,
        random_state=seed,
    )
    clf.fit(X_tr, y_tr)
    prob_te = clf.predict_proba(X_te)[:, 1]

    auc = float(roc_auc_score(y_te, prob_te))
    fpr, tpr, thresholds = roc_curve(y_te, prob_te)

    # Compare ML background rejection at the same signal efficiency as the classical cuts
    eff_sig_classical = float(c_te[y_te == 1].mean())
    eff_bkg_classical = float(c_te[y_te == 0].mean())

    idx_match = int(np.argmin(np.abs(tpr - eff_sig_classical)))
    eff_bkg_ml_matched = float(fpr[idx_match])
    thr_matched = float(thresholds[idx_match])

    summary = {
        "status": "prototype_sideband_proxy",
        "caveat": (
            "No simulated continuum diphoton background MC is included in HG Starter. "
            "Trained on signal MC vs real-data mass sidebands ([105,118] U [132,160] GeV) "
            "using mass-agnostic features; domain shift between MC and data may inflate AUC."
        ),
        "features": ML_FEATURES,
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "roc_auc": auc,
        "classical_sig_eff_test": eff_sig_classical,
        "classical_bkg_eff_test": eff_bkg_classical,
        "ml_matched_threshold": thr_matched,
        "ml_bkg_eff_at_classical_sig_eff": eff_bkg_ml_matched,
        "bkg_rejection_gain_factor": (
            eff_bkg_classical / eff_bkg_ml_matched if eff_bkg_ml_matched > 0 else np.nan
        ),
    }

    arrays = {
        "fpr": fpr,
        "tpr": tpr,
        "prob_sig_test": prob_te[y_te == 1],
        "prob_bkg_test": prob_te[y_te == 0],
        "eff_sig_classical": np.array([eff_sig_classical]),
        "eff_bkg_classical": np.array([eff_bkg_classical]),
    }
    return summary, arrays
