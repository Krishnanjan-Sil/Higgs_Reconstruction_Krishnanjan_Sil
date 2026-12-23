#!/usr/bin/env python3
"""Deterministic end-to-end pipeline for Higgs -> gamma gamma reconstruction.

Usage:
    python run_pipeline.py
    python run_pipeline.py --skip-ml

Generates all tables, JSON summaries, and diagnostic plots in results/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.fitting import (
    fit_mc_signal_resolution,
    fit_spectrum_model,
    summarize_fit_result,
)
from src.io_loader import (
    DEFAULT_LUMI_FB_INV,
    load_manifest,
    load_parquet_sample,
)
from src.kinematics import add_kinematic_features
from src.ml_extension import run_level3_sideband_prototype
from src.selection import SelectionConfig, build_selection_steps, run_cutflow
from src.systematics import (
    sweep_background_models,
    sweep_binning,
    sweep_fit_windows,
    sweep_selection_variations,
)

# Consistent, readable plotting style
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _save(fig: plt.Figure, out_path: Path) -> None:
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_eda_pt_eta(
    df_data: pd.DataFrame, df_ggh: pd.DataFrame, df_vbf: pd.DataFrame, out_path: Path
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    samples = [
        ("Real Data (preselected)", df_data, "#1f2937", None),
        ("ggH125 MC (weighted)", df_ggh, "#dc2626", "weight_lumi"),
        ("VBFH125 MC (weighted)", df_vbf, "#2563eb", "weight_lumi"),
    ]

    # Leading & subleading pT
    for ax, col, title, cut_val in [
        (axes[0, 0], "photon_pt_1_GeV", "Leading Photon $p_{T,1}$ [GeV]", 40.0),
        (axes[0, 1], "photon_pt_2_GeV", "Subleading Photon $p_{T,2}$ [GeV]", 30.0),
    ]:
        bins = np.linspace(20, 180, 65)
        for label, df, color, wcol in samples:
            vals = df[col].to_numpy(dtype=np.float64)
            w = df[wcol].to_numpy(dtype=np.float64) if wcol else None
            ax.hist(
                vals,
                bins=bins,
                weights=w,
                density=True,
                histtype="step",
                linewidth=1.6,
                color=color,
                label=label,
            )
        ax.axvline(cut_val, color="black", linestyle="--", linewidth=1.2, label=f"Cut: {cut_val:.0f} GeV")
        ax.set_xlabel(title)
        ax.set_ylabel("Normalised Density")
        ax.set_title(title)
        ax.legend()

    # Leading & subleading eta
    for ax, col, title in [
        (axes[1, 0], "photon_eta_1", r"Leading Photon $\eta_1$"),
        (axes[1, 1], "photon_eta_2", r"Subleading Photon $\eta_2$"),
    ]:
        bins = np.linspace(-2.6, 2.6, 66)
        for label, df, color, wcol in samples:
            vals = df[col].to_numpy(dtype=np.float64)
            w = df[wcol].to_numpy(dtype=np.float64) if wcol else None
            ax.hist(
                vals,
                bins=bins,
                weights=w,
                density=True,
                histtype="step",
                linewidth=1.6,
                color=color,
                label=label,
            )
        for sign in (-1, 1):
            ax.axvspan(sign * 1.37, sign * 1.52, color="gray", alpha=0.25, label="Crack veto" if sign == 1 else None)
            ax.axvline(sign * 2.37, color="black", linestyle=":", linewidth=1.0)
        ax.set_xlabel(title)
        ax.set_ylabel("Normalised Density")
        ax.set_title(title)
        ax.legend(fontsize=7.5)

    fig.suptitle(
        "ATLAS 13 TeV Open Data (Educational): Photon $p_T$ and $\\eta$ Before Selection",
        y=1.01,
        fontsize=12,
        fontweight="bold",
    )
    _save(fig, out_path)


def plot_eda_isolation(
    df_data: pd.DataFrame, df_ggh: pd.DataFrame, df_vbf: pd.DataFrame, out_path: Path
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    samples = [
        ("Real Data", df_data, "#1f2937", None),
        ("ggH125 MC", df_ggh, "#dc2626", "weight_lumi"),
        ("VBFH125 MC", df_vbf, "#2563eb", "weight_lumi"),
    ]
    panels = [
        (axes[0, 0], "rel_ptcone30_1", r"Leading `ptcone30` / $p_{T,1}$", (-0.01, 0.35)),
        (axes[0, 1], "rel_ptcone30_2", r"Subleading `ptcone30` / $p_{T,2}$", (-0.01, 0.35)),
        (axes[1, 0], "rel_etcone20_1", r"Leading `etcone20` / $p_{T,1}$", (-0.05, 0.30)),
        (axes[1, 1], "rel_etcone20_2", r"Subleading `etcone20` / $p_{T,2}$", (-0.05, 0.30)),
    ]
    for ax, col, title, rng in panels:
        bins = np.linspace(rng[0], rng[1], 70)
        for label, df, color, wcol in samples:
            vals = df[col].to_numpy(dtype=np.float64)
            w = df[wcol].to_numpy(dtype=np.float64) if wcol else None
            ax.hist(
                vals,
                bins=bins,
                weights=w,
                density=True,
                histtype="step",
                linewidth=1.6,
                color=color,
                label=label,
            )
        ax.axvline(0.065, color="black", linestyle="--", linewidth=1.2, label="Baseline < 0.065")
        ax.set_xlabel(title)
        ax.set_ylabel("Normalised Density")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.legend(fontsize=8)

    fig.suptitle(
        "Relative Track & Calorimeter Isolation (Preselected Events, Log Scale)",
        y=1.01,
        fontsize=12,
        fontweight="bold",
    )
    _save(fig, out_path)


def plot_cutflow(cf_all: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    palette = {"data": "#1f2937", "ggH125_MC": "#dc2626", "VBFH125_MC": "#2563eb"}
    labels = {
        "data": "Real Data (raw count fraction)",
        "ggH125_MC": "ggH125 MC (weighted fraction)",
        "VBFH125_MC": "VBFH125 MC (weighted fraction)",
    }
    x = None
    tick_labels = None
    for sname in ["data", "ggH125_MC", "VBFH125_MC"]:
        sub = cf_all[cf_all["sample"] == sname].sort_values("step_idx")
        x = sub["step_idx"].to_numpy()
        y = (
            sub["cum_eff_raw"].to_numpy()
            if sname == "data"
            else sub["cum_eff_weighted"].to_numpy()
        )
        tick_labels = sub["cut"].tolist()
        ax.plot(x, 100.0 * y, marker="o", linewidth=2.0, color=palette[sname], label=labels[sname])

    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel("Cumulative Efficiency [%]")
    ax.set_ylim(0, 108)
    ax.set_title("Sequential Cut-Flow Survival Efficiency (Identical Cuts, Data vs Signal MC)")
    ax.legend()
    _save(fig, out_path)


def plot_mass_before_after(
    m_raw: np.ndarray, m_sel: np.ndarray, out_path: Path
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    bins = np.linspace(100, 160, 61)
    ax1.hist(m_raw, bins=bins, histtype="stepfilled", alpha=0.35, color="#64748b", label="Before selection")
    ax1.hist(m_sel, bins=bins, histtype="step", linewidth=1.8, color="#dc2626", label="After baseline cuts")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"$m(\gamma\gamma)$ [GeV]")
    ax1.set_ylabel("Events / 1 GeV")
    ax1.set_title("Raw vs Selected Yield (Log Scale)")
    ax1.legend()

    ax2.hist(m_raw, bins=bins, density=True, histtype="step", linewidth=1.6, color="#64748b", label="Before selection (shape)")
    ax2.hist(m_sel, bins=bins, density=True, histtype="step", linewidth=1.8, color="#dc2626", label="After baseline cuts (shape)")
    ax2.set_xlabel(r"$m(\gamma\gamma)$ [GeV]")
    ax2.set_ylabel("Normalised Density")
    ax2.set_title("Shape Comparison (Linear Scale)")
    ax2.legend()

    fig.suptitle(
        "Diphoton Invariant Mass Before and After Baseline Selection Cuts (Real Data)",
        y=1.01,
        fontsize=12,
        fontweight="bold",
    )
    _save(fig, out_path)


def plot_mc_resolution(mc_res: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    c = mc_res["centers"]
    h = mc_res["hist"]
    e = mc_res["err"]
    ax.errorbar(c, h, yerr=e, fmt="o", markersize=3.5, color="#1f2937", ecolor="#64748b", label=r"ggH125 + VBFH125 MC ($10\ \mathrm{fb}^{-1}$)")
    ax.plot(c, mc_res["fit_curve"], color="#dc2626", linewidth=2.0, label=(
        f"Gaussian core fit:\n"
        f"  $\\mu = {mc_res['mu_mc_gev']:.2f} \\pm {mc_res['mu_mc_err_gev']:.2f}$ GeV\n"
        f"  $\\sigma = {mc_res['sigma_mc_gev']:.2f} \\pm {mc_res['sigma_mc_err_gev']:.2f}$ GeV\n"
        f"  FWHM = {mc_res['fwhm_mc_gev']:.2f} GeV"
    ))
    ax.set_xlabel(r"$m(\gamma\gamma)$ [GeV]")
    ax.set_ylabel("Expected Events / 0.25 GeV")
    ax.set_title(r"Simulated Higgs Signal Resolution (Detector-Smeared Width $\gg \Gamma_H \approx 4$ MeV)")
    ax.legend()
    _save(fig, out_path)


def plot_sb_fit(fit_res: dict, out_path: Path, mc_exp_10fb: float) -> None:
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(9.2, 7.2), gridspec_kw={"height_ratios": [3, 1.3]}, sharex=True
    )
    c = fit_res["centers"]
    n = fit_res["n_obs"]
    err = np.sqrt(np.maximum(n, 1.0))

    ax_top.errorbar(c, n, yerr=err, fmt="o", markersize=4, color="#111827", capsize=2, label=r"ATLAS Open Data ($10\ \mathrm{fb}^{-1}$)")
    ax_top.plot(c, fit_res["bkg_only_curve"], "--", color="#2563eb", linewidth=1.6, label=f"B-only ({fit_res['model']})")
    ax_top.plot(c, fit_res["sb_bkg_curve"], ":", color="#6b7280", linewidth=1.4, label="S+B background component")
    ax_top.plot(c, fit_res["sb_tot_curve"], "-", color="#dc2626", linewidth=2.1, label=(
        f"S+B fit ($\\sigma_{{MC}}={fit_res['sigma_fixed_gev']:.2f}$ GeV fixed):\n"
        f"  $\\hat{{\\mu}} = {fit_res['mu_gev']:.2f} \\pm {fit_res['mu_err_gev']:.2f}$ GeV\n"
        f"  $\\hat{{N}}_S = {fit_res['n_sig']:.0f} \\pm {fit_res['n_sig_err']:.0f}$ "
        f"(SM MC: {mc_exp_10fb:.0f})\n"
        f"  Local $Z = {fit_res['local_significance_sigma']:.2f}\\sigma$ (stat. only)"
    ))
    ax_top.set_ylabel(f"Events / {fit_res['bin_width']:.1f} GeV")
    ax_top.set_title(
        f"ATLAS 13 TeV Open Data (Educational): $H \\to \\gamma\\gamma$ Invariant Mass Fit ({fit_res['model']})"
    )
    ax_top.legend(loc="upper right", frameon=True)

    # Bottom panel: Data - B(from S+B)
    resid = n - fit_res["sb_bkg_curve"]
    ax_bot.axhline(0.0, color="#6b7280", linestyle=":", linewidth=1.2)
    ax_bot.errorbar(c, resid, yerr=err, fmt="o", markersize=3.8, color="#111827", capsize=2)
    ax_bot.plot(c, fit_res["sb_sig_curve"], color="#dc2626", linewidth=2.0, label="Fitted Gaussian signal")
    ax_bot.set_xlabel(r"$m(\gamma\gamma)$ [GeV]")
    ax_bot.set_ylabel("Data - Bkg")
    ax_bot.legend(loc="upper right", fontsize=8)
    _save(fig, out_path)


def plot_background_models(full_results: dict, out_path: Path) -> None:
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(9.5, 7.0), gridspec_kw={"height_ratios": [2.6, 1.4]}, sharex=True
    )
    colors = {
        "exp_poly1": "#0284c7",
        "exp_poly2": "#dc2626",
        "power_law": "#16a34a",
        "bernstein3": "#9333ea",
    }
    first = next(iter(full_results.values()))
    c = first["centers"]
    n = first["n_obs"]
    err = np.sqrt(np.maximum(n, 1.0))

    ax_top.errorbar(c, n, yerr=err, fmt="o", markersize=3.5, color="#111827", alpha=0.85, label="Real Data")
    for mname, res in full_results.items():
        ax_top.plot(
            c,
            res["sb_tot_curve"],
            linewidth=1.8,
            color=colors.get(mname, "black"),
            label=f"{mname}: $N_S={res['n_sig']:.0f}\\pm{res['n_sig_err']:.0f}$, $\\mu={res['mu_gev']:.2f}$, $Z={res['local_significance_sigma']:.2f}\\sigma$",
        )
        pull = (n - res["bkg_only_curve"]) / err
        ax_bot.plot(c, pull, linewidth=1.3, alpha=0.85, color=colors.get(mname, "black"), label=f"{mname} (B-only pull)")

    ax_top.set_ylabel("Events / 1.0 GeV")
    ax_top.set_title("Comparison of Four Smooth Background Models (B-only Pulls Below)")
    ax_top.legend(fontsize=8)
    ax_bot.axhline(0.0, color="black", linestyle=":", linewidth=1.0)
    ax_bot.set_xlabel(r"$m(\gamma\gamma)$ [GeV]")
    ax_bot.set_ylabel("(Data - B) / $\\sqrt{N}$")
    ax_bot.legend(fontsize=7.5, ncol=2)
    _save(fig, out_path)


def plot_systematics_summary(
    df_models: pd.DataFrame,
    df_win: pd.DataFrame,
    df_cuts: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.9), sharey=False)

    panels = [
        (axes[0], df_models, "model", "Background Model Choice"),
        (axes[1], df_win, "window", "Fit Window Variation"),
        (axes[2], df_cuts, "variant", "Selection Cut Variations"),
    ]
    for ax, df, label_col, title in panels:
        y = np.arange(len(df))
        ax.errorbar(
            df["n_sig"],
            y,
            xerr=df["n_sig_err"],
            fmt="o",
            color="#dc2626",
            ecolor="#1f2937",
            capsize=3,
            linewidth=1.5,
        )
        ax.axvline(0.0, color="#6b7280", linestyle=":", linewidth=1.0)
        ax.set_yticks(y)
        ax.set_yticklabels(df[label_col].tolist(), fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel(r"Fitted Signal Yield $\hat{N}_S$")
        ax.set_title(title)

    fig.suptitle(
        "Systematic Sensitivity: Fitted Signal Yield Across Modeling & Selection Choices",
        y=1.02,
        fontsize=12,
        fontweight="bold",
    )
    _save(fig, out_path)


def plot_level3_ml(ml_summary: dict, ml_arrays: dict, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.7))

    ax1.plot(ml_arrays["fpr"], ml_arrays["tpr"], color="#2563eb", linewidth=2.0, label=f"HGBDT proxy (AUC = {ml_summary['roc_auc']:.3f})")
    ax1.plot([0, 1], [0, 1], "--", color="gray", linewidth=1.0, label="Random guess")
    ax1.scatter(
        [ml_summary["classical_bkg_eff_test"]],
        [ml_summary["classical_sig_eff_test"]],
        color="#dc2626",
        s=65,
        zorder=5,
        label=f"Classical cuts (TPR={ml_summary['classical_sig_eff_test']:.3f}, FPR={ml_summary['classical_bkg_eff_test']:.3f})",
    )
    ax1.set_xlabel("Sideband Data Efficiency (FPR proxy)")
    ax1.set_ylabel("Signal MC Efficiency (TPR)")
    ax1.set_title("ROC Curve (Mass-Agnostic Sideband Proxy)")
    ax1.legend(fontsize=8)

    bins = np.linspace(0, 1, 50)
    ax2.hist(ml_arrays["prob_sig_test"], bins=bins, density=True, histtype="step", linewidth=1.8, color="#dc2626", label="Signal MC (test)")
    ax2.hist(ml_arrays["prob_bkg_test"], bins=bins, density=True, histtype="step", linewidth=1.8, color="#1f2937", label="Data sidebands (test)")
    ax2.axvline(ml_summary["ml_matched_threshold"], color="#2563eb", linestyle="--", linewidth=1.2, label=f"Matched thr = {ml_summary['ml_matched_threshold']:.2f}")
    ax2.set_xlabel("Classifier Score $P(\\mathrm{signal\\ proxy})$")
    ax2.set_ylabel("Normalised Density")
    ax2.set_title("Held-Out Classifier Score Distributions")
    ax2.legend(fontsize=8)

    fig.suptitle(
        "Optional Level 3 Prototype: MC Signal vs Data Sidebands (Domain-Shift Caveat Applies)",
        y=1.02,
        fontsize=11.5,
        fontweight="bold",
    )
    _save(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full H->yy analysis pipeline")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/starter_full/higgs_starter_full",
        help="Path to unpacked starter folder containing data/ and MANIFEST.json",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="results",
        help="Directory for tables, JSON summaries, and plots",
    )
    parser.add_argument(
        "--skip-ml",
        action="store_true",
        help="Skip optional Level 3 ML prototype",
    )
    args = parser.parse_args()

    t0 = time.time()
    data_root = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading starter datasets & manifest...")
    manifest = load_manifest(data_root / "MANIFEST.json")
    df_data, audit_data = load_parquet_sample(
        data_root / "data" / "data.parquet", is_mc=False, sample_name="data"
    )
    df_ggh, audit_ggh = load_parquet_sample(
        data_root / "data" / "ggH125_MC.parquet", is_mc=True, sample_name="ggH125_MC"
    )
    df_vbf, audit_vbf = load_parquet_sample(
        data_root / "data" / "VBFH125_MC.parquet", is_mc=True, sample_name="VBFH125_MC"
    )

    print("[2/6] Computing diphoton kinematics & 4-vector cross-checks...")
    df_data, kin_data = add_kinematic_features(df_data)
    df_ggh, kin_ggh = add_kinematic_features(df_ggh)
    df_vbf, kin_vbf = add_kinematic_features(df_vbf)

    # Save audit report
    audit_all = {
        "manifest_tier": manifest.get("release_tier"),
        "lumi_fb_inv": DEFAULT_LUMI_FB_INV,
        "samples": {"data": audit_data, "ggH125_MC": audit_ggh, "VBFH125_MC": audit_vbf},
        "kinematics_checks": {"data": kin_data, "ggH125_MC": kin_ggh, "VBFH125_MC": kin_vbf},
    }
    (out_dir / "audit_summary.json").write_text(json.dumps(audit_all, indent=2), encoding="utf-8")

    print("[3/6] Running photon selection & cut-flow (identical cuts on data & MC)...")
    cfg = SelectionConfig()
    steps = build_selection_steps(cfg)
    cf_data, mask_data = run_cutflow(df_data, steps, weight_col="weight_lumi", sample_name="data")
    cf_ggh, mask_ggh = run_cutflow(df_ggh, steps, weight_col="weight_lumi", sample_name="ggH125_MC")
    cf_vbf, mask_vbf = run_cutflow(df_vbf, steps, weight_col="weight_lumi", sample_name="VBFH125_MC")
    cf_all = pd.concat([cf_data, cf_ggh, cf_vbf], ignore_index=True)
    cf_all.to_csv(out_dir / "cutflow_table.csv", index=False)

    # EDA & cut-flow plots (use 400k deterministic subset of data for histogram speed? No, full 7.8M is fast in numpy!)
    plot_eda_pt_eta(df_data, df_ggh, df_vbf, plot_dir / "01_eda_pt_eta_distributions.png")
    plot_eda_isolation(df_data, df_ggh, df_vbf, plot_dir / "02_eda_isolation_distributions.png")
    plot_cutflow(cf_all, plot_dir / "03_cutflow_efficiency.png")

    m_data_raw = df_data["m_gg_GeV"].to_numpy(dtype=np.float64)
    m_data_sel = df_data.loc[mask_data, "m_gg_GeV"].to_numpy(dtype=np.float64)
    plot_mass_before_after(m_data_raw, m_data_sel, plot_dir / "04_mass_before_after_selection.png")

    print("[4/6] Fitting MC resolution and real-data diphoton mass spectrum...")
    df_mc_sig = pd.concat([df_ggh, df_vbf], ignore_index=True)
    mask_mc_sig = np.concatenate([mask_ggh, mask_vbf])
    mc_m_sel = df_mc_sig.loc[mask_mc_sig, "m_gg_GeV"].to_numpy(dtype=np.float64)
    mc_w_sel = df_mc_sig.loc[mask_mc_sig, "weight_lumi"].to_numpy(dtype=np.float64)

    mc_res = fit_mc_signal_resolution(mc_m_sel, mc_w_sel, m_min=115.0, m_max=135.0, n_bins=80)
    sigma_mc = mc_res["sigma_mc_gev"]
    mc_in_105_160 = (mc_m_sel >= 105.0) & (mc_m_sel <= 160.0)
    mc_exp_10fb = float(mc_w_sel[mc_in_105_160].sum())
    plot_mc_resolution(mc_res, plot_dir / "05_mc_signal_resolution.png")

    # Background model comparison (baseline window [105, 160] GeV, 1 GeV bins)
    df_models, full_model_fits = sweep_background_models(
        m_data_sel, sigma_mc=sigma_mc, m_min=105.0, m_max=160.0, bin_width=1.0
    )
    df_models.to_csv(out_dir / "fit_models_comparison.csv", index=False)

    baseline_fit = full_model_fits["exp_poly2"]
    plot_sb_fit(baseline_fit, plot_dir / "06_mass_spectrum_sb_fit.png", mc_exp_10fb=mc_exp_10fb)
    plot_background_models(full_model_fits, plot_dir / "07_background_model_comparison.png")

    # Cross-check: also report fixed-mu_MC fit alongside floated-mu baseline
    fixed_mu_fit = fit_spectrum_model(
        m_data_sel,
        model_name="exp_poly2",
        m_min=105.0,
        m_max=160.0,
        bin_width=1.0,
        sigma_fixed=sigma_mc,
        mu_fixed=mc_res["mu_mc_gev"],
    )

    print("[5/6] Running robustness sweeps (windows, binning, cut variations)...")
    df_win = sweep_fit_windows(m_data_sel, sigma_mc=sigma_mc, model_name="exp_poly2")
    df_win.to_csv(out_dir / "fit_window_sweep.csv", index=False)

    df_bin = sweep_binning(m_data_sel, sigma_mc=sigma_mc, model_name="exp_poly2")
    df_bin.to_csv(out_dir / "fit_binning_sweep.csv", index=False)

    df_cuts = sweep_selection_variations(
        df_data, df_mc_sig, sigma_mc=sigma_mc, model_name="exp_poly2"
    )
    df_cuts.to_csv(out_dir / "fit_cut_variations.csv", index=False)

    plot_systematics_summary(df_models, df_win, df_cuts, plot_dir / "08_systematics_summary.png")

    ml_summary = None
    if not args.skip_ml:
        print("[6/6] Running optional Level 3 mass-agnostic sideband ML prototype...")
        ml_summary, ml_arrays = run_level3_sideband_prototype(df_mc_sig, df_data)
        (out_dir / "level3_ml_summary.json").write_text(
            json.dumps(ml_summary, indent=2), encoding="utf-8"
        )
        plot_level3_ml(ml_summary, ml_arrays, plot_dir / "09_level3_ml_roc.png")
    else:
        print("[6/6] Skipping optional Level 3 ML prototype (--skip-ml).")

    master = {
        "runtime_seconds": round(time.time() - t0, 2),
        "mc_resolution": {
            k: v
            for k, v in mc_res.items()
            if k not in {"edges", "centers", "hist", "err", "fit_curve"}
        },
        "mc_expected_signal_10fb_in_105_160": mc_exp_10fb,
        "baseline_fit_exp_poly2_floated_mu": summarize_fit_result(baseline_fit),
        "crosscheck_fit_exp_poly2_fixed_mu_mc": summarize_fit_result(fixed_mu_fit),
        "level3_ml_summary": ml_summary,
    }
    (out_dir / "pipeline_summary.json").write_text(json.dumps(master, indent=2), encoding="utf-8")

    print("\n=== DONE ===")
    print(f"Runtime: {master['runtime_seconds']:.1f} s")
    print(f"MC core resolution: mu = {mc_res['mu_mc_gev']:.2f} GeV, sigma = {mc_res['sigma_mc_gev']:.2f} GeV (FWHM = {mc_res['fwhm_mc_gev']:.2f} GeV)")
    print(f"Expected SM Higgs yield (10 fb^-1, [105,160] GeV, after baseline cuts): {mc_exp_10fb:.1f} events")
    print(f"Baseline S+B fit (exp_poly2, floated mu): mu = {baseline_fit['mu_gev']:.2f} +/- {baseline_fit['mu_err_gev']:.2f} GeV, "
          f"N_S = {baseline_fit['n_sig']:.1f} +/- {baseline_fit['n_sig_err']:.1f}, "
          f"local Z = {baseline_fit['local_significance_sigma']:.2f} sigma (stat. only)")
    print(f"Fixed-mu cross-check (exp_poly2, mu={mc_res['mu_mc_gev']:.2f}): "
          f"N_S = {fixed_mu_fit['n_sig']:.1f} +/- {fixed_mu_fit['n_sig_err']:.1f}, "
          f"local Z = {fixed_mu_fit['local_significance_sigma']:.2f} sigma (stat. only)")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"PIPELINE FAILED: {exc}", file=sys.stderr)
        raise
