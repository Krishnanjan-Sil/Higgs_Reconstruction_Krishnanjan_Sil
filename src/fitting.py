"""Binned Poisson maximum-likelihood fitting for H -> gamma gamma mass spectra.

Implements:
  - MC detector-resolution Gaussian fit (determines sigma_MC from simulation)
  - Four smooth background models on [m_min, m_max]:
      1. exp_poly1  : A * exp(c1 * t)
      2. exp_poly2  : A * exp(c1 * t + c2 * t^2)
      3. power_law  : A * (m / m_ref)^(-alpha)
      4. bernstein3 : sum_{k=0..3} c_k * B_{k,3}(u), u in [0, 1]
  - Background-only (B) vs Signal+Background (S+B) binned Poisson NLL fits
    (Baker-Cousins deviance), Hessian uncertainties, chi2/ndof, AIC, and
    asymptotic local significance Z = sqrt(2 * (NLL_B - NLL_SB)).

Scientific guardrails:
  - Real-data S+B fits can float mu freely within a wide search band
    (e.g. [115, 135] GeV) so the data determine the peak position.
  - Significance Z is explicitly labelled as LOCAL, statistics-only
    (ignoring background-model and experimental systematic uncertainties).
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import optimize, stats


def _poisson_deviance(n_obs: np.ndarray, mu_exp: np.ndarray) -> float:
    """Baker-Cousins binned Poisson deviance = 2 * sum[mu - n + n*ln(n/mu)]."""
    if np.any(mu_exp <= 0.0) or not np.all(np.isfinite(mu_exp)):
        return 1e30
    pos = n_obs > 0
    term = mu_exp - n_obs
    term[pos] += n_obs[pos] * np.log(n_obs[pos] / mu_exp[pos])
    val = 2.0 * float(np.sum(term))
    return val if np.isfinite(val) else 1e30


def _gaussian_bin_yield(
    centers: np.ndarray, bin_width: float, n_sig: float, mu: float, sigma: float
) -> np.ndarray:
    """Gaussian signal expected counts per bin (integrated via normal CDF)."""
    lo = centers - 0.5 * bin_width
    hi = centers + 0.5 * bin_width
    cdf_diff = stats.norm.cdf(hi, loc=mu, scale=sigma) - stats.norm.cdf(
        lo, loc=mu, scale=sigma
    )
    return n_sig * cdf_diff


def _bernstein_basis(u: np.ndarray, deg: int) -> np.ndarray:
    """Evaluate Bernstein basis polynomials B_{k,deg}(u) for k=0..deg."""
    cols = []
    for k in range(deg + 1):
        coeff = math.comb(deg, k)
        cols.append(coeff * (u ** k) * ((1.0 - u) ** (deg - k)))
    return np.vstack(cols)  # shape: (deg+1, n_bins)


def eval_background(
    model_name: str,
    params: np.ndarray,
    centers: np.ndarray,
    m_min: float,
    m_max: float,
) -> np.ndarray:
    """Evaluate smooth background expected counts per bin."""
    span = m_max - m_min
    t = (centers - 0.5 * (m_min + m_max)) / (0.5 * span)  # [-1, 1]
    u = (centers - m_min) / span  # [0, 1]

    if model_name == "exp_poly1":
        amp, c1 = params
        return np.exp(np.clip(amp + c1 * t, -50.0, 50.0))
    if model_name == "exp_poly2":
        amp, c1, c2 = params
        return np.exp(np.clip(amp + c1 * t + c2 * (t ** 2), -50.0, 50.0))
    if model_name == "power_law":
        amp, alpha = params
        m_ref = 0.5 * (m_min + m_max)
        return np.exp(np.clip(amp, -50.0, 50.0)) * np.power(centers / m_ref, -alpha)
    if model_name == "bernstein3":
        basis = _bernstein_basis(u, 3)
        return np.dot(params, basis)
    raise ValueError(f"Unknown background model: {model_name}")


def _initial_bkg_params(
    model_name: str, n_obs: np.ndarray, centers: np.ndarray, m_min: float, m_max: float
) -> Tuple[np.ndarray, List[Tuple[Optional[float], Optional[float]]]]:
    """Reasonable data-scale initial guesses and parameter bounds."""
    mean_y = max(float(np.mean(n_obs)), 1.0)
    log_y = np.log(mean_y)
    if model_name == "exp_poly1":
        return np.array([log_y, -1.0]), [(-20.0, 30.0), (-20.0, 20.0)]
    if model_name == "exp_poly2":
        return np.array([log_y, -1.0, 0.1]), [(-20.0, 30.0), (-20.0, 20.0), (-15.0, 15.0)]
    if model_name == "power_law":
        return np.array([log_y, 3.0]), [(-20.0, 30.0), (-10.0, 25.0)]
    if model_name == "bernstein3":
        # Non-negative Bernstein coefficients approximate decreasing spectrum smoothly
        init = np.array([1.6, 1.1, 0.75, 0.5]) * mean_y
        return init, [(0.0, 1e9)] * 4
    raise ValueError(f"Unknown background model: {model_name}")


def _numerical_hessian_errors(
    obj: Callable[[np.ndarray], float], theta: np.ndarray, scale: float = 1e-4
) -> Tuple[np.ndarray, bool]:
    """Estimate 1-sigma parameter errors from numerical Hessian of deviance (2*NLL).

    Since deviance = 2 * NLL, the covariance matrix is Cov = 2 * H^{-1}.
    """
    k = len(theta)
    H = np.zeros((k, k), dtype=np.float64)
    f0 = obj(theta)
    steps = np.maximum(np.abs(theta) * scale, scale)

    for i in range(k):
        ei = np.zeros(k)
        ei[i] = steps[i]
        fp = obj(theta + ei)
        fm = obj(theta - ei)
        H[i, i] = (fp - 2.0 * f0 + fm) / (steps[i] ** 2)
        for j in range(i + 1, k):
            ej = np.zeros(k)
            ej[j] = steps[j]
            fpp = obj(theta + ei + ej)
            fpm = obj(theta + ei - ej)
            fmp = obj(theta - ei + ej)
            fmm = obj(theta - ei - ej)
            val = (fpp - fpm - fmp + fmm) / (4.0 * steps[i] * steps[j])
            H[i, j] = val
            H[j, i] = val

    try:
        cov = 2.0 * np.linalg.inv(H)
        diag = np.diag(cov)
        if np.all(np.isfinite(diag)) and np.all(diag >= 0.0):
            return np.sqrt(diag), True
    except np.linalg.LinAlgError:
        pass
    return np.full(k, np.nan), False


def fit_mc_signal_resolution(
    masses_gev: np.ndarray,
    weights: np.ndarray,
    m_min: float = 115.0,
    m_max: float = 135.0,
    n_bins: int = 80,
) -> Dict:
    """Fit a Gaussian core to weighted simulated Higgs mass distribution."""
    sel = (masses_gev >= m_min) & (masses_gev <= m_max) & np.isfinite(masses_gev)
    m = masses_gev[sel]
    w = weights[sel]
    edges = np.linspace(m_min, m_max, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bw = edges[1] - edges[0]
    hist, _ = np.histogram(m, bins=edges, weights=w)
    hist_w2, _ = np.histogram(m, bins=edges, weights=w ** 2)
    err = np.sqrt(np.maximum(hist_w2, 1e-12))

    # Weighted sample mean & std in core window
    pos = hist > 0
    norm0 = float(np.sum(hist[pos]))
    mu0 = float(np.sum(centers[pos] * hist[pos]) / norm0)
    sig0 = float(
        np.sqrt(np.sum(((centers[pos] - mu0) ** 2) * hist[pos]) / norm0)
    )

    def model(x: np.ndarray, amp: float, mu: float, sigma: float) -> np.ndarray:
        return _gaussian_bin_yield(x, bw, amp, mu, sigma)

    # Fit Gaussian to the core [mu0 - 3 GeV, mu0 + 3 GeV] for unbiased core resolution
    core = (centers >= mu0 - 3.0) & (centers <= mu0 + 3.0) & (hist > 0)
    popt, pcov = optimize.curve_fit(
        model,
        centers[core],
        hist[core],
        p0=[norm0 * 0.8, mu0, min(sig0, 2.0)],
        sigma=err[core],
        absolute_sigma=True,
        bounds=([0.0, m_min, 0.2], [norm0 * 5.0, m_max, 8.0]),
        maxfev=20000,
    )
    perr = np.sqrt(np.diag(pcov))
    # Weighted 68% effective half-width (sigma_eff) for non-Gaussian tails
    order = np.argsort(m)
    m_s = m[order]
    w_s = np.maximum(w[order], 0.0)
    cdf = np.cumsum(w_s) / np.sum(w_s)
    q16, q50, q84 = np.interp([0.15865, 0.5, 0.84135], cdf, m_s)
    sigma_eff = 0.5 * (q84 - q16)

    return {
        "n_mc_events_in_window": int(len(m)),
        "weighted_yield_in_window": float(np.sum(w)),
        "gauss_yield_core": float(popt[0]),
        "mu_mc_gev": float(popt[1]),
        "mu_mc_err_gev": float(perr[1]),
        "sigma_mc_gev": float(popt[2]),
        "sigma_mc_err_gev": float(perr[2]),
        "fwhm_mc_gev": float(2.35482 * popt[2]),
        "sigma_eff_68_gev": float(sigma_eff),
        "median_mc_gev": float(q50),
        "edges": edges,
        "centers": centers,
        "hist": hist,
        "err": err,
        "fit_curve": model(centers, *popt),
    }


def fit_spectrum_model(
    masses_gev: np.ndarray,
    model_name: str = "exp_poly2",
    m_min: float = 105.0,
    m_max: float = 160.0,
    bin_width: float = 1.0,
    sigma_fixed: float = 1.7,
    mu_fixed: Optional[float] = None,
    mu_bounds: Tuple[float, float] = (115.0, 135.0),
) -> Dict:
    """Fit B-only and S+B hypotheses to the real-data diphoton mass spectrum.

    If `mu_fixed` is None (default), the signal mass mu is floated freely inside
    `mu_bounds` so the analysis does not hard-code 125 GeV.
    """
    n_bins = int(round((m_max - m_min) / bin_width))
    edges = np.linspace(m_min, m_max, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bw = edges[1] - edges[0]

    sel = (masses_gev >= m_min) & (masses_gev <= m_max) & np.isfinite(masses_gev)
    n_obs, _ = np.histogram(masses_gev[sel], bins=edges)
    n_obs_f = n_obs.astype(np.float64)

    p0_b, bounds_b = _initial_bkg_params(model_name, n_obs_f, centers, m_min, m_max)

    def dev_b(theta: np.ndarray) -> float:
        mu_exp = eval_background(model_name, theta, centers, m_min, m_max)
        return _poisson_deviance(n_obs_f, mu_exp)

    res_b = optimize.minimize(
        dev_b, p0_b, method="L-BFGS-B", bounds=bounds_b, options={"ftol": 1e-13}
    )
    # Polish with Nelder-Mead if helpful for flat directions
    mu_b = eval_background(model_name, res_b.x, centers, m_min, m_max)
    dev_b_val = float(res_b.fun)
    ndof_b = n_bins - len(res_b.x)
    chi2_b = float(np.sum(((n_obs_f - mu_b) ** 2) / np.maximum(mu_b, 1e-9)))
    pval_b = float(1.0 - stats.chi2.cdf(chi2_b, df=max(ndof_b, 1)))
    aic_b = dev_b_val + 2.0 * len(res_b.x)

    # ---- Signal + Background fit ----
    n_sig_max = max(float(np.sum(n_obs_f)) * 0.25, 100.0)
    if mu_fixed is not None:
        # Parameters: [bkg_params..., N_sig]
        def dev_sb_fixed(theta: np.ndarray) -> float:
            bkg = eval_background(model_name, theta[:-1], centers, m_min, m_max)
            sig = _gaussian_bin_yield(centers, bw, theta[-1], mu_fixed, sigma_fixed)
            return _poisson_deviance(n_obs_f, bkg + sig)

        best_sb = None
        for n0 in [0.0, 200.0, 600.0]:
            p0 = np.concatenate([res_b.x, [n0]])
            bounds = bounds_b + [(-n_sig_max * 0.2, n_sig_max)]
            r = optimize.minimize(
                dev_sb_fixed, p0, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-13}
            )
            if best_sb is None or r.fun < best_sb.fun:
                best_sb = r
        theta_sb = best_sb.x
        errs_sb, hess_ok = _numerical_hessian_errors(dev_sb_fixed, theta_sb)
        bkg_sb = eval_background(model_name, theta_sb[:-1], centers, m_min, m_max)
        sig_sb = _gaussian_bin_yield(centers, bw, theta_sb[-1], mu_fixed, sigma_fixed)
        mu_hat = float(mu_fixed)
        mu_hat_err = 0.0
        n_sig_hat = float(theta_sb[-1])
        n_sig_err = float(errs_sb[-1])
        k_sb = len(theta_sb)
        dev_sb_val = float(best_sb.fun)
    else:
        # Parameters: [bkg_params..., N_sig, mu]
        def dev_sb_float(theta: np.ndarray) -> float:
            bkg = eval_background(model_name, theta[:-2], centers, m_min, m_max)
            sig = _gaussian_bin_yield(centers, bw, theta[-2], theta[-1], sigma_fixed)
            return _poisson_deviance(n_obs_f, bkg + sig)

        # Multi-start scan over mu so we never bias toward 125 GeV
        best_sb = None
        scan_mus = np.linspace(mu_bounds[0] + 1.0, mu_bounds[1] - 1.0, 9)
        for m0 in scan_mus:
            p0 = np.concatenate([res_b.x, [300.0, float(m0)]])
            bounds = bounds_b + [(0.0, n_sig_max), mu_bounds]
            r = optimize.minimize(
                dev_sb_float, p0, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-13}
            )
            if best_sb is None or r.fun < best_sb.fun:
                best_sb = r
        theta_sb = best_sb.x
        errs_sb, hess_ok = _numerical_hessian_errors(dev_sb_float, theta_sb)
        bkg_sb = eval_background(model_name, theta_sb[:-2], centers, m_min, m_max)
        sig_sb = _gaussian_bin_yield(centers, bw, theta_sb[-2], theta_sb[-1], sigma_fixed)
        n_sig_hat = float(theta_sb[-2])
        n_sig_err = float(errs_sb[-2])
        mu_hat = float(theta_sb[-1])
        mu_hat_err = float(errs_sb[-1])
        k_sb = len(theta_sb)
        dev_sb_val = float(best_sb.fun)

    tot_sb = bkg_sb + sig_sb
    delta_dev = max(0.0, dev_b_val - dev_sb_val)
    local_sig_z = math.sqrt(delta_dev)
    ndof_sb = n_bins - k_sb
    chi2_sb = float(np.sum(((n_obs_f - tot_sb) ** 2) / np.maximum(tot_sb, 1e-9)))
    pval_sb = float(1.0 - stats.chi2.cdf(chi2_sb, df=max(ndof_sb, 1)))
    aic_sb = dev_sb_val + 2.0 * k_sb

    return {
        "model": model_name,
        "m_min": float(m_min),
        "m_max": float(m_max),
        "bin_width": float(bw),
        "n_bins": int(n_bins),
        "n_events_in_window": int(np.sum(n_obs)),
        "sigma_fixed_gev": float(sigma_fixed),
        "mu_fixed": mu_fixed is not None,
        "n_sig": n_sig_hat,
        "n_sig_err": n_sig_err,
        "mu_gev": mu_hat,
        "mu_err_gev": mu_hat_err,
        "deviance_b": dev_b_val,
        "deviance_sb": dev_sb_val,
        "delta_deviance": delta_dev,
        "local_significance_sigma": local_sig_z,
        "chi2_b": chi2_b,
        "ndof_b": int(ndof_b),
        "chi2_per_ndof_b": chi2_b / max(ndof_b, 1),
        "pval_b": pval_b,
        "aic_b": aic_b,
        "chi2_sb": chi2_sb,
        "ndof_sb": int(ndof_sb),
        "chi2_per_ndof_sb": chi2_sb / max(ndof_sb, 1),
        "pval_sb": pval_sb,
        "aic_sb": aic_sb,
        "hessian_ok": bool(hess_ok),
        "edges": edges,
        "centers": centers,
        "n_obs": n_obs_f,
        "bkg_only_curve": mu_b,
        "sb_bkg_curve": bkg_sb,
        "sb_sig_curve": sig_sb,
        "sb_tot_curve": tot_sb,
        "params_b": res_b.x.tolist(),
        "params_sb": theta_sb.tolist(),
    }


def summarize_fit_result(res: Dict) -> Dict:
    """Return a flat JSON/CSV-friendly summary dictionary (dropping large arrays)."""
    drop_keys = {
        "edges",
        "centers",
        "n_obs",
        "bkg_only_curve",
        "sb_bkg_curve",
        "sb_sig_curve",
        "sb_tot_curve",
        "params_b",
        "params_sb",
    }
    return {k: v for k, v in res.items() if k not in drop_keys}
