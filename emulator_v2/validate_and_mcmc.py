"""
validate_and_mcmc.py
=====================
Comprehensive validation and MCMC diagnostic script for the
Cross-Power Spectrum Emulator v2.

Emulator diagnostics
--------------------
  Point-estimate metrics (per k-bin + overall):
    MSE, RMSE, MAE, R² (coefficient of determination),
    Bias (mean signed error), Relative error (fractional)

  Uncertainty-aware metrics (MC Dropout predictive distribution):
    NLPD  (Negative Log Predictive Density)
    Standardised residuals
    Coverage probability (empirical vs nominal)
    Calibration curve (reliability diagram)

  Robustness metrics:
    5-fold cross-validation → CV-RMSE, CV-R², LOO-LPP approx.
    Training-size stability  → test RMSE at 20/40/60/80/100 % data
    Inter-run stability      → prediction std across MC Dropout samples

MCMC diagnostics (N_MCMC_CASES test cases)
-------------------------------------------
    ESS (Effective Sample Size) per parameter
    Integrated autocorrelation time τ
    Parameter recovery bias (truth vs posterior median)
    Posterior coverage (68/95 % CI contains truth?)
    Trace plots, corner plots

Usage
-----
    conda activate cii_emu
    cd emulator_v2
    python validate_and_mcmc.py [--skip-cv] [--skip-stability] [--skip-mcmc]

All outputs are saved in:
    results/  (CSV, npy, text)
    figures/  (PDF plots)
"""

import os, sys, time, argparse, warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

import tensorflow as tf
from tensorflow import keras

import scipy.stats as st
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

import emcee
import corner

# import helpers from same package
sys.path.insert(0, os.path.dirname(__file__))
from train_v2 import (
    load_data, ArcSinhTransform, build_model,
    SEED, TEST_FRAC, VAL_FRAC,
)

# ─── Global configuration ────────────────────────────────────────────────────
MODEL_PATH  = "cross_model_v2_best.h5"
SCALE_PATH  = "arcsinh_scale.npy"
PMEAN_PATH  = "param_scaler_mean.npy"
PSTD_PATH   = "param_scaler_std.npy"

RES_DIR = "results"
FIG_DIR = "figures"

# MC Dropout samples for uncertainty
N_MC = 300

# Cross-validation folds
N_FOLDS = 5
CV_EPOCHS = 150     # lightweight models per fold
CV_PATIENCE = 25

# Training-size stability
STABILITY_FRACS = [0.20, 0.40, 0.60, 0.80, 1.00]
STAB_EPOCHS = 150
STAB_PATIENCE = 25

# MCMC
N_MCMC_CASES = 5
MCMC_NWALKERS = 24
MCMC_NSTEPS   = 3000
MCMC_NBURN    = 600

# Prior bounds (physical units)
PRIOR = dict(mhmin=(0.073, 5.99), nion=(10.0, 200.0), rmfp=(1.12, 40.32))
PARAM_NAMES = [r"$M_{h,\mathrm{min}}$", r"$N_\mathrm{ion}$", r"$R_\mathrm{mfp}$"]
PARAM_KEYS  = ["mhmin", "nion", "rmfp"]

np.random.seed(SEED)
tf.random.set_seed(SEED)


# ══════════════════════════════════════════════════════════════════════════════
#  Helpers
# ══════════════════════════════════════════════════════════════════════════════

def _mkdir(*paths):
    for p in paths:
        os.makedirs(p, exist_ok=True)

def _save_txt(path, text):
    with open(path, "w") as f:
        f.write(text)
    print(f"  Saved: {path}")

def _save_csv(path, df_dict):
    """Save dict of lists as CSV."""
    import csv
    keys = list(df_dict.keys())
    rows = zip(*df_dict.values())
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        w.writerows(rows)
    print(f"  Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════════
#  Data & model loading
# ══════════════════════════════════════════════════════════════════════════════

def load_everything():
    """Load data, fit scalers, split, and load trained model."""
    print("\n[Data]  Loading …")
    params, dpk, k, nbins = load_data()

    param_scaler = StandardScaler()
    params_t     = param_scaler.fit_transform(params)

    X_tr, X_te, y_tr_raw, y_te_raw = train_test_split(
        params_t, dpk, test_size=TEST_FRAC, random_state=SEED)

    asn_tf = ArcSinhTransform().fit(y_tr_raw)

    print(f"  Train: {len(X_tr)}   Test: {len(X_te)}")
    print(f"  k-bins: {k}")

    if not os.path.exists(MODEL_PATH):
        sys.exit(
            f"\n[ERROR] Model not found: {MODEL_PATH}\n"
            "  Run 'python train_v2.py' first, then retry.\n")

    model = keras.models.load_model(MODEL_PATH)
    print(f"  Model loaded from: {MODEL_PATH}")
    print(f"  Total parameters: {model.count_params():,}")

    return (params, params_t, dpk, k, nbins,
            param_scaler, asn_tf,
            X_tr, X_te, y_tr_raw, y_te_raw,
            model)


# ══════════════════════════════════════════════════════════════════════════════
#  MC Dropout predictions
# ══════════════════════════════════════════════════════════════════════════════

def mc_predict(model, X, asn_tf, n_samples=N_MC):
    """Return (mean_dpk, std_dpk) in original space via MC Dropout."""
    X_tf = tf.constant(X, dtype=tf.float32)
    draws = np.array([
        asn_tf.inverse_transform(model(X_tf, training=True).numpy())
        for _ in range(n_samples)
    ])                                    # (n_samples, N, 5)
    return draws.mean(axis=0), draws.std(axis=0)


# ══════════════════════════════════════════════════════════════════════════════
#  Emulator point-estimate metrics
# ══════════════════════════════════════════════════════════════════════════════

def compute_point_metrics(y_true, y_pred, k):
    """MSE, RMSE, MAE, R², bias, relative error — per k-bin and overall."""
    N, nk = y_true.shape
    rows = []
    for i in range(nk):
        yt, yp = y_true[:, i], y_pred[:, i]
        mse   = mean_squared_error(yt, yp)
        rmse  = np.sqrt(mse)
        mae   = mean_absolute_error(yt, yp)
        r2    = r2_score(yt, yp)
        bias  = np.mean(yp - yt)
        nrmse = rmse / (yt.max() - yt.min())
        mask  = np.abs(yt) > 1.0
        rel   = (np.abs(yp[mask] - yt[mask]) / np.abs(yt[mask])).mean() if mask.any() else np.nan
        rows.append(dict(
            kbin=i, k=k[i],
            mse=mse, rmse=rmse, mae=mae, r2=r2,
            bias=bias, nrmse=nrmse, rel_err=rel,
        ))
    # overall
    mse_all  = mean_squared_error(y_true, y_pred)
    rmse_all = np.sqrt(mse_all)
    mae_all  = mean_absolute_error(y_true, y_pred)
    r2_all   = r2_score(y_true, y_pred)
    bias_all = np.mean(y_pred - y_true)
    mask_all = np.abs(y_true) > 1.0
    rel_all  = (np.abs((y_pred - y_true)[mask_all]) / np.abs(y_true[mask_all])).mean()
    rows.append(dict(
        kbin="ALL", k="—",
        mse=mse_all, rmse=rmse_all, mae=mae_all, r2=r2_all,
        bias=bias_all, nrmse=(rmse_all/(y_true.max()-y_true.min())),
        rel_err=rel_all,
    ))
    return rows


def print_point_metrics(rows):
    hdr = (f"{'kbin':>6} {'k':>8} {'MSE':>12} {'RMSE':>10} "
           f"{'MAE':>10} {'R²':>8} {'Bias':>10} {'NRMSE':>8} {'RelErr':>8}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{str(r['kbin']):>6} {str(r['k']):>8} {r['mse']:>12.4f} "
              f"{r['rmse']:>10.4f} {r['mae']:>10.4f} {r['r2']:>8.4f} "
              f"{r['bias']:>10.4f} {r['nrmse']:>8.4f} {r['rel_err']:>8.4f}")


def save_point_metrics(rows, path):
    keys = ["kbin","k","mse","rmse","mae","r2","bias","nrmse","rel_err"]
    _save_csv(path, {k: [str(r[k]) for r in rows] for k in keys})


# ══════════════════════════════════════════════════════════════════════════════
#  Uncertainty-aware metrics (NLPD, calibration, coverage)
# ══════════════════════════════════════════════════════════════════════════════

def compute_uncertainty_metrics(y_true, mu, sigma, k):
    """NLPD, standardised residuals, coverage probability."""
    sigma_safe = np.clip(sigma, 1e-6, None)

    # NLPD per k-bin and overall
    nlpd_bins = []
    for i in range(y_true.shape[1]):
        nlpd_i = np.mean(
            0.5 * np.log(2 * np.pi * sigma_safe[:, i] ** 2)
            + 0.5 * ((y_true[:, i] - mu[:, i]) / sigma_safe[:, i]) ** 2
        )
        nlpd_bins.append(nlpd_i)
    nlpd_all = np.mean(
        0.5 * np.log(2 * np.pi * sigma_safe ** 2)
        + 0.5 * ((y_true - mu) / sigma_safe) ** 2
    )

    # Standardised residuals
    std_res = (y_true - mu) / sigma_safe         # should be ~N(0,1)

    # Coverage probability at multiple levels
    levels = np.linspace(0.05, 0.95, 19)
    empirical_cov = []
    for α in levels:
        z = st.norm.ppf((1 + α) / 2)
        within = np.abs(y_true - mu) <= z * sigma_safe
        empirical_cov.append(within.mean())
    empirical_cov = np.array(empirical_cov)

    return dict(
        nlpd_bins=nlpd_bins, nlpd_all=float(nlpd_all),
        std_res=std_res, levels=levels, empirical_cov=empirical_cov,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  5-fold cross-validation  (lightweight)
# ══════════════════════════════════════════════════════════════════════════════

def run_cross_validation(X_all, y_all_raw, k):
    """5-fold CV: train a lightweight model per fold, report RMSE and LOO-LPP."""
    print(f"\n[CV]  {N_FOLDS}-fold cross-validation (lightweight models) …")
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    cv_rmse, cv_r2, cv_nlpd = [], [], []

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X_all)):
        Xf_tr, Xf_va = X_all[tr_idx], X_all[val_idx]
        yf_tr_raw, yf_va_raw = y_all_raw[tr_idx], y_all_raw[val_idx]

        asn_f  = ArcSinhTransform().fit(yf_tr_raw)
        yf_tr  = asn_f.transform(yf_tr_raw)
        yf_va  = asn_f.transform(yf_va_raw)

        m = build_model(n_res_blocks=4, n_units=48, dropout_rate=0.05, lr=5e-4)
        m.fit(Xf_tr, yf_tr,
              validation_split=0.15,
              epochs=CV_EPOCHS, batch_size=64,
              callbacks=[
                  keras.callbacks.EarlyStopping(
                      monitor="val_loss", patience=CV_PATIENCE,
                      restore_best_weights=True),
              ], verbose=0, shuffle=True)

        yf_pred_t = m.predict(Xf_va, verbose=0)
        yf_pred   = asn_f.inverse_transform(yf_pred_t)

        rmse_f = np.sqrt(mean_squared_error(yf_va_raw, yf_pred))
        r2_f   = r2_score(yf_va_raw, yf_pred)

        # LOO-LPP approx: use residual std as noise
        res_std = (yf_va_raw - yf_pred).std(axis=0) + 1e-6
        nlpd_f  = np.mean(
            0.5 * np.log(2 * np.pi * res_std[None, :] ** 2)
            + 0.5 * ((yf_va_raw - yf_pred) / res_std[None, :]) ** 2
        )

        cv_rmse.append(rmse_f)
        cv_r2.append(r2_f)
        cv_nlpd.append(float(nlpd_f))
        print(f"  Fold {fold+1}/{N_FOLDS}: RMSE={rmse_f:.4f}  R²={r2_f:.4f}  NLPD={nlpd_f:.4f}")

    res = dict(
        cv_rmse=cv_rmse, cv_r2=cv_r2, cv_nlpd=cv_nlpd,
        mean_rmse=np.mean(cv_rmse), std_rmse=np.std(cv_rmse),
        mean_r2=np.mean(cv_r2),     std_r2=np.std(cv_r2),
        loo_lpp=-np.mean(cv_nlpd),  # LOO-LPP = -mean(NLPD)
    )
    print(f"  CV summary: RMSE = {res['mean_rmse']:.4f} ± {res['std_rmse']:.4f}")
    print(f"              R²   = {res['mean_r2']:.4f} ± {res['std_r2']:.4f}")
    print(f"              LOO-LPP ≈ {res['loo_lpp']:.4f}")
    return res


# ══════════════════════════════════════════════════════════════════════════════
#  Training-size stability
# ══════════════════════════════════════════════════════════════════════════════

def run_stability(X_tr, y_tr_raw, X_te, y_te_raw):
    """Train lightweight models with increasing data fractions, report test RMSE."""
    print(f"\n[Stability]  Training-size stability analysis …")
    rmse_list, r2_list = [], []

    for frac in STABILITY_FRACS:
        n = max(int(len(X_tr) * frac), 50)
        idx = np.random.choice(len(X_tr), n, replace=False)
        Xs, ys_raw = X_tr[idx], y_tr_raw[idx]

        asn_s = ArcSinhTransform().fit(ys_raw)
        ys    = asn_s.transform(ys_raw)

        m = build_model(n_res_blocks=4, n_units=48, dropout_rate=0.05, lr=5e-4)
        m.fit(Xs, ys,
              validation_split=0.15,
              epochs=STAB_EPOCHS, batch_size=64,
              callbacks=[
                  keras.callbacks.EarlyStopping(
                      monitor="val_loss", patience=STAB_PATIENCE,
                      restore_best_weights=True),
              ], verbose=0, shuffle=True)

        y_pred_t = m.predict(X_te, verbose=0)
        y_pred   = asn_s.inverse_transform(y_pred_t)
        rmse_s   = np.sqrt(mean_squared_error(y_te_raw, y_pred))
        r2_s     = r2_score(y_te_raw, y_pred)
        rmse_list.append(rmse_s)
        r2_list.append(r2_s)
        print(f"  {int(100*frac):>3}% data ({n:>5} samples): RMSE={rmse_s:.4f}  R²={r2_s:.4f}")

    return dict(fracs=STABILITY_FRACS, rmse=rmse_list, r2=r2_list)


# ══════════════════════════════════════════════════════════════════════════════
#  Sensitivity analysis (partial derivatives)
# ══════════════════════════════════════════════════════════════════════════════

def compute_sensitivity(model, asn_tf, param_scaler, X_te, h_frac=0.01):
    """Finite-difference sensitivity: ∂dpk_k / ∂θ_j  (averaged over test set)."""
    N, nd = X_te.shape
    nk = 5
    S = np.zeros((nd, nk))   # S[j, k] = mean |∂Δ²_k / ∂θ_j|

    def pred_raw(X):
        return asn_tf.inverse_transform(model.predict(X, verbose=0))

    y_c = pred_raw(X_te)
    for j in range(nd):
        Xp, Xm = X_te.copy(), X_te.copy()
        h       = max(h_frac * X_te[:, j].std(), 1e-6)
        Xp[:, j] += h
        Xm[:, j] -= h
        dydx = (pred_raw(Xp) - pred_raw(Xm)) / (2 * h)    # (N, nk)
        S[j] = np.mean(np.abs(dydx), axis=0)

    return S


# ══════════════════════════════════════════════════════════════════════════════
#  MCMC
# ══════════════════════════════════════════════════════════════════════════════

def _make_log_likelihood_vectorized(model, asn_tf, param_scaler, obs_dpk, nbins):
    """Return a VECTORIZED log-likelihood for use with emcee vectorize=True.

    Gaussian shot-noise likelihood:
        log L = -0.5 * sum_k  nbins_k * (emu_k - obs_k)^2 / obs_k^2
    Batches all walker positions into a single model call for speed.
    """
    cov     = obs_dpk ** 2 / nbins
    min_cov = 0.01 * np.max(np.abs(obs_dpk)) ** 2
    cov     = np.maximum(cov, min_cov)
    inv_cov = 1.0 / cov
    asn_scale   = asn_tf.scale_
    p_mean      = param_scaler.mean_
    p_std       = param_scaler.scale_

    def log_likelihood_batch(positions):
        """positions: (nwalkers, ndim) in physical units."""
        N   = len(positions)
        out = np.full(N, -np.inf)
        # Check priors
        valid = []
        for i, theta in enumerate(positions):
            mhmin, nion, rmfp = theta
            ok = (PRIOR["mhmin"][0] <= mhmin <= PRIOR["mhmin"][1]
                  and PRIOR["nion"][0]  <= nion  <= PRIOR["nion"][1]
                  and PRIOR["rmfp"][0]  <= rmfp  <= PRIOR["rmfp"][1])
            if ok:
                valid.append(i)
        if not valid:
            return out
        # Batch model call — positions in physical units; scaler was fit on physical units
        ps      = (positions[valid] - p_mean) / p_std
        ps_tf   = tf.constant(ps, dtype=tf.float32)
        pred_t  = model(ps_tf, training=False).numpy()
        pred    = np.sinh(pred_t) * asn_scale          # (n_valid, 5)
        residuals = pred - obs_dpk[None, :]            # (n_valid, 5)
        ll = -0.5 * np.sum(inv_cov[None, :] * residuals ** 2, axis=1)
        for j, i in enumerate(valid):
            out[i] = ll[j]
        return out

    return log_likelihood_batch


def _log_prior(theta):
    mhmin, nion, rmfp = theta
    lo, hi = PRIOR["mhmin"]
    if not (lo <= mhmin <= hi): return -np.inf
    lo, hi = PRIOR["nion"]
    if not (lo <= nion   <= hi): return -np.inf
    lo, hi = PRIOR["rmfp"]
    if not (lo <= rmfp   <= hi): return -np.inf
    return 0.0


def run_mcmc_case(model, asn_tf, param_scaler, obs_dpk, nbins,
                  true_params, case_idx):
    """Run emcee for one test case. Returns (sampler, flat_samples)."""
    ndim = 3
    log_like_batch = _make_log_likelihood_vectorized(
        model, asn_tf, param_scaler, obs_dpk, nbins)

    # Initialise walkers in a ball around the truth
    lo  = np.array([PRIOR[k][0] for k in PARAM_KEYS])
    hi  = np.array([PRIOR[k][1] for k in PARAM_KEYS])
    rng = np.random.default_rng(SEED + case_idx)
    p0  = true_params[None, :] + 0.05 * (hi - lo)[None, :] * rng.standard_normal((MCMC_NWALKERS, ndim))
    p0  = np.clip(p0, lo, hi)

    sampler = emcee.EnsembleSampler(
        MCMC_NWALKERS, ndim, log_like_batch,
        vectorize=True,
    )
    sampler.run_mcmc(p0, MCMC_NSTEPS, progress=False)

    flat = sampler.get_chain(discard=MCMC_NBURN, flat=True)
    return sampler, flat


def mcmc_diagnostics(sampler, flat_samples, true_params, k, case_idx):
    """ESS, tau, bias, coverage for one MCMC run."""
    ndim   = 3
    chain  = sampler.get_chain()                       # (nsteps, nwalkers, ndim)

    # Integrated autocorrelation time
    try:
        tau = sampler.get_autocorr_time(discard=MCMC_NBURN, quiet=True)
    except Exception:
        tau = np.full(ndim, np.nan)

    # ESS
    neff = flat_samples.shape[0]                       # after burn-in
    ess  = neff / (2 * np.maximum(tau, 1.0))           # effective samples

    # Posterior statistics
    med  = np.median(flat_samples, axis=0)
    lo68 = np.percentile(flat_samples, 16, axis=0)
    hi68 = np.percentile(flat_samples, 84, axis=0)
    lo95 = np.percentile(flat_samples, 2.5, axis=0)
    hi95 = np.percentile(flat_samples, 97.5, axis=0)

    bias         = med - true_params
    in_68        = np.logical_and(true_params >= lo68, true_params <= hi68)
    in_95        = np.logical_and(true_params >= lo95, true_params <= hi95)

    print(f"\n  Case {case_idx}  (true params: {true_params})")
    print(f"  {'Param':>10} {'True':>10} {'Median':>10} {'Bias':>10} "
          f"{'τ':>10} {'ESS':>10} {'in68%':>8} {'in95%':>8}")
    for j, name in enumerate(PARAM_KEYS):
        print(f"  {name:>10} {true_params[j]:>10.3f} {med[j]:>10.3f} "
              f"{bias[j]:>10.3f} {tau[j]:>10.1f} {ess[j]:>10.1f} "
              f"{'YES' if in_68[j] else 'NO':>8} {'YES' if in_95[j] else 'NO':>8}")

    return dict(tau=tau, ess=ess, med=med, bias=bias,
                in_68=in_68, in_95=in_95,
                lo68=lo68, hi68=hi68, lo95=lo95, hi95=hi95,
                flat=flat_samples, chain=chain)


# ══════════════════════════════════════════════════════════════════════════════
#  Plots
# ══════════════════════════════════════════════════════════════════════════════

def _colours(n=5):
    return plt.cm.tab10(np.linspace(0, 0.5, n))

KCOLOURS = _colours(5)

def plot_per_kbin_metrics(metric_rows, k, save_path):
    rows_k = [r for r in metric_rows if r["kbin"] != "ALL"]
    labels = [f"k={r['k']:.3f}" for r in rows_k]
    x = np.arange(len(rows_k))
    w = 0.2

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    for ax, key, title, ylabel in zip(
        axes,
        ["rmse", "mae", "r2", "rel_err"],
        ["RMSE", "MAE", "R²", "Relative Error"],
        ["RMSE", "MAE", "R²", "Mean |frac. error|"],
    ):
        vals = [r[key] for r in rows_k]
        bars = ax.bar(x, vals, color=[KCOLOURS[i] for i in range(len(rows_k))])
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
        ax.set_title(title); ax.set_ylabel(ylabel)
        ax.grid(axis="y", ls="dotted", lw=0.4)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    plt.suptitle("Per-k-bin point-estimate metrics (test set)", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=200)
    plt.close(); print(f"  Saved: {save_path}")


def plot_relative_error_cdf(y_true, y_pred, k, save_path, abs_floor=1.0):
    fig, axes = plt.subplots(1, 5, figsize=(22, 4), sharey=True)
    for i, ax in enumerate(axes):
        yt, yp = y_true[:, i], y_pred[:, i]
        mask   = np.abs(yt) > abs_floor
        if mask.sum() < 2:
            ax.text(0.5, 0.5, "insufficient data", ha="center", va="center",
                    transform=ax.transAxes)
            continue
        fe  = np.sort(np.abs(yp[mask] - yt[mask]) / np.abs(yt[mask]))
        cdf = np.arange(1, len(fe) + 1) / len(fe)
        ax.plot(fe, cdf, c=KCOLOURS[i], lw=2)
        ax.axvline(0.10, c="k",    ls="--", lw=1)
        ax.axhline(0.90, c="gray", ls=":",  lw=1)
        ax.set_xlim(0, 1.2); ax.set_title(f"k={k[i]:.3f}")
        ax.set_xlabel("Fractional error")
        ax.grid(ls="dotted", lw=0.4)
        acc10 = np.mean(fe < 0.10) * 100
        ax.text(0.98, 0.05, f"Acc@10%={acc10:.1f}%",
                ha="right", va="bottom", transform=ax.transAxes, fontsize=9)
    axes[0].set_ylabel("CDF")
    plt.suptitle(f"CDF of fractional error per k-bin  (|Δ²| > {abs_floor})", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=200)
    plt.close(); print(f"  Saved: {save_path}")


def plot_standardised_residuals(std_res, k, save_path):
    x_ref = np.linspace(-4, 4, 200)
    fig, axes = plt.subplots(1, 5, figsize=(22, 4), sharey=False)
    for i, ax in enumerate(axes):
        r = std_res[:, i]
        ax.hist(r, bins=50, density=True, color=KCOLOURS[i], alpha=0.7, label="empirical")
        ax.plot(x_ref, st.norm.pdf(x_ref), "k--", lw=1.5, label="N(0,1)")
        ax.set_xlim(-5, 5)
        ax.set_title(f"k={k[i]:.3f}")
        ax.set_xlabel("Standardised residual")
        ax.grid(ls="dotted", lw=0.4)
        ks_stat, ks_p = st.kstest(r, "norm")
        ax.text(0.98, 0.95, f"KS p={ks_p:.3f}",
                ha="right", va="top", transform=ax.transAxes, fontsize=9)
    axes[0].set_ylabel("Density")
    axes[-1].legend()
    plt.suptitle("Standardised residuals (MC Dropout) — should be N(0,1) if calibrated",
                 y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=200)
    plt.close(); print(f"  Saved: {save_path}")


def plot_calibration(levels, empirical_cov, save_path):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Perfect calibration")
    ax.plot(levels, empirical_cov, "bo-", lw=2, ms=5, label="Empirical coverage")
    ax.fill_between(levels, levels, empirical_cov,
                    where=empirical_cov >= levels, alpha=0.2, color="green",
                    label="Over-confident region")
    ax.fill_between(levels, levels, empirical_cov,
                    where=empirical_cov <  levels, alpha=0.2, color="red",
                    label="Under-confident region")
    ax.set_xlabel("Nominal coverage"); ax.set_ylabel("Empirical coverage")
    ax.set_title("Calibration curve (MC Dropout)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(fontsize=9); ax.grid(ls="dotted", lw=0.4)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=200)
    plt.close(); print(f"  Saved: {save_path}")


def plot_stability(stab, save_path):
    pct = [100 * f for f in stab["fracs"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(pct, stab["rmse"], "bo-", lw=2, ms=6)
    axes[0].set_xlabel("Training data (%)"); axes[0].set_ylabel("Test RMSE")
    axes[0].set_title("RMSE vs training size"); axes[0].grid(ls="dotted", lw=0.4)
    axes[1].plot(pct, stab["r2"],   "rs-", lw=2, ms=6)
    axes[1].set_xlabel("Training data (%)"); axes[1].set_ylabel("Test R²")
    axes[1].set_title("R² vs training size");   axes[1].grid(ls="dotted", lw=0.4)
    plt.suptitle("Training-size stability", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=200)
    plt.close(); print(f"  Saved: {save_path}")


def plot_sensitivity(S, k, param_labels, save_path):
    """Heatmap: mean |∂Δ²_k / ∂θ_j|."""
    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(S, aspect="auto", cmap="YlOrRd")
    ax.set_yticks(range(len(param_labels)))
    ax.set_yticklabels(param_labels, fontsize=12)
    ax.set_xticks(range(len(k)))
    ax.set_xticklabels([f"k={ki:.3f}" for ki in k], fontsize=10)
    ax.set_xlabel("k-bin"); ax.set_ylabel("Parameter")
    ax.set_title(r"Sensitivity: mean $|\partial\Delta^2_k / \partial\theta_j|$")
    plt.colorbar(im, ax=ax)
    for j in range(S.shape[0]):
        for i in range(S.shape[1]):
            ax.text(i, j, f"{S[j,i]:.1f}", ha="center", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=200)
    plt.close(); print(f"  Saved: {save_path}")


def plot_mcmc_trace(chain, true_params, case_idx, save_path):
    ndim = chain.shape[2]
    fig, axes = plt.subplots(ndim, 1, figsize=(12, 7), sharex=True)
    for j in range(ndim):
        ax = axes[j]
        ax.plot(chain[:, :, j], alpha=0.3, lw=0.5)
        ax.axhline(true_params[j], c="r", lw=1.5, ls="--", label="Truth")
        ax.axvline(MCMC_NBURN, c="k", lw=1, ls=":", label="Burn-in")
        ax.set_ylabel(PARAM_NAMES[j], fontsize=11)
        ax.grid(ls="dotted", lw=0.3)
    axes[-1].set_xlabel("Step")
    axes[0].legend(fontsize=8, loc="upper right")
    plt.suptitle(f"MCMC trace — case {case_idx}  "
                 f"(truth: {np.round(true_params, 2)})", y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close()


def plot_mcmc_corner(flat_samples, true_params, case_idx, save_path):
    # Build per-column ranges with padding; fall back if no spread
    lo_b = np.array([PRIOR[k][0] for k in PARAM_KEYS])
    hi_b = np.array([PRIOR[k][1] for k in PARAM_KEYS])
    ranges = []
    for j in range(flat_samples.shape[1]):
        lo = max(flat_samples[:, j].min() - 0.1 * (hi_b[j] - lo_b[j]), lo_b[j])
        hi = min(flat_samples[:, j].max() + 0.1 * (hi_b[j] - lo_b[j]), hi_b[j])
        if hi - lo < 1e-6:
            lo, hi = lo_b[j], hi_b[j]
        ranges.append((lo, hi))
    fig = corner.corner(
        flat_samples, labels=PARAM_NAMES,
        truths=true_params, truth_color="r",
        quantiles=[0.16, 0.50, 0.84],
        show_titles=True, title_fmt=".3f",
        smooth=1.0, range=ranges,
    )
    fig.suptitle(f"Corner plot — case {case_idx}", y=1.01)
    plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close()


def plot_parameter_recovery(all_true, all_med, all_lo68, all_hi68, save_path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for j, (ax, name) in enumerate(zip(axes, PARAM_NAMES)):
        ax.errorbar(all_true[:, j], all_med[:, j],
                    yerr=[all_med[:, j] - all_lo68[:, j],
                          all_hi68[:, j] - all_med[:, j]],
                    fmt="o", capsize=4, elinewidth=1.5, c="steelblue")
        lo = min(all_true[:, j].min(), all_med[:, j].min())
        hi = max(all_true[:, j].max(), all_med[:, j].max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.5)
        ax.set_xlabel(f"{name} (truth)"); ax.set_ylabel(f"{name} (recovered)")
        ax.set_title(f"Parameter recovery: {name}")
        ax.grid(ls="dotted", lw=0.4)
    plt.suptitle("MCMC parameter recovery (error bars = 68% CI)", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=200)
    plt.close(); print(f"  Saved: {save_path}")


def plot_ess(all_ess, all_tau, save_path):
    x = np.arange(len(all_ess))
    w = 0.25
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for j, name in enumerate(PARAM_KEYS):
        ess_j = [e[j] for e in all_ess]
        tau_j = [t[j] for t in all_tau]
        axes[0].bar(x + j * w, ess_j, w, label=name, alpha=0.8)
        axes[1].bar(x + j * w, tau_j, w, label=name, alpha=0.8)
    axes[0].set_xticks(x + w); axes[0].set_xticklabels([f"Case {i}" for i in range(len(all_ess))])
    axes[0].set_ylabel("ESS"); axes[0].set_title("Effective Sample Size per parameter")
    axes[0].legend(); axes[0].grid(axis="y", ls="dotted", lw=0.4)
    axes[1].set_xticks(x + w); axes[1].set_xticklabels([f"Case {i}" for i in range(len(all_tau))])
    axes[1].set_ylabel("τ (steps)"); axes[1].set_title("Integrated autocorrelation time")
    axes[1].legend(); axes[1].grid(axis="y", ls="dotted", lw=0.4)
    plt.suptitle("MCMC convergence diagnostics", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=200)
    plt.close(); print(f"  Saved: {save_path}")


def plot_pred_vs_true(y_true, y_pred, k, save_path, n_show=500):
    """Scatter: predicted vs true per k-bin."""
    idx = np.random.choice(len(y_true), min(n_show, len(y_true)), replace=False)
    fig, axes = plt.subplots(1, 5, figsize=(22, 4))
    for i, ax in enumerate(axes):
        yt, yp = y_true[idx, i], y_pred[idx, i]
        ax.scatter(yt, yp, s=5, alpha=0.4, c=KCOLOURS[i])
        lo, hi = min(yt.min(), yp.min()), max(yt.max(), yp.max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.2)
        ax.set_xlabel("Simulation Δ²"); ax.set_ylabel("Emulated Δ²")
        ax.set_title(f"k={k[i]:.3f}")
        r2_i = r2_score(y_true[:, i], y_pred[:, i])
        ax.text(0.05, 0.92, f"R²={r2_i:.4f}", transform=ax.transAxes, fontsize=10)
        ax.grid(ls="dotted", lw=0.3)
    plt.suptitle("Predicted vs true (random test subset)", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=200)
    plt.close(); print(f"  Saved: {save_path}")


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════

def main(args):
    _mkdir(RES_DIR, FIG_DIR)
    t0_total = time.time()

    # ── Load everything ──────────────────────────────────────────────────────
    (params, params_t, dpk, k, nbins,
     param_scaler, asn_tf,
     X_tr, X_te, y_tr_raw, y_te_raw,
     model) = load_everything()

    # ── Point-estimate metrics ────────────────────────────────────────────────
    print("\n" + "="*65)
    print("  EMULATOR VALIDATION — point-estimate metrics")
    print("="*65)

    y_pred_t = model.predict(X_te, verbose=0)
    y_pred   = asn_tf.inverse_transform(y_pred_t)

    metric_rows = compute_point_metrics(y_te_raw, y_pred, k)
    print_point_metrics(metric_rows)
    save_point_metrics(metric_rows, f"{RES_DIR}/point_metrics.csv")
    plot_per_kbin_metrics(metric_rows, k, f"{FIG_DIR}/per_kbin_metrics.pdf")
    plot_relative_error_cdf(y_te_raw, y_pred, k, f"{FIG_DIR}/relative_error_cdf.pdf")
    plot_pred_vs_true(y_te_raw, y_pred, k, f"{FIG_DIR}/pred_vs_true.pdf")

    # ── MC Dropout uncertainty ────────────────────────────────────────────────
    print("\n[MC Dropout]  Computing predictive uncertainty …")
    mu, sigma = mc_predict(model, X_te, asn_tf, n_samples=N_MC)

    unc_metrics = compute_uncertainty_metrics(y_te_raw, mu, sigma, k)

    print(f"  NLPD per k-bin: {[f'{v:.3f}' for v in unc_metrics['nlpd_bins']]}")
    print(f"  NLPD overall  : {unc_metrics['nlpd_all']:.4f}")

    # KS test on standardised residuals
    print("\n  KS test (standardised residuals vs N(0,1)):")
    for i in range(5):
        r  = unc_metrics["std_res"][:, i]
        ks, p = st.kstest(r, "norm")
        print(f"    k-bin {i} (k={k[i]:.3f}): KS={ks:.4f}  p={p:.4f}")

    plot_standardised_residuals(unc_metrics["std_res"], k,
                                f"{FIG_DIR}/standardised_residuals.pdf")
    plot_calibration(unc_metrics["levels"], unc_metrics["empirical_cov"],
                     f"{FIG_DIR}/calibration_curve.pdf")

    np.save(f"{RES_DIR}/nlpd_bins.npy", np.array(unc_metrics["nlpd_bins"]))
    np.save(f"{RES_DIR}/nlpd_all.npy",  np.array(unc_metrics["nlpd_all"]))
    np.save(f"{RES_DIR}/coverage_levels.npy",   unc_metrics["levels"])
    np.save(f"{RES_DIR}/coverage_empirical.npy", unc_metrics["empirical_cov"])

    # ── Sensitivity ───────────────────────────────────────────────────────────
    print("\n[Sensitivity]  Computing ∂Δ²/∂θ …")
    S = compute_sensitivity(model, asn_tf, param_scaler, X_te)
    print(f"  Sensitivity matrix (|∂Δ²/∂θ|):\n{np.round(S, 2)}")
    np.save(f"{RES_DIR}/sensitivity.npy", S)
    plot_sensitivity(S, k, [r"$M_{h,min}$", r"$N_{ion}$", r"$R_{mfp}$"],
                     f"{FIG_DIR}/sensitivity.pdf")

    # ── 5-fold cross-validation ───────────────────────────────────────────────
    cv_res = None
    if not args.skip_cv:
        X_all  = np.vstack([X_tr, X_te])
        y_all  = np.vstack([y_tr_raw, y_te_raw])
        cv_res = run_cross_validation(X_all, y_all, k)
        np.save(f"{RES_DIR}/cv_results.npy", cv_res)

    # ── Training-size stability ───────────────────────────────────────────────
    stab_res = None
    if not args.skip_stability:
        stab_res = run_stability(X_tr, y_tr_raw, X_te, y_te_raw)
        np.save(f"{RES_DIR}/stability.npy", stab_res)
        plot_stability(stab_res, f"{FIG_DIR}/stability.pdf")

    # ── MCMC ─────────────────────────────────────────────────────────────────
    if not args.skip_mcmc:
        print("\n" + "="*65)
        print("  MCMC VALIDATION — parameter recovery")
        print("="*65)

        # Choose N_MCMC_CASES from the test set (well-separated in parameter space)
        # params are already in physical units after inverse_transform:
        #   mhmin in [0.073, 5.99],  nion in [10,200],  rmfp in [1.12,40.32]
        params_te_phys = param_scaler.inverse_transform(X_te).copy()

        # Spread the cases across parameter space
        from sklearn.preprocessing import normalize
        idx_grid = np.round(np.linspace(0, len(X_te)-1, N_MCMC_CASES)).astype(int)
        idx_grid = np.unique(idx_grid)[:N_MCMC_CASES]

        all_diag, all_true_phys = [], []
        all_ess, all_tau = [], []

        for ci, idx in enumerate(idx_grid):
            true_phys = params_te_phys[idx]          # [Mhmin_raw, Nion, Rmfp]
            obs_dpk   = y_te_raw[idx]                # ground-truth Δ² from simulation

            print(f"\n── MCMC case {ci}  (index {idx}) ──────────────────")
            print(f"  True params: Mhmin={true_phys[0]:.3f}  "
                  f"Nion={true_phys[1]:.2f}  Rmfp={true_phys[2]:.2f}")
            print(f"  Observed dpk: {np.round(obs_dpk, 2)}")
            print(f"  Running emcee: {MCMC_NWALKERS} walkers × {MCMC_NSTEPS} steps …")

            t_mcmc = time.time()
            sampler, flat = run_mcmc_case(
                model, asn_tf, param_scaler, obs_dpk, nbins, true_phys, ci)
            elapsed_mcmc = time.time() - t_mcmc
            print(f"  MCMC time: {elapsed_mcmc:.1f} s")

            diag = mcmc_diagnostics(sampler, flat, true_phys, k, ci)
            all_diag.append(diag)
            all_true_phys.append(true_phys)
            all_ess.append(diag["ess"])
            all_tau.append(diag["tau"])

            # Save chain
            np.save(f"{RES_DIR}/mcmc_case{ci}_chain.npy", diag["chain"])
            np.save(f"{RES_DIR}/mcmc_case{ci}_flat.npy",  diag["flat"])
            np.save(f"{RES_DIR}/mcmc_case{ci}_truth.npy", true_phys)

            # Plots
            plot_mcmc_trace(diag["chain"], true_phys, ci,
                            f"{FIG_DIR}/mcmc_trace_case{ci}.pdf")
            plot_mcmc_corner(diag["flat"], true_phys, ci,
                             f"{FIG_DIR}/mcmc_corner_case{ci}.pdf")
            print(f"  τ   = {np.round(diag['tau'], 1)}")
            print(f"  ESS = {np.round(diag['ess'], 1)}")

        # Aggregate MCMC summary
        all_true_arr = np.array(all_true_phys)
        all_med_arr  = np.array([d["med"]  for d in all_diag])
        all_lo68_arr = np.array([d["lo68"] for d in all_diag])
        all_hi68_arr = np.array([d["hi68"] for d in all_diag])

        # Parameter recovery plot
        plot_parameter_recovery(all_true_arr, all_med_arr,
                                all_lo68_arr, all_hi68_arr,
                                f"{FIG_DIR}/parameter_recovery.pdf")

        # ESS / tau summary plot
        plot_ess(all_ess, all_tau, f"{FIG_DIR}/mcmc_ess_tau.pdf")

        # Coverage of posteriors across all test cases
        n68 = sum(d["in_68"].all() for d in all_diag)
        n95 = sum(d["in_95"].all() for d in all_diag)
        print(f"\n  Posterior coverage (all 3 params in CI simultaneously):")
        print(f"    68% CI: {n68}/{len(all_diag)} cases")
        print(f"    95% CI: {n95}/{len(all_diag)} cases")

        # Save summary
        summary_lines = ["MCMC Summary\n" + "="*50 + "\n"]
        for ci, (d, tp) in enumerate(zip(all_diag, all_true_phys)):
            summary_lines.append(
                f"\nCase {ci}  truth={np.round(tp, 3)}\n"
                f"  Median recovered: {np.round(d['med'], 3)}\n"
                f"  Bias            : {np.round(d['bias'], 3)}\n"
                f"  τ (autocorr)    : {np.round(d['tau'], 1)}\n"
                f"  ESS             : {np.round(d['ess'], 1)}\n"
                f"  In 68% CI       : {d['in_68']}\n"
                f"  In 95% CI       : {d['in_95']}\n"
            )
        summary_text = "".join(summary_lines)
        print("\n" + summary_text)
        _save_txt(f"{RES_DIR}/mcmc_summary.txt", summary_text)

    # ── Full summary ─────────────────────────────────────────────────────────
    summary = []
    summary.append("\n" + "="*65)
    summary.append("  COMPLETE VALIDATION SUMMARY")
    summary.append("="*65)
    summary.append("\n--- Point-estimate metrics (test set) ---")
    for r in metric_rows:
        summary.append(
            f"  k-bin {r['kbin']:>4}  MSE={r['mse']:>10.4f}  RMSE={r['rmse']:>8.4f}  "
            f"MAE={r['mae']:>8.4f}  R²={r['r2']:>8.4f}  Bias={r['bias']:>8.4f}  "
            f"RelErr={r['rel_err']:>8.4f}")

    summary.append("\n--- Uncertainty metrics (MC Dropout) ---")
    summary.append(f"  NLPD overall : {unc_metrics['nlpd_all']:.4f}")
    for i in range(5):
        summary.append(f"  NLPD k-bin {i} : {unc_metrics['nlpd_bins'][i]:.4f}")

    if cv_res is not None:
        summary.append("\n--- 5-fold cross-validation ---")
        summary.append(f"  CV-RMSE : {cv_res['mean_rmse']:.4f} ± {cv_res['std_rmse']:.4f}")
        summary.append(f"  CV-R²   : {cv_res['mean_r2']:.4f} ± {cv_res['std_r2']:.4f}")
        summary.append(f"  LOO-LPP : {cv_res['loo_lpp']:.4f}")

    if stab_res is not None:
        summary.append("\n--- Training-size stability ---")
        for f, r, q in zip(stab_res["fracs"], stab_res["rmse"], stab_res["r2"]):
            summary.append(f"  {int(100*f):>3}% data: RMSE={r:.4f}  R²={q:.4f}")

    elapsed_total = time.time() - t0_total
    summary.append(f"\nTotal runtime: {time.strftime('%H:%M:%S', time.gmtime(elapsed_total))}")
    summary_str = "\n".join(summary)
    print(summary_str)
    _save_txt(f"{RES_DIR}/full_summary.txt", summary_str)
    print(f"\n[Done]  Results in {RES_DIR}/  |  Figures in {FIG_DIR}/")


# ══════════════════════════════════════════════════════════════════════════════
#  Entry point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Emulator validation + MCMC")
    parser.add_argument("--skip-cv",        action="store_true",
                        help="Skip 5-fold cross-validation (saves ~5 min)")
    parser.add_argument("--skip-stability", action="store_true",
                        help="Skip training-size stability analysis (saves ~5 min)")
    parser.add_argument("--skip-mcmc",      action="store_true",
                        help="Skip MCMC (saves ~5 min)")
    args = parser.parse_args()
    main(args)
