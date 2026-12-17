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
import matplotlib.ticker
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
import mnras_style
from mnras_style import COL_W, TXT_W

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
N_MCMC_CASES  = 50          # cases 0-4: the original five; 5-49: random test sims
MCMC_NWALKERS = 24
MCMC_NSTEPS   = 10000       # walkers start from the prior, so burn-in is long
MCMC_NBURN    = 3000
MCMC_LONG_SETTINGS = (60000, 10000)                      # (nsteps, nburn) of a long chain
MCMC_LONG     = {1: MCMC_LONG_SETTINGS, 3: MCMC_LONG_SETTINGS}  # always long
MCMC_MIN_NTAU = 50          # a shorter chain (in units of max tau) is rerun long
MCMC_SEED     = SEED        # per-case seed = MCMC_SEED + case (+1000*offset)
MCMC_THIN     = 10          # thinning of the chains saved to disk
MCMC_DATA_FLOOR = 0.1       # sigma_data floor, fraction of max|d| (Eq. sigma_tot)
MCMC_DIR      = "results/mcmc_v3"
# raw Mhmin values whose training rows do not match their stored spectra
# (amplitude_check/REPORT.md); cases there are flagged in the summary
MCMC_FLAGGED_RAW_MHMIN = [10.0, 93.16, 134.74]

# Prior bounds (physical units)
PRIOR = dict(mhmin=(0.073, 5.99), nion=(10.0, 200.0), rmfp=(1.12, 40.32))
PARAM_NAMES = [r"$M_{h,\mathrm{min}}$", r"$N_\mathrm{ion}$", r"$R_\mathrm{mfp}$"]
PARAM_KEYS  = ["mhmin", "nion", "rmfp"]
PRIOR_LO = np.array([PRIOR[k][0] for k in PARAM_KEYS])
PRIOR_HI = np.array([PRIOR[k][1] for k in PARAM_KEYS])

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

def make_emulator(model, asn_tf):
    """Deterministic emulator: scaled params (n, 3) -> Δ²_× (n, 5)."""
    f = tf.function(lambda x: model(x, training=False),
                    input_signature=[tf.TensorSpec([None, 3], tf.float32)])
    scale = asn_tf.scale_

    def predict(X_scaled):
        return np.sinh(f(tf.constant(X_scaled, dtype=tf.float32)).numpy()) * scale
    return predict


def select_mcmc_cases(n_test, n_cases=N_MCMC_CASES, seed=MCMC_SEED):
    """Test-set indices of the MCMC cases.

    Cases 0-4 are the five original, evenly spaced test indices, so their
    numbering matches earlier versions of the paper.  The remaining
    n_cases - 5 are drawn at random (seeded) from the rest of the test set.
    """
    orig  = np.unique(np.round(np.linspace(0, n_test - 1, 5)).astype(int))
    rest  = np.setdiff1d(np.arange(n_test), orig)
    extra = np.random.default_rng(seed).choice(rest, n_cases - len(orig),
                                               replace=False)
    return np.concatenate([orig, np.sort(extra)])


def emulator_covariance(predict, X_scaled, y_raw):
    """5x5 covariance (and mean) of emulator residuals, pred - true."""
    r = predict(X_scaled) - y_raw
    return np.cov(r.T), r.mean(axis=0)


def data_sigma(obs_dpk, nbins, floor=MCMC_DATA_FLOOR):
    """Per-bin mock-data error, Eq. (sigma_tot) of the paper:
    max(|d_i| / sqrt(N_i), floor * max_j |d_j|)."""
    return np.maximum(np.abs(obs_dpk) / np.sqrt(nbins),
                      floor * np.max(np.abs(obs_dpk)))


def _make_log_likelihood_vectorized(predict, param_scaler, obs_dpk,
                                    sigma_data, cov_emu=None):
    """Vectorised Gaussian log-likelihood (+ flat prior) for emcee.

        ln L = -1/2 r^T C^{-1} r,   r = emu(theta) - d,
        C    = diag(sigma_data^2) + C_emu

    C_emu is the covariance of the emulator's residuals on held-out
    simulations; it does not depend on theta, so ln det C is a constant and
    is dropped.  cov_emu=None reproduces the old, data-only likelihood.
    """
    C = np.diag(sigma_data ** 2)
    if cov_emu is not None:
        C = C + cov_emu
    Cinv = np.linalg.inv(C)
    lo, hi = PRIOR_LO, PRIOR_HI
    p_mean, p_std = param_scaler.mean_, param_scaler.scale_

    def log_prob(positions):
        out = np.full(len(positions), -np.inf)
        ok  = np.all((positions >= lo) & (positions <= hi), axis=1)
        if ok.any():
            r = predict((positions[ok] - p_mean) / p_std) - obs_dpk
            out[ok] = -0.5 * np.einsum("ni,ij,nj->n", r, Cinv, r)
        return out

    return log_prob


def _log_prior(theta):
    theta = np.asarray(theta)
    return 0.0 if np.all((theta >= PRIOR_LO) & (theta <= PRIOR_HI)) else -np.inf


def run_mcmc_case(log_prob, nsteps, seed, nwalkers=MCMC_NWALKERS):
    """Run emcee from the prior, fully seeded. Returns the sampler.

    Walkers start uniformly over the prior box, not near the truth.  Both
    the starting positions and emcee's own proposals are seeded, so a run
    is reproducible.
    """
    ndim = 3
    rng  = np.random.default_rng(seed)
    p0   = PRIOR_LO + (PRIOR_HI - PRIOR_LO) * rng.random((nwalkers, ndim))
    sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob, vectorize=True)
    sampler.random_state = np.random.RandomState(seed).get_state()
    sampler.run_mcmc(p0, nsteps, progress=False)
    return sampler


def mcmc_case_settings(ci):
    """(nsteps, nburn) for case ci: longer chains for the hard cases."""
    return MCMC_LONG.get(ci, (MCMC_NSTEPS, MCMC_NBURN))


def posterior_stats(flat, truth):
    """Medians, central credible intervals and coverage flags."""
    q = np.percentile(flat, [2.5, 16, 50, 84, 97.5], axis=0)
    lo95, lo68, med, hi68, hi95 = q
    in68 = (truth >= lo68) & (truth <= hi68)
    in95 = (truth >= lo95) & (truth <= hi95)
    # smallest central credible level that contains the truth, per parameter
    # (0 at the median, 1 outside the sampled range); used for coverage curves
    F = np.array([np.mean(flat[:, j] <= truth[j]) for j in range(flat.shape[1])])
    level = np.abs(2 * F - 1)
    return dict(med=med, lo68=lo68, hi68=hi68, lo95=lo95, hi95=hi95,
                in_68=in68, in_95=in95, cred_level=level, bias=med - truth)


def mcmc_diagnostics(sampler, nburn, truth, case_idx, nwalkers=MCMC_NWALKERS):
    """tau, ESS, acceptance and posterior statistics for one run.

    The statistics are computed from the post-burn-in chain thinned by
    MCMC_THIN, i.e. from exactly the samples saved to disk, so figures and
    tables remade from the saved files reproduce them.
    """
    chain  = sampler.get_chain()                         # (nsteps, nwalkers, ndim)
    nsteps = chain.shape[0]
    tau    = emcee.autocorr.integrated_time(chain[nburn:], quiet=True)
    # ESS = (N_steps - N_burn) N_w / tau  (Eq. ess); emcee's tau is already
    # 1 + 2 sum rho_k, so no further factor of 2.
    ess    = (nsteps - nburn) * nwalkers / np.maximum(tau, 1.0)
    flat   = chain[nburn::MCMC_THIN].reshape(-1, chain.shape[2])
    st     = posterior_stats(flat, truth)
    acc    = float(np.mean(sampler.acceptance_fraction))
    n_tau  = (nsteps - nburn) / np.max(tau)

    print(f"  Case {case_idx}: tau={np.round(tau, 1)}  ESS={np.round(ess)}  "
          f"chain/tau_max={n_tau:.0f}  acc={acc:.2f}  "
          f"in68={st['in_68']}  in95={st['in_95']}")
    return dict(tau=tau, ess=ess, acc=acc, n_tau=n_tau, nsteps=nsteps,
                nburn=nburn, chain=chain, flat=flat, **st)


def save_mcmc_case(path, d, truth, idx, obs, sigma_data, seed, flagged):
    """Thinned chain + diagnostics for one case (float32 chain)."""
    np.savez_compressed(
        path,
        chain_thin=d["chain"][::MCMC_THIN].astype(np.float32),
        thin=MCMC_THIN, nsteps=d["nsteps"], nburn=d["nburn"],
        truth=truth, test_index=idx, obs=obs, sigma_data=sigma_data,
        seed=seed, flagged=flagged,
        tau=d["tau"], ess=d["ess"], acc=d["acc"],
        **{k: d[k] for k in ("med", "lo68", "hi68", "lo95", "hi95",
                             "in_68", "in_95", "cred_level")})


def load_mcmc_case(path):
    """Inverse of save_mcmc_case; adds 'flat' (post-burn-in, thinned)."""
    z = dict(np.load(path))
    burn_t = int(z["nburn"]) // int(z["thin"])
    z["chain"] = z["chain_thin"].astype(float)
    z["flat"]  = z["chain"][burn_t:].reshape(-1, z["chain"].shape[2])
    return z


def run_mcmc_suite(model, asn_tf, param_scaler, params, X_te, y_te_raw, nbins,
                   out_dir=MCMC_DIR, cases=None, use_emu_err=True,
                   seed_offset=0, make_plots=True):
    """Run the MCMC recovery test and save one .npz per case in out_dir.

    cases       : which case numbers to run (default: all N_MCMC_CASES)
    use_emu_err : add the emulator covariance to the likelihood
    seed_offset : added to every case's seed (for seed-robustness checks)
    """
    _mkdir(out_dir)
    predict = make_emulator(model, asn_tf)
    idx_all = select_mcmc_cases(len(X_te))
    cases   = range(len(idx_all)) if cases is None else cases

    # Emulator error from the test simulations that are NOT MCMC cases:
    # held out from training and early stopping, and independent of the mocks.
    keep = np.setdiff1d(np.arange(len(X_te)), idx_all)
    cov_emu, mean_emu = emulator_covariance(predict, X_te[keep], y_te_raw[keep])
    np.savez(f"{out_dir}/setup.npz", test_indices=idx_all, cov_emu=cov_emu,
             mean_emu=mean_emu, n_cov=len(keep), use_emu_err=use_emu_err,
             seed_offset=seed_offset)
    print(f"  Emulator error from {len(keep)} held-out test simulations: "
          f"sigma_emu = {np.round(np.sqrt(np.diag(cov_emu)), 2)}")

    params_te = param_scaler.inverse_transform(X_te)
    raw_mh    = params_te[:, 0] / 0.0073
    flagged_v = np.isin(np.round(raw_mh, 2), MCMC_FLAGGED_RAW_MHMIN)

    for ci in cases:
        idx   = idx_all[ci]
        truth = params_te[idx]
        obs   = y_te_raw[idx]
        sig   = data_sigma(obs, nbins)
        nsteps, nburn = mcmc_case_settings(ci)
        seed  = MCMC_SEED + 1000 * seed_offset + ci
        logp  = _make_log_likelihood_vectorized(
            predict, param_scaler, obs, sig, cov_emu if use_emu_err else None)
        t = time.time()
        sampler = run_mcmc_case(logp, nsteps, seed)
        print(f"\n── case {ci} (test idx {idx}, truth {np.round(truth, 3)}, "
              f"{nsteps} steps, {time.time() - t:.0f} s)")
        d = mcmc_diagnostics(sampler, nburn, truth, ci)
        if d["n_tau"] < MCMC_MIN_NTAU and nsteps < MCMC_LONG_SETTINGS[0]:
            # emcee's criterion: chain > 50 tau.  Rerun this case long, with
            # the same seed (the first nsteps steps are reproduced).
            nsteps, nburn = MCMC_LONG_SETTINGS
            print(f"  chain = {d['n_tau']:.0f} tau_max < {MCMC_MIN_NTAU}: "
                  f"rerunning with {nsteps} steps")
            sampler = run_mcmc_case(logp, nsteps, seed)
            d = mcmc_diagnostics(sampler, nburn, truth, ci)
        save_mcmc_case(f"{out_dir}/case{ci:02d}.npz", d, truth, idx, obs, sig,
                       seed, bool(flagged_v[idx]))
        if make_plots and ci < 5:
            plot_mcmc_corner(d["flat"], truth, ci,
                             f"{FIG_DIR}/mcmc_corner_case{ci}.pdf")
            if ci == 1:
                plot_mcmc_trace(d["chain"][::MCMC_THIN], truth, ci,
                                f"{FIG_DIR}/mcmc_trace_case{ci}.pdf",
                                nburn=nburn, thin=MCMC_THIN)
    if make_plots:
        mcmc_summary_figures(out_dir)


def collect_mcmc_results(out_dir=MCMC_DIR):
    """Load every case{NN}.npz in out_dir into stacked arrays."""
    import glob
    files = sorted(glob.glob(f"{out_dir}/case*.npz"))
    zs = [dict(np.load(f)) for f in files]
    keys = ("truth", "med", "lo68", "hi68", "lo95", "hi95", "in_68", "in_95",
            "cred_level", "tau", "ess", "acc", "nsteps", "nburn", "flagged",
            "test_index", "sigma_data", "obs")
    R = {k: np.array([z[k] for z in zs]) for k in keys}
    R["case"] = np.array([int(os.path.basename(f)[4:6]) for f in files])
    R["n_tau"] = (R["nsteps"] - R["nburn"]) / R["tau"].max(axis=1)
    return R


def coverage_table(R, levels=np.linspace(0.05, 0.95, 19)):
    """Empirical coverage of central credible intervals, per parameter."""
    cl = R["cred_level"]                                  # (ncases, 3)
    return levels, np.array([[np.mean(cl[:, j] <= a) for j in range(3)]
                             for a in levels])


def write_mcmc_summary(R, path):
    n = len(R["case"])
    ok = ~R["flagged"]
    lines = [f"MCMC summary  ({n} cases; prior start; seeded; "
             f"emulator covariance in likelihood)", "=" * 70]
    for name, m in (("all cases", np.ones(n, bool)),
                    ("unflagged cases", ok)):
        k = m.sum()
        p68 = R["in_68"][m].mean(0); p95 = R["in_95"][m].mean(0)
        j68 = R["in_68"][m].all(1).sum(); j95 = R["in_95"][m].all(1).sum()
        lines += [f"\n{name} (N={k})",
                  f"  per-param in 68%: {np.round(p68, 3)}  (all params: "
                  f"{R['in_68'][m].mean():.3f})",
                  f"  per-param in 95%: {np.round(p95, 3)}  (all params: "
                  f"{R['in_95'][m].mean():.3f})",
                  f"  joint (all 3) in 68%: {j68}/{k}   in 95%: {j95}/{k}"]
    lines += ["", f"tau range {R['tau'].min():.0f}-{R['tau'].max():.0f} steps;"
              f" ESS range {R['ess'].min():.0f}-{R['ess'].max():.0f};"
              f" chain/tau_max range {R['n_tau'].min():.0f}-{R['n_tau'].max():.0f};"
              f" cases with chain < 50 tau_max: "
              f"{list(R['case'][R['n_tau'] < 50])}",
              f"acceptance {R['acc'].min():.2f}-{R['acc'].max():.2f}", "",
              f"{'case':>4} {'idx':>5} {'flag':>4} {'steps':>6} "
              f"{'tau_max':>7} {'ESSmin':>6}  truth -> median [68%]  in68 in95"]
    for i in range(n):
        tr, md = R["truth"][i], R["med"][i]
        ci_txt = " ".join(f"{t:.3g}->{m:.3g}[{a:.3g},{b:.3g}]"
                          for t, m, a, b in zip(tr, md, R["lo68"][i], R["hi68"][i]))
        lines.append(f"{R['case'][i]:>4} {R['test_index'][i]:>5} "
                     f"{'*' if R['flagged'][i] else '':>4} {R['nsteps'][i]:>6} "
                     f"{R['tau'][i].max():>7.0f} {R['ess'][i].min():>6.0f}  "
                     f"{ci_txt}  {''.join('Y' if v else '.' for v in R['in_68'][i])} "
                     f"{''.join('Y' if v else '.' for v in R['in_95'][i])}")
    _save_txt(path, "\n".join(lines) + "\n")


def _pm(m, lo, hi, fmt):
    return f"${m:{fmt}}^{{+{hi - m:{fmt}}}}_{{-{m - lo:{fmt}}}}$"


def write_mcmc_latex_tables(R, out_dir=MCMC_DIR):
    """Table bodies for the paper, written from the saved results.

    table_mcmc_main.tex : rows for cases 0-4 + an 'all cases' row
    table_mcmc_all.tex  : one row per case (appendix)
    """
    fmts = (".2f", ".0f", ".1f")
    yes = lambda b: r"\checkmark" if b else r"$\times$"
    n = len(R["case"])
    rows = []
    for i in range(min(5, n)):
        rows.append(
            f"        {R['case'][i]} & {R['nsteps'][i]} & {R['tau'][i].mean():.0f} & "
            f"{R['ess'][i].mean():.0f} & "
            + " & ".join(_pm(R['med'][i, j], R['lo68'][i, j], R['hi68'][i, j], fmts[j])
                         for j in range(3))
            + f" & {yes(R['in_68'][i].all())}\\,/\\,{yes(R['in_95'][i].all())} \\\\")
    rows.append(r"        \midrule")
    rows.append(
        f"        All {n} & {R['nsteps'].min()}--{R['nsteps'].max()} & "
        f"{R['tau'].mean(1).min():.0f}--{R['tau'].mean(1).max():.0f} & "
        f"{R['ess'].mean(1).min():.0f}--{R['ess'].mean(1).max():.0f} & "
        f"\\multicolumn{{3}}{{c}}{{per parameter: {R['in_68'].sum()}/{R['in_68'].size} in 68\\%, "
        f"{R['in_95'].sum()}/{R['in_95'].size} in 95\\%}} & "
        f"{R['in_68'].all(1).sum()}/{n}\\,/\\,{R['in_95'].all(1).sum()}/{n} \\\\")
    head = [r"\begin{tabular}{lccccccc}", r"    \toprule",
            r"    Case & $N_{\rm steps}$ & $\hat{\tau}$ (steps) & ESS",
            r"         & $\Mhmin$ & $\Nion$ & $\Rmfp$",
            r"         & In 68\,/\,95\% CI \\", r"    \midrule"]
    _save_txt(f"{out_dir}/table_mcmc_main.tex",
              "% generated by validate_and_mcmc.write_mcmc_latex_tables\n"
              + "\n".join(head + rows + [r"    \bottomrule", r"\end{tabular}"]) + "\n")

    amp = np.abs(R["obs"]).max(axis=1)
    edge = ((np.abs(R["truth"] - PRIOR_LO) < 0.01 * (PRIOR_HI - PRIOR_LO))
            | (np.abs(R["truth"] - PRIOR_HI) < 0.01 * (PRIOR_HI - PRIOR_LO)))
    rows = []
    for i in range(n):
        note = "".join([r"$^{a}$" if R["flagged"][i] else "",
                        r"$^{b}$" if amp[i] < 10 else "",
                        r"$^{c}$" if edge[i].any() else ""])
        cells = []
        for j in range(3):
            t = R["truth"][i, j]
            tt = f"{t:{fmts[j]}}"
            mark = "" if R["in_68"][i, j] else ("$^{\\dagger}$" if R["in_95"][i, j]
                                                 else "$^{\\ddagger}$")
            cells.append(f"{tt} & "
                         + _pm(R['med'][i, j], R['lo68'][i, j], R['hi68'][i, j], fmts[j])
                         + mark)
        rows.append(f"        {R['case'][i]}{note} & {amp[i]:.1f} & " + " & ".join(cells)
                    + f" & {R['tau'][i].max():.0f} & {R['n_tau'][i]:.0f} \\\\")
    head = [r"\begin{tabular}{lrcccccccr}", r"    \toprule",
            r"    Case & $\max|d|$ & $\Mhmin^{\rm true}$ & $\Mhmin$",
            r"         & $\Nion^{\rm true}$ & $\Nion$",
            r"         & $\Rmfp^{\rm true}$ & $\Rmfp$",
            r"         & $\hat{\tau}_{\max}$ & $N_{\rm post}/\hat{\tau}_{\max}$ \\",
            r"    \midrule"]
    _save_txt(f"{out_dir}/table_mcmc_all.tex",
              "% generated by validate_and_mcmc.write_mcmc_latex_tables\n"
              + "\n".join(head + rows + [r"    \bottomrule", r"\end{tabular}"]) + "\n")


def mcmc_summary_figures(out_dir=MCMC_DIR):
    """ESS/tau, recovery and coverage figures + summary text from saved cases."""
    R = collect_mcmc_results(out_dir)
    write_mcmc_summary(R, f"{out_dir}/summary.txt")
    write_mcmc_latex_tables(R, out_dir)
    plot_ess(R, f"{FIG_DIR}/mcmc_ess_tau.pdf")
    plot_parameter_recovery(R["truth"], R["med"], R["lo68"], R["hi68"],
                            f"{FIG_DIR}/parameter_recovery.pdf",
                            all_lo95=R["lo95"], all_hi95=R["hi95"])
    levels, cov = coverage_table(R)
    plot_mcmc_coverage(levels, cov, len(R["case"]),
                       f"{FIG_DIR}/mcmc_coverage.pdf")
    return R


# ══════════════════════════════════════════════════════════════════════════════
#  Plots
# ══════════════════════════════════════════════════════════════════════════════

def _colours(n=5):
    return plt.cm.tab10(np.linspace(0, 0.5, n))

KCOLOURS = _colours(5)

@mnras_style.mnras
def plot_per_kbin_metrics(metric_rows, k, save_path):
    """Per-k-bin RMSE / MAE / R2 / relative error.

    Drawn 4 panels top-to-bottom at \\columnwidth so it renders 1:1 on the
    page (matches the caption's "top to bottom" ordering).  Laid out for the
    doubled fonts (mnras_style.FONT_SCALE): no per-panel titles (the y-labels
    name the metric), k values as tick labels, short value labels.
    """
    rows_k = [r for r in metric_rows if r["kbin"] != "ALL"]
    x = np.arange(len(rows_k))

    fig, axes = plt.subplots(4, 1, figsize=(COL_W, 7.0), sharex=True,
                             constrained_layout=True)
    for ax, key, ylabel, fmt in zip(
        axes,
        ["rmse", "mae", "r2", "rel_err"],
        ["RMSE", "MAE", "R²", "Rel. err."],
        [".1f", ".1f", ".3f", ".2f"],
    ):
        vals = [r[key] for r in rows_k]
        bars = ax.bar(x, vals, color=[KCOLOURS[i] for i in range(len(rows_k))])
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", ls="dotted", lw=0.4)
        ax.margins(y=0.38)
        ax.locator_params(axis="y", nbins=3)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f"{v:{fmt}}", ha="center", va="bottom", fontsize=5.5)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([f"{r['k']:.2f}" for r in rows_k])
    axes[-1].set_xlabel(r"$k\ [{\rm Mpc}^{-1}]$")
    fig.suptitle("Per-k-bin metrics (test set)", fontsize=8)
    mnras_style.save(fig, save_path)
    plt.close(fig)


@mnras_style.mnras
def plot_relative_error_cdf(y_true, y_pred, k, save_path, abs_floor=1.0):
    """CDF of |frac. error| per k-bin, as a 3x2 grid at \\columnwidth."""
    fig, axarr = plt.subplots(3, 2, figsize=(COL_W, 6.2),
                              sharex=True, sharey=True,
                              constrained_layout=True)
    axes = axarr.ravel()
    for i in range(5):
        ax = axes[i]
        yt, yp = y_true[:, i], y_pred[:, i]
        mask   = np.abs(yt) > abs_floor
        if mask.sum() < 2:
            ax.text(0.5, 0.5, "insufficient data", ha="center", va="center",
                    transform=ax.transAxes, fontsize=6)
            continue
        fe  = np.sort(np.abs(yp[mask] - yt[mask]) / np.abs(yt[mask]))
        cdf = np.arange(1, len(fe) + 1) / len(fe)
        ax.plot(fe, cdf, c=KCOLOURS[i], lw=1.2)
        for thr in (0.05, 0.10, 0.20):          # Acc@5/10/20% thresholds
            ax.axvline(thr, c="k", ls="--", lw=0.7)
        ax.axhline(0.90, c="gray", ls=":",  lw=0.7)
        ax.set_xlim(0, 1.2)
        ax.set_ylim(0, 1.05)
        ax.set_xticks([0, 0.5, 1.0]); ax.set_yticks([0, 0.5, 1.0])
        ax.set_title(f"k={k[i]:.3f}", pad=2, fontsize=7)
        ax.grid(ls="dotted", lw=0.4)
        acc10 = np.mean(fe < 0.10) * 100
        ax.text(0.96, 0.06, f"Acc@10%\n{acc10:.1f}%",
                ha="right", va="bottom", transform=ax.transAxes, fontsize=5.5)
    axes[-1].set_axis_off()
    # panel 4 sits above the blank cell, so re-enable its x tick labels
    axes[3].tick_params(labelbottom=True)
    fig.supxlabel("Fractional error", fontsize=8)
    fig.supylabel("CDF", fontsize=8)
    fig.suptitle(f"CDF of fractional error\n(|Δ²| > {abs_floor})",
                 fontsize=7.5)
    mnras_style.save(fig, save_path)
    plt.close(fig)


@mnras_style.mnras
def plot_standardised_residuals(std_res, k, save_path):
    """MC-Dropout standardised residuals per k-bin, 3x2 grid at \\columnwidth."""
    x_ref = np.linspace(-4, 4, 200)
    fig, axarr = plt.subplots(3, 2, figsize=(COL_W, 6.2), sharex=True,
                              constrained_layout=True)
    axes = axarr.ravel()
    for i in range(5):
        ax = axes[i]
        r = std_res[:, i]
        hv, _, _ = ax.hist(r, bins=50, density=True, color=KCOLOURS[i],
                           alpha=0.7, label="empirical")
        ax.plot(x_ref, st.norm.pdf(x_ref), "k--", lw=0.9, label="N(0,1)")
        ax.set_xlim(-5, 5)
        ax.set_xticks([-4, 0, 4])
        ax.set_ylim(0, 1.75 * max(hv.max(), st.norm.pdf(0)))  # room for the KS label
        ax.locator_params(axis="y", nbins=3)
        ax.set_title(f"k={k[i]:.3f}", pad=2, fontsize=7)
        ax.grid(ls="dotted", lw=0.4)
        ks_stat, ks_p = st.kstest(r, "norm")
        ax.text(0.96, 0.94, f"KS p={ks_p:.3f}",
                ha="right", va="top", transform=ax.transAxes, fontsize=5.5)
    axes[-1].set_axis_off()
    axes[3].tick_params(labelbottom=True)
    # legend goes in the free sixth cell instead of crowding a data panel
    h, l = axes[0].get_legend_handles_labels()
    axes[-1].legend(h, l, loc="center", fontsize=6.5, frameon=False)
    fig.supxlabel("Standardised residual", fontsize=8)
    fig.supylabel("Density", fontsize=8)
    fig.suptitle("Standardised residuals\n(MC Dropout)", fontsize=7.5)
    mnras_style.save(fig, save_path)
    plt.close(fig)


def plot_calibration(levels, empirical_cov, save_path):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Perfect calibration")
    ax.plot(levels, empirical_cov, "bo-", lw=2, ms=5, label="Empirical coverage")
    ax.fill_between(levels, levels, empirical_cov,
                    where=empirical_cov >= levels, alpha=0.2, color="green",
                    label="Under-confident")
    ax.fill_between(levels, levels, empirical_cov,
                    where=empirical_cov <  levels, alpha=0.2, color="red",
                    label="Over-confident")
    ax.set_xlabel("Nominal coverage"); ax.set_ylabel("Empirical coverage")
    ax.set_title("Calibration curve (MC Dropout)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(fontsize=9, loc="lower right"); ax.grid(ls="dotted", lw=0.4)
    mnras_style.scale_fonts(fig)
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
    mnras_style.scale_fonts(fig)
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
    ax.set_xticklabels([f"{ki:.3f}" for ki in k], fontsize=10)
    ax.set_xlabel(r"$k\ [{\rm Mpc}^{-1}]$"); ax.set_ylabel("Parameter")
    ax.set_title(r"Sensitivity: mean $|\partial\Delta^2_k / \partial\theta_j|$")
    plt.colorbar(im, ax=ax)
    for j in range(S.shape[0]):
        for i in range(S.shape[1]):
            ax.text(i, j, f"{S[j,i]:.1f}", ha="center", va="center", fontsize=9)
    mnras_style.scale_fonts(fig)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=200)
    plt.close(); print(f"  Saved: {save_path}")


@mnras_style.mnras
def plot_mcmc_trace(chain, true_params, case_idx, save_path, nburn=None, thin=1):
    """Walker traces, 3 stacked panels at \\columnwidth.

    chain : (nsteps/thin, nwalkers, ndim), already thinned by `thin`;
    the x axis is in sampler steps.
    """
    nburn = MCMC_NBURN if nburn is None else nburn
    ndim = chain.shape[2]
    step = np.arange(chain.shape[0]) * thin / 1e3
    fig, axes = plt.subplots(ndim, 1, figsize=(COL_W, 5.0), sharex=True,
                             constrained_layout=True)
    for j in range(ndim):
        ax = axes[j]
        ax.plot(step, chain[:, :, j], c="0.72", alpha=0.55, lw=0.2,
                rasterized=True)
        ax.plot(step, chain[:, :, j].mean(axis=1), c=f"C{j}", lw=0.8,
                label="Walker mean", zorder=4)
        ax.axhline(true_params[j], c="r", lw=0.9, ls="--", label="Truth",
                   zorder=5)
        ax.axvline(nburn / 1e3, c="k", lw=0.7, ls=":", label="Burn-in", zorder=5)
        ax.set_ylim(PRIOR_LO[j], PRIOR_HI[j])
        ax.set_ylabel(PARAM_NAMES[j])
        ax.locator_params(axis="y", nbins=3)
        ax.grid(ls="dotted", lw=0.3)
    axes[-1].set_xlabel(r"Step ($10^3$)")
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
                   fontsize=5, handlelength=1.2, columnspacing=0.8,
                   borderaxespad=0.2, frameon=False)
    truth = ", ".join(f"{v:.2f}" for v in true_params)
    fig.suptitle(f"MCMC trace — case {case_idx}\ntruth = ({truth})",
                 fontsize=6.5)
    mnras_style.save(fig, save_path)
    plt.close(fig)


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
        show_titles=True, title_fmt=".2f",
        smooth=1.0, range=ranges, max_n_ticks=3,
        # left-aligned so the (doubled-font) titles spill into the empty
        # upper triangle instead of over the neighbouring panels
        title_kwargs={"loc": "left"},
    )
    fig.suptitle(f"Corner plot — case {case_idx}", x=0.72, y=0.86)
    mnras_style.scale_fonts(fig)
    plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close()


@mnras_style.mnras
def plot_parameter_recovery(all_true, all_med, all_lo68, all_hi68, save_path,
                            all_lo95=None, all_hi95=None):
    """Truth vs recovered posterior median, 3 stacked panels at \\columnwidth
    (stacked rather than side by side so the doubled fonts fit).

    Marker style encodes credible-interval coverage (see caption):
      filled          -- truth inside the 68% CI
      open            -- inside the 95% CI but outside the 68%
      open, red edge  -- outside the 95% CI
    """
    have95 = all_lo95 is not None and all_hi95 is not None
    fig, axes = plt.subplots(3, 1, figsize=(COL_W, 6.4),
                             constrained_layout=True)
    for j, (ax, name) in enumerate(zip(axes, PARAM_NAMES)):
        t, m = all_true[:, j], all_med[:, j]
        lo_err = m - all_lo68[:, j]
        hi_err = all_hi68[:, j] - m
        in68 = (t >= all_lo68[:, j]) & (t <= all_hi68[:, j])
        in95 = ((t >= all_lo95[:, j]) & (t <= all_hi95[:, j])
                if have95 else in68)

        ax.errorbar(t, m, yerr=[lo_err, hi_err], fmt="none",
                    capsize=0, elinewidth=0.5, ecolor="steelblue",
                    alpha=0.6, zorder=2)
        for i in range(len(t)):
            if in68[i]:
                kw = dict(mfc="steelblue", mec="steelblue")
            elif in95[i]:
                kw = dict(mfc="none", mec="steelblue")
            else:
                kw = dict(mfc="none", mec="crimson")
            ax.plot(t[i], m[i], "o", ms=2.2, mew=0.6, zorder=3, **kw)

        lo = min(t.min(), m.min()); hi = max(t.max(), m.max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.9, zorder=1)
        ax.set_xlabel(f"{name} (truth)", fontsize=6.5, labelpad=1.5)
        ax.set_ylabel(f"{name} (recovered)", fontsize=6.5, labelpad=1.5)
        ax.tick_params(labelsize=5.5, pad=1.5)
        ax.locator_params(nbins=4)
        ax.grid(ls="dotted", lw=0.4)
    fig.suptitle("MCMC parameter recovery\n(error bars = 68% CI)", fontsize=7)
    mnras_style.save(fig, save_path)
    plt.close(fig)


@mnras_style.mnras
def plot_ess(R, save_path):
    """Chain length in units of tau and ESS for every case and parameter,
    2 stacked panels at \\columnwidth.

    R : dict from collect_mcmc_results (needs case, tau, ess, nsteps, nburn).
    """
    case = R["case"]
    npost = (R["nsteps"] - R["nburn"])[:, None]
    ntau = npost / R["tau"]                               # chain length / tau
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 4.8), sharex=True,
                             constrained_layout=True)
    mk = ["o", "s", "^"]
    for j, name in enumerate(PARAM_NAMES):
        dx = (j - 1) * 0.22
        axes[0].plot(case + dx, ntau[:, j], mk[j], ms=2.4, mew=0.4,
                     mfc="none", c=f"C{j}", label=name)
        axes[1].plot(case + dx, R["ess"][:, j], mk[j], ms=2.4, mew=0.4,
                     mfc="none", c=f"C{j}", label=name)
    axes[0].axhline(50, c="k", ls="--", lw=0.8)          # emcee: > 50 tau
    axes[1].axhline(100, c="k", ls="--", lw=0.8)         # ESS > 100
    for ax, ylabel, title in zip(
        axes,
        [r"$N_{\rm post}/\hat\tau$", "ESS"],
        [r"Chain length / $\hat\tau$", "Effective sample size"],
    ):
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.tick_params(axis="both", labelsize=5.5, pad=1.5)
        ax.set_ylabel(ylabel, fontsize=6.5, labelpad=1.5)
        ax.set_title(title, fontsize=5.5, pad=2)
        ax.grid(axis="y", which="major", ls="dotted", lw=0.4)
    axes[1].set_xlabel("Case", fontsize=7)
    axes[1].set_xlim(case.min() - 1, case.max() + 1)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.12), ncol=3,
                   fontsize=5, handlelength=0.9, handletextpad=0.3,
                   columnspacing=0.8, borderaxespad=0.2, frameon=False)
    # no suptitle: the caption says what this is, and FONT_SCALE doubles
    # every font at save time, so a long title overruns the column width
    mnras_style.save(fig, save_path)
    plt.close(fig)


@mnras_style.mnras
def plot_mcmc_coverage(levels, cov, n_cases, save_path):
    """Empirical vs nominal coverage of central credible intervals.

    cov : (nlevels, 3) fraction of cases whose true value lies inside the
    central interval of each nominal level, per parameter.  The grey band is
    the central 95% range of a binomial(n_cases, level) proportion, i.e. the
    scatter expected from calibrated posteriors.
    """
    fig, ax = plt.subplots(figsize=(COL_W, 3.3), constrained_layout=True)
    lo = st.binom.ppf(0.025, n_cases, levels) / n_cases
    hi = st.binom.ppf(0.975, n_cases, levels) / n_cases
    ax.fill_between(levels, lo, hi, color="0.85", lw=0,
                    label=f"binomial 95%, N={n_cases}")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    mk = ["o", "s", "^"]
    for j, name in enumerate(PARAM_NAMES):
        ax.plot(levels, cov[:, j], marker=mk[j], ms=2.6, lw=0.9, mfc="none",
                mew=0.6, c=f"C{j}", label=name)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("Credible level", fontsize=7)
    ax.set_ylabel("Fraction of truths inside", fontsize=7)
    ax.tick_params(labelsize=5.5)
    ax.grid(ls="dotted", lw=0.4)
    ax.legend(loc="lower right", fontsize=4.5, frameon=False,
              handlelength=1.4, labelspacing=0.3)
    ax.set_title("Posterior coverage", fontsize=7, pad=3)
    mnras_style.save(fig, save_path)
    plt.close(fig)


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
        ax.text(0.95, 0.05, f"R²={r2_i:.4f}", transform=ax.transAxes, fontsize=10,
                ha="right", va="bottom")
        ax.grid(ls="dotted", lw=0.3)
    plt.suptitle("Predicted vs true (random test subset)", y=1.02)
    mnras_style.scale_fonts(fig)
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

    if getattr(args, "mcmc_only", False):
        run_mcmc_suite(model, asn_tf, param_scaler, params, X_te, y_te_raw, nbins,
                       cases=args.mcmc_cases)
        if args.mcmc_checks:
            for sub, kw in (("seed2", dict(seed_offset=1)),
                            ("noemu", dict(use_emu_err=False))):
                print(f"\n[check: {sub}]")
                d = f"{MCMC_DIR}/{sub}"
                run_mcmc_suite(model, asn_tf, param_scaler, params, X_te,
                               y_te_raw, nbins, out_dir=d, cases=range(5),
                               make_plots=False, **kw)
                write_mcmc_summary(collect_mcmc_results(d), f"{d}/summary.txt")
        return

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
        run_mcmc_suite(model, asn_tf, param_scaler, params, X_te, y_te_raw, nbins)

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
                        help="Skip MCMC")
    parser.add_argument("--mcmc-only",      action="store_true",
                        help="Run only the MCMC recovery test")
    parser.add_argument("--mcmc-cases", type=int, nargs="+", default=None,
                        help="With --mcmc-only: run only these case numbers")
    parser.add_argument("--mcmc-checks",    action="store_true",
                        help="With --mcmc-only: also rerun cases 0-4 with a "
                             "second seed and without the emulator error")
    args = parser.parse_args()
    main(args)
