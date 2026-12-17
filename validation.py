"""
Validate the trained emulator on the held-out test set (paper Sect. 2.2, 4).

    conda activate cii_emu
    python validation.py

Computes, for the 1441 test simulations:
  * the dataset summary (tab:data_summary),
  * point accuracy per k bin: R^2, RMSE, MAE, bias, Acc@5/10% (tab:point_accuracy),
  * MC-Dropout uncertainties: standardised residuals, KS tests, coverage
    and NLPD (Sect. 4.2, fig:std_resid, fig:calibration),
  * prior-width sensitivities S_ij (eq:sensitivity, fig:sensitivity).

Writes results/validation/validation.json, results/validation/mc_dropout.npz
and LaTeX table rows in results/tables/.  The figures are drawn from these
files by paper_figures.py.

Everything here is deterministic: the MC-Dropout passes and the prior draws
for the sensitivity are seeded (MC_SEED, SENS_SEED).
"""

import json

import numpy as np
import scipy.stats as st
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from emulator import (RES_DIR, PRIOR_LO, PRIOR_HI, VAL_FRAC, load_model,
                      make_split, predict)

OUT = RES_DIR / "validation"
TAB = RES_DIR / "tables"

N_MC = 300                # MC-Dropout forward passes
MC_SEED = 1234            # seeds both numpy and TensorFlow before the passes
ABS_FLOOR = 1.0           # |Delta^2| below this is excluded from fractional errors
ACC_LEVELS = (0.05, 0.10, 0.20)
COV_LEVELS = np.linspace(0.05, 0.95, 19)   # nominal levels of the calibration curve
N_SENS = 5000             # prior draws for the sensitivity
SENS_SEED = 7
SENS_STEP = 1e-3          # finite-difference step, in units of the prior width


# ══════════════════════════════════════════════════════════════════════════════
#  Dataset and point accuracy
# ══════════════════════════════════════════════════════════════════════════════

def dataset_summary(dpk, k):
    """Range and fraction of negative values per bin, over all 7204 simulations."""
    return [dict(kbin=i, k=float(k[i]), min=float(dpk[:, i].min()),
                 max=float(dpk[:, i].max()),
                 frac_neg=float(np.mean(dpk[:, i] < 0)))
            for i in range(dpk.shape[1])]


def fractional_errors(y_true, y_pred, floor=ABS_FLOOR):
    """|pred - true| / |true| for the points with |true| > floor."""
    m = np.abs(y_true) > floor
    return np.abs(y_pred[m] - y_true[m]) / np.abs(y_true[m])


def point_metrics(y_true, y_pred, k):
    """Per-bin metrics plus an 'overall' row pooled over all bins.

    NRMSE = RMSE / (max - min of the true values); for 'overall' it is the
    mean of the per-bin NRMSEs.  rel_err is the mean fractional error.
    """
    def row(yt, yp):
        fe = fractional_errors(yt, yp)
        rmse = float(np.sqrt(mean_squared_error(yt, yp)))
        return dict(r2=float(r2_score(yt, yp)), rmse=rmse,
                    mae=float(mean_absolute_error(yt, yp)),
                    bias=float(np.mean(yp - yt)),
                    rel_err=float(fe.mean()),
                    sign_err=float(np.mean(np.sign(yt) != np.sign(yp))),
                    **{f"acc{int(round(100 * a))}": float(np.mean(fe < a))
                       for a in ACC_LEVELS})

    rows = []
    for i in range(y_true.shape[1]):
        r = row(y_true[:, i], y_pred[:, i])
        r.update(kbin=i, k=float(k[i]),
                 nrmse=r["rmse"] / float(np.ptp(y_true[:, i])))
        rows.append(r)
    overall = row(y_true, y_pred)
    overall.update(kbin="all", k=None,
                   nrmse=float(np.mean([r["nrmse"] for r in rows])))
    return rows, overall


# ══════════════════════════════════════════════════════════════════════════════
#  MC Dropout (Sect. 4.2)
# ══════════════════════════════════════════════════════════════════════════════

def mc_dropout(model, X, asn, n=N_MC, seed=MC_SEED):
    """Mean and standard deviation over n passes with dropout switched on."""
    tf.random.set_seed(seed)
    np.random.seed(seed)
    X_tf = tf.constant(X, dtype=tf.float32)
    draws = np.array([asn.inverse_transform(model(X_tf, training=True).numpy())
                      for _ in range(n)])
    return draws.mean(axis=0), draws.std(axis=0)


def coverage_curve(z, levels=COV_LEVELS):
    """Fraction of |z| inside the central Gaussian interval of each level."""
    return np.array([np.mean(np.abs(z) <= st.norm.ppf((1 + a) / 2)) for a in levels])


def calibration(y, mu, sd):
    """Standardised residuals z = (y - mu)/sd and their summary statistics."""
    sd = np.clip(sd, 1e-6, None)
    z = (y - mu) / sd
    nlpd = 0.5 * np.log(2 * np.pi * sd ** 2) + 0.5 * z ** 2

    def stats(zi, nl):
        return dict(z_mean=float(zi.mean()), z_std=float(zi.std()),
                    ks_p=float(st.kstest(zi, "norm").pvalue),
                    nlpd=float(nl.mean()),
                    coverage={f"{a:.2f}": float(np.mean(np.abs(zi) <= st.norm.ppf((1 + a) / 2)))
                              for a in (0.50, 0.68, 0.95)})

    bins = [stats(z[:, i], nlpd[:, i]) for i in range(z.shape[1])]
    pooled = stats(z.ravel(), nlpd.ravel())
    return z, bins, pooled


# ══════════════════════════════════════════════════════════════════════════════
#  Sensitivity (Sect. 4.4, eq:sensitivity)
# ══════════════════════════════════════════════════════════════════════════════

def sensitivity(model, split, theta, lo, hi, step=SENS_STEP):
    """S[j, i] = < |d Delta^2_i / d theta~_j| > over the points theta,
    with theta~_j = theta_j / (hi_j - lo_j) and centred differences."""
    sc, asn = split.param_scaler, split.asn
    width = hi - lo
    S = np.zeros((3, split.dpk.shape[1]))
    for j in range(3):
        h = step * width[j]
        tp, tm = theta.copy(), theta.copy()
        tp[:, j] += h
        tm[:, j] -= h
        d = (predict(model, sc.transform(tp), asn)
             - predict(model, sc.transform(tm), asn)) / (2 * h)
        S[j] = np.mean(np.abs(d * width[j]), axis=0)
    return S


# ══════════════════════════════════════════════════════════════════════════════
#  LaTeX table rows (the paper typesets these tables by hand; the rows here
#  are what the numbers should be)
# ══════════════════════════════════════════════════════════════════════════════

def _signed(v, fmt):
    return f"${v:+{fmt}}$"


def table_data_summary(rows):
    return "\n".join(
        f"        {r['kbin']} & {r['k']:.3f} & {_signed(r['min'] / 10, '.1f')} & "
        f"{_signed(r['max'] / 10, '.1f')} & {100 * r['frac_neg']:.1f} \\\\"
        for r in rows) + "\n"


def table_point_accuracy(rows, overall):
    def fmt(r, label, r2):
        return (f"        {label} & {r2} & {r['rmse']:4.1f} & {r['mae']:4.1f} & "
                f"{_signed(r['bias'], '.1f')} & {100 * r['acc5']:.1f} & "
                f"{100 * r['acc10']:.1f} \\\\")
    lines = [fmt(r, f"{r['kbin']} & {r['k']:.3f}", f"{r['r2']:.4f}") for r in rows]
    lines += [r"        \midrule",
              fmt(overall, "Overall & ---", rf"\textbf{{{overall['r2']:.4f}}}")]
    return "\n".join(lines) + "\n"


# ══════════════════════════════════════════════════════════════════════════════

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    s = make_split()
    model = load_model()
    y_pred = predict(model, s.X_te, s.asn)

    n_fit = int(len(s.X_tr) * (1 - VAL_FRAC))
    split_sizes = dict(total=len(s.params), train=len(s.X_tr), fit=n_fit,
                       validation=len(s.X_tr) - n_fit, test=len(s.X_te))

    data_rows = dataset_summary(s.dpk, s.k)
    rows, overall = point_metrics(s.y_te, y_pred, s.k)

    mu, sd = mc_dropout(model, s.X_te, s.asn)
    z, cal_bins, cal_pooled = calibration(s.y_te, mu, sd)
    np.savez(OUT / "mc_dropout.npz", mu=mu, sd=sd, z=z, n_mc=N_MC, seed=MC_SEED)

    rng = np.random.default_rng(SENS_SEED)
    theta_prior = PRIOR_LO + (PRIOR_HI - PRIOR_LO) * rng.random((N_SENS, 3))
    S = sensitivity(model, s, theta_prior, PRIOR_LO, PRIOR_HI)
    # check: M_h,min restricted to the simulated range (no extrapolation)
    hi_sim = PRIOR_HI.copy()
    hi_sim[0] = s.params[:, 0].max()
    theta_sim = PRIOR_LO + (hi_sim - PRIOR_LO) * rng.random((N_SENS, 3))
    S_sim = sensitivity(model, s, theta_sim, PRIOR_LO, hi_sim)

    out = dict(split=split_sizes, k=s.k.tolist(), dataset=data_rows,
               point_metrics=rows, point_metrics_overall=overall,
               mc_dropout=dict(n=N_MC, seed=MC_SEED, bins=cal_bins, pooled=cal_pooled),
               sensitivity=dict(S=S.tolist(), S_simulated_range=S_sim.tolist(),
                                n_points=N_SENS, seed=SENS_SEED, step=SENS_STEP))
    with open(OUT / "validation.json", "w") as f:
        json.dump(out, f, indent=1)
    (TAB / "data_summary_rows.tex").write_text(table_data_summary(data_rows))
    (TAB / "point_accuracy_rows.tex").write_text(table_point_accuracy(rows, overall))

    # ── report ───────────────────────────────────────────────────────────────
    print(f"split: {split_sizes}")
    print(f"{'k':>6} {'R2':>7} {'RMSE':>6} {'MAE':>6} {'bias':>6} {'Acc5':>5} {'Acc10':>5}"
          f" {'NLPD':>5} {'z std':>5} {'KS p':>8}")
    for r, c in zip(rows + [overall], cal_bins + [cal_pooled]):
        kk = f"{r['k']:.3f}" if r["k"] is not None else "all"
        print(f"{kk:>6} {r['r2']:7.4f} {r['rmse']:6.2f} {r['mae']:6.2f} {r['bias']:+6.2f}"
              f" {100 * r['acc5']:5.1f} {100 * r['acc10']:5.1f} {c['nlpd']:5.2f}"
              f" {c['z_std']:5.2f} {c['ks_p']:8.1e}")
    print("sensitivity S (rows M_h,min, N_ion, R_mfp):\n", np.round(S))
    print(f"max |S_sim/S - 1| = {np.max(np.abs(S_sim / S - 1)):.3f}")
    print(f"wrote {OUT}/ and {TAB}/")


if __name__ == "__main__":
    main()
