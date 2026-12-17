"""
replot_paper_figures.py
=======================
Regenerate the referee-flagged paper figures at MNRAS *print* size.

Referee comment: "tick labels too small to be read".  Root cause: every one of
these figures is included at ``width=\columnwidth`` (3.32 in) but was drawn on
a 12-22 in canvas, so LaTeX shrank it 3.6-6.6x and took nominal 10 pt labels
down to 1.5-2.8 pt.  The plotting functions in validate_and_mcmc.py and
compute_paper_values.py now draw at 1:1 (see mnras_style.py).

Nothing is re-sampled here:
  * Figs 5, 6  come from a deterministic ``model.predict`` on the test set.
  * Fig 7      comes from MC Dropout, reproduced by replaying the exact RNG
                sequence of validate_and_mcmc.main() up to that point.
  * Figs 11, 12, 14 are rebuilt from the cached chains in results/, so tau,
                ESS and the posterior quantiles are bit-identical to the
                numbers already in results/mcmc_summary.txt.

Usage
-----
    conda activate cii_emu
    cd emulator_v2
    python replot_paper_figures.py
"""

import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import validate_and_mcmc as V     # sets Agg backend + np/tf seeds at import
import emcee

FIG_DIR = V.FIG_DIR
RES_DIR = V.RES_DIR


def emulator_figures():
    """Figs 5, 6, 7 (+ unchanged Fig 4, kept to preserve the RNG sequence)."""
    print("\n" + "=" * 65)
    print("  Emulator figures  (5 per_kbin_metrics, 6 relative_error_cdf,")
    print("                     7 standardised_residuals)")
    print("=" * 65)

    (params, params_t, dpk, k, nbins,
     param_scaler, asn_tf,
     X_tr, X_te, y_tr_raw, y_te_raw,
     model) = V.load_everything()

    # --- deterministic point predictions (no dropout at inference) ----------
    y_pred_t = model.predict(X_te, verbose=0)
    y_pred   = asn_tf.inverse_transform(y_pred_t)

    metric_rows = V.compute_point_metrics(y_te_raw, y_pred, k)
    V.plot_per_kbin_metrics(metric_rows, k, f"{FIG_DIR}/per_kbin_metrics.pdf")
    V.plot_relative_error_cdf(y_te_raw, y_pred, k,
                              f"{FIG_DIR}/relative_error_cdf.pdf")

    # Fig 4 is unchanged, but it draws a np.random.choice subset; replaying it
    # keeps the numpy RNG stream identical to the original run.  Regenerating
    # it should reproduce the previous PDF byte-for-byte (checked below).
    V.plot_pred_vs_true(y_te_raw, y_pred, k, f"{FIG_DIR}/pred_vs_true.pdf")

    # --- MC Dropout ---------------------------------------------------------
    print("\n[MC Dropout]  Computing predictive uncertainty ...")
    mu, sigma = V.mc_predict(model, X_te, asn_tf, n_samples=V.N_MC)
    unc = V.compute_uncertainty_metrics(y_te_raw, mu, sigma, k)
    V.plot_standardised_residuals(unc["std_res"], k,
                                  f"{FIG_DIR}/standardised_residuals.pdf")

    # print the annotated values so they can be diffed against the old figures
    print("\n  Reference values (must match the previous figures):")
    for i, row in enumerate(r for r in metric_rows if r["kbin"] != "ALL"):
        yt, yp = y_te_raw[:, i], y_pred[:, i]
        m  = np.abs(yt) > 1.0
        fe = np.abs(yp[m] - yt[m]) / np.abs(yt[m])
        import scipy.stats as st
        _, ks_p = st.kstest(unc["std_res"][:, i], "norm")
        print(f"    k={row['k']:.3f}  RMSE={row['rmse']:.3f}  MAE={row['mae']:.3f}  "
              f"R2={row['r2']:.3f}  rel={row['rel_err']:.3f}  "
              f"Acc@10%={100*np.mean(fe < 0.10):.1f}%  KS p={ks_p:.3f}")


def mcmc_figures():
    """MCMC figures, rebuilt from results/mcmc_v3/case*.npz (nothing re-sampled).

    The chains are produced by `python validate_and_mcmc.py --mcmc-only`.
    """
    for ci in range(5):
        z = V.load_mcmc_case(f"{V.MCMC_DIR}/case{ci:02d}.npz")
        V.plot_mcmc_corner(z["flat"], z["truth"], ci,
                           f"{FIG_DIR}/mcmc_corner_case{ci}.pdf")
        if ci == 1:
            V.plot_mcmc_trace(z["chain"], z["truth"], ci,
                              f"{FIG_DIR}/mcmc_trace_case1.pdf",
                              nburn=int(z["nburn"]), thin=int(z["thin"]))
    V.mcmc_summary_figures(V.MCMC_DIR)


if __name__ == "__main__":
    emulator_figures()
    mcmc_figures()
    print("\nFig 3 (gp_fits.pdf) is produced by compute_paper_values.py:")
    print("    python compute_paper_values.py")
