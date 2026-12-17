"""
Plotting functions for every figure in the paper.

Each function takes arrays (no model, no file I/O except the output PDF) and
draws one figure at its printed width, so LaTeX includes it 1:1.  Geometry
and typography come from mnras_style; every figure goes through
mnras_style.save, which sets all text to mnras_style.FONT_PT (= 12) printed points.
The base font sizes below are therefore half the printed sizes.

paper_figures.py loads the saved results and calls these functions.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import scipy.stats as st
import corner

import mnras_style
from mnras_style import COL_W, TXT_W
from emulator import PARAM_LABELS, PRIOR_HI, PRIOR_LO

KCOLOURS = plt.cm.tab10(np.linspace(0, 0.5, 5))      # one colour per k bin
MARKERS = ["o", "s", "^"]                             # one marker per parameter


# ══════════════════════════════════════════════════════════════════════════════
#  Sect. 3: training
# ══════════════════════════════════════════════════════════════════════════════

@mnras_style.mnras
def plot_training_loss(history, save_path):
    """Training and validation loss, learning-rate halvings and best epoch."""
    ep = np.arange(1, len(history["loss"]) + 1)
    lr = np.asarray(history["lr"], float)
    lr_drop = np.where(np.diff(lr) != 0)[0] + 2           # first epoch at the new LR
    best = int(np.argmin(history["val_loss"]) + 1)
    fig, ax = plt.subplots(figsize=(COL_W, 3.4), constrained_layout=True)
    for e in lr_drop:
        ax.axvline(e, c="0.6", lw=0.6, zorder=1)
    ax.plot(ep, history["loss"], "k-", lw=0.9, label="Training")
    ax.plot(ep, history["val_loss"], "k--", lw=0.9, label="Validation")
    ax.axvline(best, c="tab:red", ls=":", lw=1.0, label=f"Best (epoch {best})")
    ax.plot([], [], c="0.6", lw=0.6, label="LR halved")
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE (arcsinh space)")
    ax.set_xlim(0, len(ep) + 5)
    ax.legend(fontsize=4.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
              frameon=False, borderaxespad=0.2, columnspacing=1.0)
    ax.grid(ls="dotted", lw=0.4)
    mnras_style.save(fig, save_path)
    plt.close(fig)
    return dict(best_epoch=best, lr_drop_epochs=lr_drop.tolist())


# ══════════════════════════════════════════════════════════════════════════════
#  Sect. 4: emulator accuracy
# ══════════════════════════════════════════════════════════════════════════════

@mnras_style.mnras
def plot_pred_vs_true(y_true, y_pred, k, r2_bins, save_path):
    """Emulated vs simulated Delta^2 for all test points, one panel per bin,
    coloured by the signed residual (y_pred - y)/max(|y|, 1)."""
    fig, axarr = plt.subplots(2, 3, figsize=(TXT_W, 4.4), constrained_layout=True)
    axes = axarr.ravel()
    for i in range(5):
        ax = axes[i]
        yt, yp = y_true[:, i], y_pred[:, i]
        fr = np.clip((yp - yt) / np.maximum(np.abs(yt), 1.0), -0.2, 0.2)
        sc = ax.scatter(yt, yp, s=1.5, c=fr, cmap="coolwarm", vmin=-0.2, vmax=0.2,
                        lw=0)
        lo, hi = min(yt.min(), yp.min()), max(yt.max(), yp.max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.7)
        ax.set_title(fr"$k={k[i]:.3f}\ {{\rm Mpc}}^{{-1}}$", fontsize=5.5, pad=2)
        ax.text(0.05, 0.93, f"$R^2$ = {r2_bins[i]:.4f}", transform=ax.transAxes,
                fontsize=5, va="top")
        ax.locator_params(nbins=3)           # more labels collide at 12 pt
        ax.tick_params(labelsize=4.5, pad=1)
        ax.grid(ls="dotted", lw=0.3)
    for ax in axarr[:, 0]:
        ax.set_ylabel(r"Emulated $\Delta^2_\times$", fontsize=5.5)
    for ax in axarr[1, :2]:
        ax.set_xlabel(r"Simulated $\Delta^2_\times$", fontsize=5.5)
    axes[2].set_xlabel(r"Simulated $\Delta^2_\times$", fontsize=5.5)
    axes[5].set_axis_off()                    # the sixth cell holds the colour bar
    cax = axes[5].inset_axes([0.1, 0.42, 0.8, 0.08])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_label(r"$(\hat y-y)/\max(|y|,1)$", fontsize=5.5)
    cb.set_ticks([-0.2, 0, 0.2])
    cb.solids.set_rasterized(False)            # keep the PDF fully vector
    cb.ax.tick_params(labelsize=4.5)
    mnras_style.save(fig, save_path)
    plt.close(fig)


@mnras_style.mnras
def plot_per_kbin_metrics(rows, save_path):
    """RMSE, MAE, R^2 and mean fractional error per bin, 4 stacked panels."""
    x = np.arange(len(rows))
    fig, axes = plt.subplots(4, 1, figsize=(COL_W, 7.0), sharex=True,
                             constrained_layout=True)
    for ax, key, ylabel, fmt in zip(axes, ["rmse", "mae", "r2", "rel_err"],
                                    ["RMSE", "MAE", "R²", "Rel. err."],
                                    [".1f", ".1f", ".3f", ".2f"]):
        vals = [r[key] for r in rows]
        bars = ax.bar(x, vals, color=KCOLOURS[:len(rows)])
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", ls="dotted", lw=0.4)
        ax.margins(y=0.38)
        ax.locator_params(axis="y", nbins=3)
        for bar, v in zip(bars, vals):
            if key == "r2":                   # five 3-decimal values side by side
                ax.text(bar.get_x() + bar.get_width() / 2, 0.5 * bar.get_height(),
                        f"{v:{fmt}}", ha="center", va="center", rotation=90,
                        color="white", fontsize=5.5)
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                        f"{v:{fmt}}", ha="center", va="bottom", fontsize=5.5)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([f"{r['k']:.2f}" for r in rows])
    axes[-1].set_xlabel(r"$k\ [{\rm Mpc}^{-1}]$")
    fig.suptitle("Per-k-bin metrics (test set)", fontsize=8)
    mnras_style.save(fig, save_path)
    plt.close(fig)


@mnras_style.mnras
def plot_relative_error_cdf(y_true, y_pred, k, save_path, abs_floor=1.0):
    """CDF of the fractional error per bin (|y| > abs_floor), 3x2 grid."""
    fig, axarr = plt.subplots(3, 2, figsize=(COL_W, 6.2), sharex=True, sharey=True,
                              constrained_layout=True)
    axes = axarr.ravel()
    for i in range(5):
        ax = axes[i]
        yt, yp = y_true[:, i], y_pred[:, i]
        m = np.abs(yt) > abs_floor
        fe = np.sort(np.abs(yp[m] - yt[m]) / np.abs(yt[m]))
        ax.plot(fe, np.arange(1, len(fe) + 1) / len(fe), c=KCOLOURS[i], lw=1.2)
        for thr in (0.05, 0.10, 0.20):                 # Acc@5/10/20% thresholds
            ax.axvline(thr, c="k", ls="--", lw=0.7)
        ax.axhline(0.90, c="gray", ls=":", lw=0.7)
        ax.set_xlim(0, 1.2)
        ax.set_ylim(0, 1.05)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_title(f"k={k[i]:.3f}", pad=2, fontsize=7)
        ax.grid(ls="dotted", lw=0.4)
        ax.text(0.96, 0.06, f"Acc@10%\n{100 * np.mean(fe < 0.10):.1f}%",
                ha="right", va="bottom", transform=ax.transAxes, fontsize=5.5)
    axes[-1].set_axis_off()
    axes[3].tick_params(labelbottom=True)       # panel 4 sits above the blank cell
    fig.supxlabel("Fractional error", fontsize=8)
    fig.supylabel("CDF", fontsize=8)
    fig.suptitle(f"CDF of fractional error\n(|Δ²| > {abs_floor})", fontsize=7.5)
    mnras_style.save(fig, save_path)
    plt.close(fig)


@mnras_style.mnras
def plot_standardised_residuals(z, k, save_path):
    """Histogram of the MC-Dropout standardised residuals per bin vs N(0,1)."""
    x_ref = np.linspace(-4, 4, 200)
    fig, axarr = plt.subplots(3, 2, figsize=(COL_W, 6.2), sharex=True,
                              constrained_layout=True)
    axes = axarr.ravel()
    for i in range(5):
        ax = axes[i]
        hv, _, _ = ax.hist(z[:, i], bins=50, density=True, color=KCOLOURS[i],
                           alpha=0.7, label="empirical")
        ax.plot(x_ref, st.norm.pdf(x_ref), "k--", lw=0.9, label="N(0,1)")
        ax.set_xlim(-5, 5)
        ax.set_xticks([-4, 0, 4])
        ax.set_ylim(0, 1.75 * max(hv.max(), st.norm.pdf(0)))   # room for the KS label
        ax.locator_params(axis="y", nbins=3)
        ax.set_title(f"k={k[i]:.3f}", pad=2, fontsize=7)
        ax.grid(ls="dotted", lw=0.4)
        ax.text(0.96, 0.94, f"KS p={st.kstest(z[:, i], 'norm').pvalue:.3f}",
                ha="right", va="top", transform=ax.transAxes, fontsize=5.5)
    axes[-1].set_axis_off()
    axes[3].tick_params(labelbottom=True)
    h, l = axes[0].get_legend_handles_labels()
    axes[-1].legend(h, l, loc="center", fontsize=6.5, frameon=False)
    fig.supxlabel("Standardised residual", fontsize=8)
    fig.supylabel("Density", fontsize=8)
    fig.suptitle("Standardised residuals\n(MC Dropout)", fontsize=7.5)
    mnras_style.save(fig, save_path)
    plt.close(fig)


@mnras_style.mnras
def plot_calibration(levels, cov_bins, cov_pooled, k, save_path):
    """Empirical vs nominal coverage of the MC-Dropout intervals.

    cov_bins : (5, len(levels)) per bin;  cov_pooled : (len(levels),)."""
    fig, ax = plt.subplots(figsize=(COL_W, 4.6), constrained_layout=True)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Perfect calibration")
    ax.fill_between(levels, levels, cov_pooled, where=cov_pooled >= levels,
                    color="tab:green", alpha=0.2, lw=0, label="Under-confident")
    ax.fill_between(levels, levels, cov_pooled, where=cov_pooled < levels,
                    color="tab:red", alpha=0.2, lw=0, label="Over-confident")
    for i in range(len(k)):
        ax.plot(levels, cov_bins[i], lw=0.7, color=KCOLOURS[i], label=f"$k={k[i]:.3f}$")
    ax.plot(levels, cov_pooled, "k-o", ms=2, lw=1.0, label="All bins")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("Nominal coverage")
    ax.set_ylabel("Empirical coverage")
    # below the axes: at the size of the tick labels it would cover the curves
    leg = fig.legend(loc="outside lower center", ncol=2, columnspacing=0.8,
                     handlelength=1.2, labelspacing=0.25, frameon=False)
    for h in leg.legend_handles:          # the k-bin lines are thin on the plot
        if hasattr(h, "set_linewidth") and not hasattr(h, "get_paths"):
            h.set_linewidth(1.5)
    ax.grid(ls="dotted", lw=0.4)
    mnras_style.save(fig, save_path)
    plt.close(fig)


@mnras_style.mnras
def plot_learning_curve(lc, lc_seeds, save_path):
    """Test RMSE against the number of training simulations (3 seeds)."""
    fracs = sorted(lc, key=float)
    N = np.array([lc[f]["n_train"] for f in fracs], float)
    m = np.array([lc[f]["rmse_mean"] for f in fracs])
    s = np.array([lc[f]["rmse_std"] for f in fracs])
    fig, ax = plt.subplots(figsize=(COL_W, 3.0), constrained_layout=True)
    for pts in lc_seeds.values():
        ax.plot(*np.array(pts).T, "-", c="0.75", lw=0.6, zorder=1)
    ax.errorbar(N, m, yerr=s, fmt="ko-", ms=3, lw=1, capsize=2, zorder=3,
                label=r"mean $\pm$ std (3 seeds)")
    ax.plot([], [], c="0.75", lw=0.6, label="individual seeds")
    sec = ax.secondary_xaxis("top", functions=(lambda n: 100 * n / N[-1],
                                               lambda p: p * N[-1] / 100))
    sec.set_xlabel("Per cent of training set", fontsize=5.5)
    sec.tick_params(labelsize=5)
    sec.set_xticks([20, 40, 60, 80, 100])     # every 10 per cent collides at 12 pt
    ax.set_xlabel("Training simulations\n(incl. validation)", fontsize=5.5)
    ax.set_ylabel(r"Test RMSE [$\Delta^2_\times$]", fontsize=5.5)
    ax.tick_params(labelsize=5)
    ax.grid(ls="dotted", lw=0.4)
    ax.legend(fontsize=4.5)
    mnras_style.save(fig, save_path)
    plt.close(fig)


@mnras_style.mnras
def plot_sensitivity(S, k, save_path):
    """Heat map of S_ij; the dominant parameter in each bin is in bold."""
    fig, ax = plt.subplots(figsize=(COL_W, 3.0), constrained_layout=True)
    # pcolormesh rather than imshow, so the PDF stays fully vector
    im = ax.pcolormesh(np.arange(S.shape[1] + 1) - 0.5, np.arange(S.shape[0] + 1) - 0.5,
                       S, cmap="YlOrRd", edgecolors="face", lw=0)
    ax.invert_yaxis()                          # first parameter at the top, as imshow
    ax.set_yticks(range(3))
    ax.set_yticklabels([r"$M_{\rm h,min}$", r"$N_{\rm ion}$", r"$R_{\rm mfp}$"],
                       fontsize=5)
    ax.set_xticks(range(len(k)))
    ax.set_xticklabels([f"{x:.2f}" for x in k], fontsize=4.5)
    ax.set_xlabel(r"$k$ [Mpc$^{-1}$]", fontsize=5.5)
    for j in range(S.shape[0]):
        for i in range(S.shape[1]):
            ax.text(i, j, f"{S[j, i]:.0f}", ha="center", va="center", fontsize=4,
                    fontweight="bold" if j == np.argmax(S[:, i]) else "normal")
    # colour bar underneath, so the cells get the full width for their numbers
    cb = fig.colorbar(im, ax=ax, location="bottom", aspect=30, pad=0.02)
    cb.solids.set_rasterized(False)
    cb.locator = matplotlib.ticker.MaxNLocator(4)
    cb.update_ticks()
    cb.ax.tick_params(labelsize=4)
    cb.set_label(r"$\langle|\partial\Delta^2_\times/\partial\tilde\theta_j|\rangle_{\rm prior}$",
                 fontsize=4.5)
    mnras_style.save(fig, save_path)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
#  Sect. 5: MCMC
# ══════════════════════════════════════════════════════════════════════════════

@mnras_style.mnras
def plot_mcmc_trace(chain, truth, case, save_path, nburn, thin=1):
    """Walker traces, 3 stacked panels.  chain is (n/thin, nwalkers, 3)."""
    step = np.arange(chain.shape[0]) * thin / 1e3
    fig, axes = plt.subplots(3, 1, figsize=(COL_W, 5.0), sharex=True,
                             constrained_layout=True)
    for j, ax in enumerate(axes):
        ax.plot(step, chain[:, :, j], c="0.72", alpha=0.55, lw=0.2, rasterized=True)
        ax.plot(step, chain[:, :, j].mean(axis=1), c=f"C{j}", lw=0.8,
                label="Walker mean", zorder=4)
        ax.axhline(truth[j], c="r", lw=0.9, ls="--", label="Truth", zorder=5)
        ax.axvline(nburn / 1e3, c="k", lw=0.7, ls=":", label="Burn-in", zorder=5)
        ax.set_ylim(PRIOR_LO[j], PRIOR_HI[j])
        ax.set_ylabel(PARAM_LABELS[j])
        ax.locator_params(axis="y", nbins=3)
        ax.grid(ls="dotted", lw=0.3)
    axes[-1].set_xlabel(r"Step ($10^3$)")
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
                   fontsize=5, handlelength=1.2, columnspacing=0.8,
                   borderaxespad=0.2, frameon=False)
    fig.suptitle(f"MCMC trace — case {case}\ntruth = ("
                 + ", ".join(f"{v:.2f}" for v in truth) + ")", fontsize=6.5)
    mnras_style.save(fig, save_path)
    plt.close(fig)


def plot_mcmc_corner(flat, truth, case, save_path):
    """Corner plot with 16/50/84% quantiles; ranges are the samples' range
    plus 10% of the prior width, clipped to the prior."""
    pad = 0.1 * (PRIOR_HI - PRIOR_LO)
    ranges = []
    for j in range(flat.shape[1]):
        lo = max(flat[:, j].min() - pad[j], PRIOR_LO[j])
        hi = min(flat[:, j].max() + pad[j], PRIOR_HI[j])
        ranges.append((lo, hi) if hi - lo > 1e-6 else (PRIOR_LO[j], PRIOR_HI[j]))
    fig = corner.corner(flat, labels=PARAM_LABELS, truths=truth, truth_color="r",
                        quantiles=[0.16, 0.50, 0.84], show_titles=True,
                        title_fmt=".2f", smooth=1.0, range=ranges, max_n_ticks=2,
                        # left-aligned so the titles spill into the empty upper
                        # triangle instead of over the neighbouring panels
                        title_kwargs={"loc": "left"},
                        # room between the unrotated tick labels and axis labels
                        labelpad=0.08)
    for ax in fig.axes:                       # flat tick labels: 45 deg ones collide
        for lab in ax.get_xticklabels() + ax.get_yticklabels():
            lab.set_rotation(0)
            lab.set_ha("center")
        for lab in ax.get_yticklabels():
            lab.set_ha("right")
        if ax.get_ylabel():                   # clear of three-digit tick labels
            ax.yaxis.set_label_coords(-0.52, 0.5)
    fig.suptitle(f"Corner plot — case {case}", x=0.72, y=0.86)
    # printed at 0.49 \textwidth (case 1: \columnwidth, nearly the same)
    mnras_style.scale_fonts(fig, print_width=0.49 * TXT_W)
    fig.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


@mnras_style.mnras
def plot_ess(R, save_path):
    """Post-burn-in chain length in units of tau, and ESS, per case and parameter."""
    case = R["case"]
    ntau = (R["nsteps"] - R["nburn"])[:, None] / R["tau"]
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 4.8), sharex=True,
                             constrained_layout=True)
    for j, name in enumerate(PARAM_LABELS):
        dx = (j - 1) * 0.22
        for ax, v in ((axes[0], ntau[:, j]), (axes[1], R["ess"][:, j])):
            ax.plot(case + dx, v, MARKERS[j], ms=2.4, mew=0.4, mfc="none",
                    c=f"C{j}", label=name)
    axes[0].axhline(50, c="k", ls="--", lw=0.8)          # emcee: chain > 50 tau
    axes[1].axhline(100, c="k", ls="--", lw=0.8)         # ESS > 100
    for ax, ylabel, title in zip(
            axes, [r"$N_{\rm post}/\hat\tau$", "ESS"],
            [r"Chain length / $\hat\tau$", "Effective sample size"]):
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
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
    # no suptitle: the caption says what this is, and a long title overruns
    # the column width once the fonts are doubled
    mnras_style.save(fig, save_path)
    plt.close(fig)


@mnras_style.mnras
def plot_parameter_recovery(R, save_path):
    """Truth vs posterior median with 68% intervals, 3 stacked panels.
    Filled: truth in the 68% interval; open: in the 95% only; red: outside."""
    fig, axes = plt.subplots(3, 1, figsize=(COL_W, 6.4), constrained_layout=True)
    for j, (ax, name) in enumerate(zip(axes, PARAM_LABELS)):
        t, m = R["truth"][:, j], R["med"][:, j]
        ax.errorbar(t, m, yerr=[m - R["lo68"][:, j], R["hi68"][:, j] - m], fmt="none",
                    capsize=0, elinewidth=0.5, ecolor="steelblue", alpha=0.6, zorder=2)
        for i in range(len(t)):
            if R["in_68"][i, j]:
                kw = dict(mfc="steelblue", mec="steelblue")
            elif R["in_95"][i, j]:
                kw = dict(mfc="none", mec="steelblue")
            else:
                kw = dict(mfc="none", mec="crimson")
            ax.plot(t[i], m[i], "o", ms=2.2, mew=0.6, zorder=3, **kw)
        lo, hi = min(t.min(), m.min()), max(t.max(), m.max())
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
def plot_mcmc_coverage(levels, cov, n_cases, save_path):
    """Fraction of truths inside the central credible interval vs its level.
    The grey band is the central 95% range of a binomial(n_cases, level)
    proportion, i.e. the scatter expected from calibrated posteriors."""
    fig, ax = plt.subplots(figsize=(COL_W, 3.9), constrained_layout=True)
    ax.fill_between(levels, st.binom.ppf(0.025, n_cases, levels) / n_cases,
                    st.binom.ppf(0.975, n_cases, levels) / n_cases,
                    color="0.85", lw=0, label=f"binomial 95%, N={n_cases}")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    for j, name in enumerate(PARAM_LABELS):
        ax.plot(levels, cov[:, j], marker=MARKERS[j], ms=2.6, lw=0.9, mfc="none",
                mew=0.6, c=f"C{j}", label=name)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("Credible level", fontsize=7)
    ax.set_ylabel("Fraction of truths inside", fontsize=7)
    ax.tick_params(labelsize=5.5)
    ax.grid(ls="dotted", lw=0.4)
    # below the axes: at 12 pt it would cover the curves
    fig.legend(loc="outside lower center", ncol=2, frameon=False, handlelength=1.4,
               labelspacing=0.3, columnspacing=0.8)
    ax.set_title("Posterior coverage", fontsize=7, pad=3)
    mnras_style.save(fig, save_path)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
#  App. B: network size
# ══════════════════════════════════════════════════════════════════════════════

@mnras_style.mnras
def plot_network_grid(G, save_path, adopted=(6, 64)):
    """Validation MSE and test R^2 against N_u for each N_res (mean +- std over
    seeds); drawn at 0.8 \textwidth, as included in the paper."""
    nres = sorted({g["n_res"] for g in G.values()})
    fig, axes = plt.subplots(1, 2, figsize=(0.8 * TXT_W, 2.6), constrained_layout=True,
                             sharex=True)
    for c, nr in enumerate(nres):
        gs = sorted([g for g in G.values() if g["n_res"] == nr], key=lambda g: g["n_units"])
        x = np.array([g["n_units"] for g in gs]) + (c - 1.5) * 2.0   # fixed offset, no jitter
        for ax, key, scale in ((axes[0], "val", 1e3), (axes[1], "r2", 1.0)):
            ax.errorbar(x, [scale * g[f"{key}_mean"] for g in gs],
                        yerr=[scale * g[f"{key}_std"] for g in gs], fmt="o-", ms=2.5,
                        lw=0.8, capsize=1.5, color=f"C{c}", label=fr"$N_{{\rm res}}={nr}$")
    g0 = G.get(f"{adopted[0]}x{adopted[1]}")
    if g0:
        axes[0].plot(adopted[1], 1e3 * g0["val_mean"], "k*", ms=7, zorder=5, label="adopted")
        axes[1].plot(adopted[1], g0["r2_mean"], "k*", ms=7, zorder=5)
    axes[0].set_ylabel(r"Val. MSE (arcsinh) $\times10^{3}$", fontsize=6)
    axes[1].set_ylabel(r"Test $R^2$", fontsize=6)
    for ax in axes:
        ax.set_xticks(sorted({g["n_units"] for g in G.values()}))
        ax.set_xlabel(r"$N_u$", fontsize=6.5)
        ax.tick_params(labelsize=5)
        ax.grid(ls="dotted", lw=0.4)
    axes[0].legend(fontsize=4.5, loc="upper right")
    mnras_style.save(fig, save_path)
    plt.close(fig)
