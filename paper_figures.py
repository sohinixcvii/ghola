"""
Draw every figure in the paper from saved results (nothing is retrained or
re-sampled), into emulator_v2/figures/.

    conda activate cii_emu
    python paper_figures.py                    # all figures
    python paper_figures.py pred_vs_true ...   # only these
    python paper_figures.py --copy-to PATH/cross_emu_paper
                                               # also copy the figures to
                                               # PATH/figures and the two MCMC
                                               # tables to PATH/sections

Inputs (see README.md for the script that makes each):
    cross_model_v2_best.h5, history_v2.npy     train_v2.py
    results/validation/                        validation.py
    results/network_grid/summary.json          network_grid.py
    results/mcmc_v3/                           mcmc.py
    ../noise_forecast/v2/forecast_v2_perbin.csv  ../noise_forecast/v2/forecast_v2.py
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np

import plots as P
from emulator import DATA_DIR, FIG_DIR, HERE, HISTORY_PATH, RES_DIR, load_model, make_split, predict

NOISE_V2 = HERE.parent / "noise_forecast" / "v2"


def _validation():
    return json.loads((RES_DIR / "validation" / "validation.json").read_text())


def _test_predictions():
    s = make_split()
    return s, predict(load_model(), s.X_te, s.asn)


# ── one function per paper figure (file name = paper file name) ─────────────

def architecture(path):
    from architecture_fig import plot_architecture
    plot_architecture(str(path))


def training_loss(path):
    P.plot_training_loss(np.load(HISTORY_PATH, allow_pickle=True).item(), path)


def pred_vs_true(path):
    s, y_pred = _test_predictions()
    r2 = [r["r2"] for r in _validation()["point_metrics"]]
    P.plot_pred_vs_true(s.y_te, y_pred, s.k, r2, path)


def per_kbin_metrics(path):
    P.plot_per_kbin_metrics(_validation()["point_metrics"], path)


def relative_error_cdf(path):
    s, y_pred = _test_predictions()
    P.plot_relative_error_cdf(s.y_te, y_pred, s.k, path)


def standardised_residuals(path):
    z = np.load(RES_DIR / "validation" / "mc_dropout.npz")["z"]
    P.plot_standardised_residuals(z, np.array(_validation()["k"]), path)


def calibration_curve(path):
    from validation import COV_LEVELS, coverage_curve
    z = np.load(RES_DIR / "validation" / "mc_dropout.npz")["z"]
    cov_bins = np.array([coverage_curve(z[:, i]) for i in range(z.shape[1])])
    P.plot_calibration(COV_LEVELS, cov_bins, coverage_curve(z.ravel()),
                       np.array(_validation()["k"]), path)


def stability(path):
    S = json.loads((RES_DIR / "network_grid" / "summary.json").read_text())
    P.plot_learning_curve(S["learning_curve"], S["learning_curve_seeds"], path)


def sensitivity(path):
    v = _validation()
    P.plot_sensitivity(np.array(v["sensitivity"]["S"]), np.array(v["k"]), path)


def _mcmc_case(ci):
    from mcmc import MCMC_DIR, load_case
    return load_case(MCMC_DIR / f"case{ci:02d}.npz")


def mcmc_trace_case1(path):
    z = _mcmc_case(1)
    P.plot_mcmc_trace(z["chain"], z["truth"], 1, path, nburn=int(z["nburn"]),
                      thin=int(z["thin"]))


def _corner(ci):
    def f(path):
        z = _mcmc_case(ci)
        P.plot_mcmc_corner(z["flat"], z["truth"], ci, path)
    f.__name__ = f"mcmc_corner_case{ci}"
    return f


def mcmc_ess_tau(path):
    from mcmc import collect
    P.plot_ess(collect(), path)


def parameter_recovery(path):
    from mcmc import collect
    P.plot_parameter_recovery(collect(), path)


def mcmc_coverage(path):
    from mcmc import collect, coverage_table
    R = collect()
    levels, cov = coverage_table(R)
    P.plot_mcmc_coverage(levels, cov, len(R["case"]), path)


def fig_v2_sigma_sn(path):
    sys.path.insert(0, str(NOISE_V2))
    import plot_v2
    plot_v2.make_figure(out=Path(path))


def hpo_grid(path):
    S = json.loads((RES_DIR / "network_grid" / "summary.json").read_text())
    P.plot_network_grid(S["grid"], path)


# In order of appearance in the paper.
FIGURES = [architecture, training_loss, pred_vs_true, per_kbin_metrics,
           relative_error_cdf, standardised_residuals, calibration_curve,
           stability, sensitivity, mcmc_trace_case1, mcmc_ess_tau,
           _corner(0), _corner(4), _corner(1), parameter_recovery, mcmc_coverage,
           fig_v2_sigma_sn, hpo_grid, _corner(2), _corner(3)]
BY_NAME = {f.__name__: f for f in FIGURES}

# Generated tables that the paper \inputs (the other tables are typeset by
# hand; their rows are in results/tables/ for checking).
PAPER_TABLES = [RES_DIR / "mcmc_v3" / "table_mcmc_main.tex",
                RES_DIR / "mcmc_v3" / "table_mcmc_all.tex"]


# Figures that plot the test-set spectra themselves, so need ../data/ (not public;
# available on request). Every other figure is drawn from the saved results.
NEEDS_DATA = {"pred_vs_true", "relative_error_cdf"}


def have_data():
    return (DATA_DIR / "data_amp_total_silva").exists()


def make(names=None):
    """Draw the named figures (default: all) into figures/; return the paths written.

    Without ../data/, the figures in NEEDS_DATA are skipped with a message.
    """
    FIG_DIR.mkdir(exist_ok=True)
    done = []
    for name in names or BY_NAME:
        if name in NEEDS_DATA and not have_data():
            print(f"  skipped {name}: needs the simulation data in ../data/ (available on request)")
            continue
        BY_NAME[name](FIG_DIR / f"{name}.pdf")
        done.append(FIG_DIR / f"{name}.pdf")
    return done


def copy_to_paper(paper_dir, names=None):
    paper_dir = Path(paper_dir)
    for name in names or BY_NAME:
        shutil.copy(FIG_DIR / f"{name}.pdf", paper_dir / "figures" / f"{name}.pdf")
    for t in PAPER_TABLES:
        shutil.copy(t, paper_dir / "sections" / t.name)
    print(f"copied {len(names or BY_NAME)} figures and {len(PAPER_TABLES)} tables "
          f"to {paper_dir}")


if __name__ == "__main__":
    args = sys.argv[1:]
    dest = None
    if "--copy-to" in args:
        i = args.index("--copy-to")
        dest = args[i + 1]
        del args[i:i + 2]
    unknown = [a for a in args if a not in BY_NAME]
    if unknown:
        sys.exit(f"unknown figure(s) {unknown}; choose from {list(BY_NAME)}")
    make(args or None)
    if dest:
        copy_to_paper(dest, args or None)
