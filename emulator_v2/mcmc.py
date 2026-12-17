"""
MCMC parameter-recovery test (paper Sect. 5, App. C).

    conda activate cii_emu
    python mcmc.py                 # all 50 cases            (about 1-2 h)
    python mcmc.py --cases 1 3     # only these cases
    python mcmc.py --checks        # also rerun cases 0-4 with a second seed
                                   # and without the emulator covariance
    python mcmc.py --summary       # only rebuild summary.txt and the tables

Mock data are 50 test-set simulations, never seen in training:
cases 0-4 are the evenly spaced test indices used throughout the paper, and
cases 5-49 are drawn at random (seeded) from the rest of the test set.

Likelihood (eq:likelihood, eq:cov, eq:sigma_tot):  ln L = -1/2 r^T C^-1 r,  r = emu(theta) - d,
    C = diag(sigma_d^2) + C_emu,
    sigma_d,i = max(|d_i| / sqrt(N_i), 0.1 max_j |d_j|),
and C_emu the 5x5 covariance of the emulator's residuals on the 1391 test
simulations that are not MCMC cases.  The prior is flat over PRIOR (emulator.py).

Sampler: emcee, 24 walkers started uniformly over the prior; every case is
seeded, so a rerun gives the same chain.  10 000 steps (3 000 burn-in) by
default; cases 1 and 3, and any case whose post-burn-in chain is shorter than
50 autocorrelation times, run 60 000 steps (10 000 burn-in).

Output in results/mcmc_v3/: one caseNN.npz per case (chain thinned x10 +
diagnostics), setup.npz (case indices, C_emu), summary.txt, and the two
LaTeX tables the paper \\inputs (table_mcmc_main.tex, table_mcmc_all.tex).
"""

import argparse
import time

import emcee
import numpy as np
import tensorflow as tf

from emulator import (MHMIN_UNIT, PRIOR_HI, PRIOR_LO, RES_DIR, SEED,
                      load_model, make_split)

MCMC_DIR = RES_DIR / "mcmc_v3"

N_CASES = 50
N_WALKERS = 24
N_STEPS, N_BURN = 10_000, 3_000          # default chain
LONG = (60_000, 10_000)                  # long chain (nsteps, nburn)
ALWAYS_LONG = (1, 3)                     # the two hard cases of the paper
MIN_NTAU = 50                            # shorter chains (in tau_max) are rerun long
THIN = 10                                # thinning of the chains saved to disk
DATA_FLOOR = 0.1                         # sigma_d floor, fraction of max|d|
# Raw M_h,min values whose training rows do not match their stored spectra
# (see "Known data issues" in README.md); cases with these values are flagged.
FLAGGED_RAW_MHMIN = [10.0, 93.16, 134.74]


# ══════════════════════════════════════════════════════════════════════════════
#  Set-up
# ══════════════════════════════════════════════════════════════════════════════

def make_emulator(model, asn):
    """Deterministic emulator for standardised inputs, compiled once."""
    f = tf.function(lambda x: model(x, training=False),
                    input_signature=[tf.TensorSpec([None, 3], tf.float32)])
    scale = asn.scale_

    def emulate(X_scaled):
        return np.sinh(f(tf.constant(X_scaled, dtype=tf.float32)).numpy()) * scale
    return emulate


def select_cases(n_test, n_cases=N_CASES, seed=SEED):
    """Test-set indices of the MCMC cases (see module docstring)."""
    orig = np.unique(np.round(np.linspace(0, n_test - 1, 5)).astype(int))
    rest = np.setdiff1d(np.arange(n_test), orig)
    extra = np.random.default_rng(seed).choice(rest, n_cases - len(orig), replace=False)
    return np.concatenate([orig, np.sort(extra)])


def emulator_covariance(emulate, X_scaled, y):
    """Covariance and mean of the emulator residuals (prediction - truth)."""
    r = emulate(X_scaled) - y
    return np.cov(r.T), r.mean(axis=0)


def data_sigma(obs, nbins, floor=DATA_FLOOR):
    """Mock-data error per bin (eq:sigma_tot)."""
    return np.maximum(np.abs(obs) / np.sqrt(nbins), floor * np.max(np.abs(obs)))


def make_log_prob(emulate, param_scaler, obs, sigma_data, cov_emu=None):
    """Vectorised log-posterior for emcee (flat prior inside PRIOR_LO..PRIOR_HI).

    C_emu does not depend on theta, so ln det C is a constant and is dropped.
    cov_emu=None gives the data-only likelihood (used by the --checks run).
    """
    C = np.diag(sigma_data ** 2)
    if cov_emu is not None:
        C = C + cov_emu
    Cinv = np.linalg.inv(C)
    p_mean, p_std = param_scaler.mean_, param_scaler.scale_

    def log_prob(positions):
        out = np.full(len(positions), -np.inf)
        ok = np.all((positions >= PRIOR_LO) & (positions <= PRIOR_HI), axis=1)
        if ok.any():
            r = emulate((positions[ok] - p_mean) / p_std) - obs
            out[ok] = -0.5 * np.einsum("ni,ij,nj->n", r, Cinv, r)
        return out

    return log_prob


def case_settings(ci):
    return LONG if ci in ALWAYS_LONG else (N_STEPS, N_BURN)


# ══════════════════════════════════════════════════════════════════════════════
#  Sampling and diagnostics
# ══════════════════════════════════════════════════════════════════════════════

def run_chain(log_prob, nsteps, seed, nwalkers=N_WALKERS):
    """emcee from a uniform draw over the prior; starts and moves both seeded."""
    rng = np.random.default_rng(seed)
    p0 = PRIOR_LO + (PRIOR_HI - PRIOR_LO) * rng.random((nwalkers, 3))
    sampler = emcee.EnsembleSampler(nwalkers, 3, log_prob, vectorize=True)
    sampler.random_state = np.random.RandomState(seed).get_state()
    sampler.run_mcmc(p0, nsteps, progress=False)
    return sampler


def posterior_stats(flat, truth):
    """Median, 68/95% central intervals, coverage flags and the credible level
    of the truth, |2F - 1| with F the posterior CDF at the truth (0 at the
    median, 1 outside the sampled range)."""
    lo95, lo68, med, hi68, hi95 = np.percentile(flat, [2.5, 16, 50, 84, 97.5], axis=0)
    F = np.array([np.mean(flat[:, j] <= truth[j]) for j in range(flat.shape[1])])
    return dict(med=med, lo68=lo68, hi68=hi68, lo95=lo95, hi95=hi95,
                in_68=(truth >= lo68) & (truth <= hi68),
                in_95=(truth >= lo95) & (truth <= hi95),
                cred_level=np.abs(2 * F - 1))


def diagnostics(sampler, nburn, truth, nwalkers=N_WALKERS):
    """tau, ESS, acceptance and posterior statistics.

    The statistics use the post-burn-in chain thinned by THIN, i.e. exactly the
    samples saved to disk, so anything recomputed from the files matches.
    """
    chain = sampler.get_chain()                          # (nsteps, nwalkers, 3)
    nsteps = chain.shape[0]
    tau = emcee.autocorr.integrated_time(chain[nburn:], quiet=True)
    # ESS = (N_steps - N_burn) N_walkers / tau (eq:ess); emcee's tau is
    # already 1 + 2 sum rho_k.
    ess = (nsteps - nburn) * nwalkers / np.maximum(tau, 1.0)
    flat = chain[nburn::THIN].reshape(-1, 3)
    return dict(tau=tau, ess=ess, acc=float(np.mean(sampler.acceptance_fraction)),
                n_tau=(nsteps - nburn) / np.max(tau), nsteps=nsteps, nburn=nburn,
                chain=chain, flat=flat, **posterior_stats(flat, truth))


def save_case(path, d, truth, idx, obs, sigma_data, seed, flagged):
    np.savez_compressed(
        path, chain_thin=d["chain"][::THIN].astype(np.float32),
        thin=THIN, nsteps=d["nsteps"], nburn=d["nburn"],
        truth=truth, test_index=idx, obs=obs, sigma_data=sigma_data,
        seed=seed, flagged=flagged, tau=d["tau"], ess=d["ess"], acc=d["acc"],
        **{k: d[k] for k in ("med", "lo68", "hi68", "lo95", "hi95",
                             "in_68", "in_95", "cred_level")})


def load_case(path):
    """Inverse of save_case; adds 'chain' (thinned, float) and 'flat'
    (post-burn-in samples)."""
    z = dict(np.load(path))
    z["chain"] = z["chain_thin"].astype(float)
    z["flat"] = z["chain"][int(z["nburn"]) // int(z["thin"]):].reshape(-1, 3)
    return z


def run_suite(out_dir=MCMC_DIR, cases=None, use_emu_err=True, seed_offset=0):
    """Run the recovery test and save one .npz per case in out_dir.

    cases       : case numbers to run (default: all N_CASES)
    use_emu_err : include C_emu in the likelihood
    seed_offset : added (x1000) to every case's seed, for the seed check
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    s = make_split()
    emulate = make_emulator(load_model(), s.asn)
    idx_all = select_cases(len(s.X_te))
    cases = range(len(idx_all)) if cases is None else cases

    keep = np.setdiff1d(np.arange(len(s.X_te)), idx_all)
    cov_emu, mean_emu = emulator_covariance(emulate, s.X_te[keep], s.y_te[keep])
    np.savez(out_dir / "setup.npz", test_indices=idx_all, cov_emu=cov_emu,
             mean_emu=mean_emu, n_cov=len(keep), use_emu_err=use_emu_err,
             seed_offset=seed_offset)
    print(f"C_emu from {len(keep)} test simulations: "
          f"sigma_emu = {np.round(np.sqrt(np.diag(cov_emu)), 2)}")

    theta_te = s.theta_te
    flagged = np.isin(np.round(theta_te[:, 0] / MHMIN_UNIT, 2), FLAGGED_RAW_MHMIN)

    for ci in cases:
        idx = idx_all[ci]
        truth, obs = theta_te[idx], s.y_te[idx]
        sig = data_sigma(obs, s.nbins)
        nsteps, nburn = case_settings(ci)
        seed = SEED + 1000 * seed_offset + ci
        logp = make_log_prob(emulate, s.param_scaler, obs, sig,
                             cov_emu if use_emu_err else None)
        t = time.time()
        d = diagnostics(run_chain(logp, nsteps, seed), nburn, truth)
        if d["n_tau"] < MIN_NTAU and nsteps < LONG[0]:
            # emcee's rule of thumb is a chain longer than 50 tau; rerun long
            # with the same seed (the first nsteps steps are reproduced).
            nsteps, nburn = LONG
            d = diagnostics(run_chain(logp, nsteps, seed), nburn, truth)
        save_case(out_dir / f"case{ci:02d}.npz", d, truth, idx, obs, sig, seed,
                  bool(flagged[idx]))
        print(f"case {ci:2d} (test {idx:4d}): {nsteps} steps, tau = {np.round(d['tau'])}, "
              f"chain = {d['n_tau']:.0f} tau_max, acc = {d['acc']:.2f}, "
              f"in 68% {d['in_68']}, {time.time() - t:.0f} s", flush=True)


# ══════════════════════════════════════════════════════════════════════════════
#  Summary and tables
# ══════════════════════════════════════════════════════════════════════════════

def collect(out_dir=MCMC_DIR):
    """Stack every caseNN.npz in out_dir into arrays (one row per case)."""
    files = sorted(out_dir.glob("case*.npz"))
    zs = [dict(np.load(f)) for f in files]
    keys = ("truth", "med", "lo68", "hi68", "lo95", "hi95", "in_68", "in_95",
            "cred_level", "tau", "ess", "acc", "nsteps", "nburn", "flagged",
            "test_index", "sigma_data", "obs")
    R = {k: np.array([z[k] for z in zs]) for k in keys}
    R["case"] = np.array([int(f.stem[4:6]) for f in files])
    R["n_tau"] = (R["nsteps"] - R["nburn"]) / R["tau"].max(axis=1)
    return R


def coverage_table(R, levels=np.linspace(0.05, 0.95, 19)):
    """Fraction of cases whose truth lies inside the central interval of each
    credible level, per parameter: (len(levels), 3)."""
    cl = R["cred_level"]
    return levels, np.array([[np.mean(cl[:, j] <= a) for j in range(3)] for a in levels])


def write_summary(R, path, use_emu_err=True):
    n = len(R["case"])
    lines = [f"MCMC summary ({n} cases; prior start; seeded; emulator covariance "
             f"{'in' if use_emu_err else 'NOT in'} likelihood)", "=" * 70]
    for name, m in (("all cases", np.ones(n, bool)), ("unflagged cases", ~R["flagged"])):
        k = m.sum()
        lines += [f"\n{name} (N={k})",
                  f"  per-param in 68%: {np.round(R['in_68'][m].mean(0), 3)}  "
                  f"(all params: {R['in_68'][m].mean():.3f})",
                  f"  per-param in 95%: {np.round(R['in_95'][m].mean(0), 3)}  "
                  f"(all params: {R['in_95'][m].mean():.3f})",
                  f"  joint (all 3) in 68%: {R['in_68'][m].all(1).sum()}/{k}   "
                  f"in 95%: {R['in_95'][m].all(1).sum()}/{k}"]
    lines += ["", f"tau range {R['tau'].min():.0f}-{R['tau'].max():.0f} steps;"
              f" ESS range {R['ess'].min():.0f}-{R['ess'].max():.0f};"
              f" chain/tau_max range {R['n_tau'].min():.0f}-{R['n_tau'].max():.0f};"
              f" cases with chain < {MIN_NTAU} tau_max: "
              f"{list(R['case'][R['n_tau'] < MIN_NTAU])}",
              f"acceptance {R['acc'].min():.2f}-{R['acc'].max():.2f}", "",
              f"{'case':>4} {'idx':>5} {'flag':>4} {'steps':>6} "
              f"{'tau_max':>7} {'ESSmin':>6}  truth -> median [68%]  in68 in95"]
    for i in range(n):
        ci_txt = " ".join(f"{t:.3g}->{m:.3g}[{a:.3g},{b:.3g}]" for t, m, a, b in
                          zip(R["truth"][i], R["med"][i], R["lo68"][i], R["hi68"][i]))
        lines.append(f"{R['case'][i]:>4} {R['test_index'][i]:>5} "
                     f"{'*' if R['flagged'][i] else '':>4} {R['nsteps'][i]:>6} "
                     f"{R['tau'][i].max():>7.0f} {R['ess'][i].min():>6.0f}  "
                     f"{ci_txt}  {''.join('Y' if v else '.' for v in R['in_68'][i])} "
                     f"{''.join('Y' if v else '.' for v in R['in_95'][i])}")
    path.write_text("\n".join(lines) + "\n")
    print(f"wrote {path}")


def _pm(m, lo, hi, fmt):
    return f"${m:{fmt}}^{{+{hi - m:{fmt}}}}_{{-{m - lo:{fmt}}}}$"


def write_latex_tables(R, out_dir=MCMC_DIR):
    """table_mcmc_main.tex (cases 0-4 + all cases; tab:mcmc_summary) and
    table_mcmc_all.tex (every case; tab:mcmc_all), each a complete tabular."""
    fmts = (".2f", ".0f", ".1f")
    yes = lambda b: r"\checkmark" if b else r"$\times$"
    n = len(R["case"])
    rows = []
    for i in range(min(5, n)):
        rows.append(
            f"        {R['case'][i]} & {R['nsteps'][i]} & {R['tau'][i].mean():.0f} & "
            f"{R['ess'][i].mean():.0f} & "
            + " & ".join(_pm(R["med"][i, j], R["lo68"][i, j], R["hi68"][i, j], fmts[j])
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
    (out_dir / "table_mcmc_main.tex").write_text(
        "% generated by emulator_v2/mcmc.py (write_latex_tables)\n"
        + "\n".join(head + rows + [r"    \bottomrule", r"\end{tabular}"]) + "\n")

    amp = np.abs(R["obs"]).max(axis=1)
    width = PRIOR_HI - PRIOR_LO
    edge = ((np.abs(R["truth"] - PRIOR_LO) < 0.01 * width)
            | (np.abs(R["truth"] - PRIOR_HI) < 0.01 * width))
    rows = []
    for i in range(n):
        # a: flagged training row; b: near-zero spectrum; c: truth on a prior edge
        note = "".join([r"$^{a}$" if R["flagged"][i] else "",
                        r"$^{b}$" if amp[i] < 10 else "",
                        r"$^{c}$" if edge[i].any() else ""])
        cells = []
        for j in range(3):
            # dagger: outside the 68% interval; double dagger: outside the 95%
            mark = "" if R["in_68"][i, j] else ("$^{\\dagger}$" if R["in_95"][i, j]
                                                 else "$^{\\ddagger}$")
            cells.append(f"{R['truth'][i, j]:{fmts[j]}} & "
                         + _pm(R["med"][i, j], R["lo68"][i, j], R["hi68"][i, j], fmts[j])
                         + mark)
        rows.append(f"        {R['case'][i]}{note} & {amp[i]:.1f} & " + " & ".join(cells)
                    + f" & {R['tau'][i].max():.0f} & {R['n_tau'][i]:.0f} \\\\")
    head = [r"\begin{tabular}{lrcccccccr}", r"    \toprule",
            r"    Case & $\max|d|$ & $\Mhmin^{\rm true}$ & $\Mhmin$",
            r"         & $\Nion^{\rm true}$ & $\Nion$",
            r"         & $\Rmfp^{\rm true}$ & $\Rmfp$",
            r"         & $\hat{\tau}_{\max}$ & $N_{\rm post}/\hat{\tau}_{\max}$ \\",
            r"    \midrule"]
    (out_dir / "table_mcmc_all.tex").write_text(
        "% generated by emulator_v2/mcmc.py (write_latex_tables)\n"
        + "\n".join(head + rows + [r"    \bottomrule", r"\end{tabular}"]) + "\n")
    print(f"wrote {out_dir}/table_mcmc_main.tex and table_mcmc_all.tex")


def summarise(out_dir=MCMC_DIR, tables=True):
    R = collect(out_dir)
    setup = out_dir / "setup.npz"
    use_emu = bool(np.load(setup)["use_emu_err"]) if setup.exists() else True
    write_summary(R, out_dir / "summary.txt", use_emu)
    if tables:
        write_latex_tables(R, out_dir)
    return R


# ══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=int, nargs="+", help="run only these case numbers")
    ap.add_argument("--checks", action="store_true",
                    help="also rerun cases 0-4 with a second seed (seed2/) and "
                         "without the emulator covariance (noemu/)")
    ap.add_argument("--summary", action="store_true",
                    help="only rebuild summary.txt and the LaTeX tables")
    ap.add_argument("--out", default=str(MCMC_DIR), help="output folder")
    a = ap.parse_args()
    from pathlib import Path
    out = Path(a.out)

    if not a.summary:
        run_suite(out, cases=a.cases)
    summarise(out)
    if a.checks:
        for sub, kw in (("seed2", dict(seed_offset=1)), ("noemu", dict(use_emu_err=False))):
            print(f"\n[check: {sub}]")
            if not a.summary:
                run_suite(out / sub, cases=range(5), **kw)
            summarise(out / sub, tables=False)


if __name__ == "__main__":
    main()
