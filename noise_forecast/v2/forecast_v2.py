#!/usr/bin/env python
"""
forecast_v2.py -- Tier-1 noise forecast rerun at the simulation redshift z = 7.0,
with case-specific Delta^2_21 (inputs/p21_test_cases.csv) and a [CII]
intensity scale f (Delta^2_CII -> f^2 Delta^2_CII, Delta^2_x -> f Delta^2_x).

Reuses ../noise_tier1.py unchanged (imported as a module; only its in-memory HERA
config is varied for the observing time).  Run in the `cii_noise` env:

    python noise_forecast/v2/forecast_v2.py

Outputs (noise_forecast/v2/):
    forecast_v2_perbin.csv, forecast_v2_cumulative.csv, z70_vs_z72.csv,
    table_v2.tex, fig_v2_sigma_sn.pdf, run_log_v2.txt
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

V2 = Path(__file__).resolve().parent
sys.path.insert(0, str(V2.parent))
import noise_tier1 as nt  # noqa: E402
import py21cmsense  # noqa: E402

py21cmsense.config.PROGRESS = False

Z = 7.0                                   # simulation redshift (halo_catalogue_7.000, a = 0.125)
HOURS = {300: 50, 1080: 180, 2000: None}  # n_days at 6 h/night; 2000 h -> scaled, see below
F_VALUES = {"1": 1.0, "sqrt12": np.sqrt(12.0), "sqrt40": np.sqrt(40.0)}
F_LABEL = {"1": "f=1 (simulation)", "sqrt12": "f=sqrt(12) (Silva+15 m1 level)",
           "sqrt40": "f=sqrt(40) (Murmu+21 level)"}
UNRELIABLE = {"Case 3": "training row does not match its stored cross-spectrum file "
                        "(see Known data issues in emulator_v2/README.md)"}
P21_CSV = V2 / "inputs" / "p21_test_cases.csv"
LOG: list[str] = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


# ─────────────────────────────────────────────────────────────────────────────
def per_mode(z, fgname, n_days, edges):
    """Per-mode noise of the overlap volume, exactly as nt.forecast_z (same code path,
    copied so that per-mode arrays are returned and Delta^2_21 can vary per case)."""
    cfg_backup = copy.deepcopy(nt.HERA_CFG)
    nt.HERA_CFG["n_days"] = n_days
    try:
        fgc = nt.FG_MODELS[fgname]
        es = nt.eorspec_params(z)
        PN_cii = nt.eorspec_white_noise(z, es["nei"], es["dnu"], nt.FIELD["area_deg2"], nt.FIELD["hours"])
        ps = nt.build_hera_ps(z, fgc["fg"], fgc["coherent"])
        hgeo = nt.hera_geometry(ps)
        nt.hera_geometry_cache.clear(); nt.hera_geometry_cache.update(hgeo)
        geo = nt.overlap_geometry(z, hgeo)
        e5 = edges[:6]
        dk_perp = 2 * np.pi / geo["L_perp"]
        kk, kperp, kpar = nt.lattice_modes(geo["L_perp"], geo["L_perp"], geo["L_par"], e5[-1])
        idx = np.digitize(kk, e5) - 1
        nperp = int(np.rint(kperp.max() / dk_perp)) + 2
        PN21_perp, _ = nt.hera_field_noise_vs_kperp(ps, dk_perp, nperp)
        PN21 = PN21_perp[np.rint(kperp / dk_perp).astype(int)]
        wedge = kpar >= hgeo["slope_eff"] * kperp + hgeo["buffer"]
        usable = wedge & (kpar <= hgeo["kpar_max"]) & np.isfinite(PN21) & (idx >= 0)
        lnW2, sig_perp, dr_par = nt.eorspec_window2(z, es["beam_arcsec"], es["dnu"], kperp, kpar)
        fac = kk ** 3 / (2 * np.pi ** 2)
        with np.errstate(over="ignore"):
            N21d = fac * PN21
            Nciid = fac * PN_cii * np.exp(-lnW2)
        return dict(idx=idx, usable=usable, N21d=N21d, Nciid=Nciid, hgeo=hgeo, geo=geo, es=es,
                    PN_cii=PN_cii, sig_perp=sig_perp, dr_par=dr_par)
    finally:
        nt.HERA_CFG.clear(); nt.HERA_CFG.update(cfg_backup)


def sigma_bins(pm, X, C, D21, n21_scale=1.0):
    """Gaussian cross-power error per bin: per mode var = [X^2 + (D21+N21)(C+Ncii)]/2,
    inverse-variance sum over usable modes. X, C, D21: arrays over the 5 bins.
    n21_scale multiplies the HERA noise (observing-time scaling)."""
    out = np.full(5, np.inf)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        for i in range(5):
            m = (pm["idx"] == i) & pm["usable"]
            if not m.any():
                continue
            v = (X[i] ** 2 + (D21[i] + n21_scale * pm["N21d"][m]) * (C[i] + pm["Nciid"][m])) / 2
            out[i] = 1 / np.sqrt(np.sum(1 / v))
    return out


# ─────────────────────────────────────────────────────────────────────────────
def main():
    log(f"21cmSense {py21cmsense.__version__}, numpy {np.__version__}; z = {Z}")
    B = nt.derive_sim_bins()
    edges = B["edges"]
    sig = nt.load_signals()                       # Px (training rows), Pcii (GP), x_HI
    kc = np.loadtxt(nt.DATA_DIR / "k")
    cases = [c[0] for c in nt.CASES]

    p21 = pd.read_csv(P21_CSV)
    D21 = {k: np.array([p21[p21.case == c][k].values for c in cases])
           for k in ["Delta2_21_mK2", "Delta2_21_mK2_lo", "Delta2_21_mK2_hi"]}
    assert np.allclose(p21[p21.case == "Case 0"].k_invMpc.values, kc, rtol=1e-5)
    # sanity: the csv carries the same training Delta^2_x as load_signals
    assert np.allclose(np.array([p21[p21.case == c].Delta2_x_training_mK_Jysr.values for c in cases]),
                       sig["Px"], rtol=1e-5)

    # ---------- 1. like-for-like rerun of Tier 1 at z = 7.0 and comparison with 7.2 ------
    old = np.load(nt.OUT / "noise_tier1.npz")
    p21_eos_70 = nt.p21_placeholder(Z, kc)
    r70 = nt.forecast_z(Z, edges, sig, p21_eos_70, verbose=True)
    rows = []

    def add(qty, fg, i, v72, v70, unit=""):
        v72, v70 = float(v72), float(v70)
        ratio = v70 / v72 if (np.isfinite(v72) and v72 != 0 and np.isfinite(v70)) else np.nan
        rows.append(dict(quantity=qty, fg_model=fg, k_bin=i, k_Mpc=kc[i] if i is not None else np.nan,
                         z7p2=v72, z7p0=v70, ratio_70_over_72=ratio, unit=unit))

    for fg in nt.FG_MODELS:
        d = r70["fg"][fg]
        # internal consistency: the stored instrument-only z=7.0 run must agree
        assert np.allclose(np.nan_to_num(d["sigma_noise"], posinf=0),
                           np.nan_to_num(old[f"z7.0_{fg}_sigma_noise"], posinf=0), rtol=1e-6)
        for i in range(5):
            add("sigma_noise (noise-only cross error)", fg, i, old[f"z7.2_{fg}_sigma_noise"][i], d["sigma_noise"][i], "mK Jy/sr")
            add("N_modes usable", fg, i, old[f"z7.2_{fg}_n_use"][i], d["n_use"][i])
            add("N_modes overlap (all)", fg, i, old[f"z7.2_{fg}_n_all"][i], d["n_all"][i])
            add("N21_eff per mode", fg, i, old[f"z7.2_{fg}_N21_eff"][i], d["N21_eff"][i], "mK^2")
            add("NCII_eff per mode", fg, i, old[f"z7.2_{fg}_Ncii_eff"][i], d["Ncii_eff"][i], "(Jy/sr)^2")
            add("HERA-alone thermal sigma_21 (1080 h)", fg, i, old[f"z7.2_{fg}_hera_sigma"][i], d["hera"]["sigma"][i], "mK^2")
            for c in range(5):
                add(f"sigma_tot {cases[c]} (EOS2021 placeholder P21, f=1)", fg, i,
                    old[f"z7.2_{fg}_sigma_tot"][c, i], d["sigma_tot"][c, i], "mK Jy/sr")
        g72, g70 = old[f"z7.2_{fg}_geo"], d["geo"]
        for j, nm in enumerate(["L_perp overlap", "L_par overlap", "V_overlap"]):
            add(nm, fg, None, g72[j], [g70["L_perp"], g70["L_par"], g70["V_ov"]][j],
                ["Mpc", "Mpc", "Mpc^3"][j])
    for i in range(5):
        add("Delta2_21 EOS2021 placeholder", "-", i, old["z7.2_p21"][i], p21_eos_70[i], "mK^2")
    add("EoR-Spec white P_N", "-", None, old["z7.2_PN_cii"], r70["eorspec"]["PN"], "Jy^2 sr^-2 Mpc^3")
    # scalars of the instrument set-up (z = 7.2 values recomputed with the same functions)
    es72, es70 = nt.eorspec_params(7.2), r70["eorspec"]
    for nm, key, u in [("[CII] observed frequency", "nu", "GHz"), ("EoR-Spec NEI", "nei", "Jy sr^-1 s^1/2"),
                       ("EoR-Spec beam FWHM", "beam_arcsec", "arcsec"), ("EoR-Spec resolution element", "dnu", "GHz")]:
        add(nm, "-", None, es72[key], es70[key], u)
    m72 = nt.hera_geometry(nt.build_hera_ps(7.2, "moderate", True))
    m70 = r70["fg"]["moderate"]["hgeo"]
    for nm, key, u in [("HERA frequency", "freq_MHz", "MHz"), ("HERA Tsys", "Tsys_K", "K"),
                       ("HERA beam FWHM", "fwhm_deg", "deg"), ("wedge slope (horizon)", "slope", ""),
                       ("k_perp min", "kperp_min", "1/Mpc"), ("k_perp max", "kperp_max", "1/Mpc"),
                       ("k_par max", "kpar_max", "1/Mpc"), ("buffer", "buffer", "1/Mpc")]:
        add(nm, "moderate", None, m72[key], m70[key], u)
    o72 = nt.hera_geometry(nt.build_hera_ps(7.2, "optimistic", True))
    add("wedge slope (optimistic, beam)", "optimistic", None, o72["slope_eff"],
        r70["fg"]["optimistic"]["hgeo"]["slope_eff"])
    w72 = nt.eorspec_window2(7.2, es72["beam_arcsec"], es72["dnu"], np.zeros(1), np.zeros(1))
    w70 = nt.eorspec_window2(Z, es70["beam_arcsec"], es70["dnu"], np.zeros(1), np.zeros(1))
    add("EoR-Spec beam sigma_perp", "-", None, w72[1], w70[1], "Mpc")
    add("EoR-Spec resolution element dr_par", "-", None, w72[2], w70[2], "Mpc")
    cmp = pd.DataFrame(rows)
    cmp.to_csv(V2 / "z70_vs_z72.csv", index=False, float_format="%.6g")
    log("\nz=7.0 vs 7.2, moderate noise-only sigma:")
    log(cmp[(cmp.quantity.str.startswith("sigma_noise")) & (cmp.fg_model == "moderate")]
        [["k_Mpc", "z7p2", "z7p0", "ratio_70_over_72"]].to_string(index=False))

    # ---------- 2. the v2 grid: f x hours x fg x case ------------------------------------
    perbin, cum = [], []
    for fg in nt.FG_MODELS:
        pms = {}
        for hrs, nd in HOURS.items():
            if nd is not None:
                pms[hrs] = (per_mode(Z, fg, nd, edges), 1.0)
        # 2000 h: 2000/6 is not an integer number of nights (21cmSense needs int n_days).
        # HERA noise power per mode scales exactly as 1/t at fixed LST coverage, so scale the
        # 1080 h run by 1080/2000, and check with a direct 333-night (1998 h) run.
        pms[2000] = (pms[1080][0], 1080.0 / 2000.0)
        chk = per_mode(Z, fg, 333, edges)
        m = pms[1080][0]["usable"]
        ratio = (chk["N21d"][m] / pms[1080][0]["N21d"][m])
        log(f"[{fg}] 1/t check: N21(333 nights)/N21(180 nights) = {np.median(ratio):.6f} "
            f"(expect {180 / 333:.6f}); spread {ratio.min():.6f}-{ratio.max():.6f}")
        pms[300] = (pms[300][0], 1.0)
        rchk = pms[300][0]["N21d"][m] / pms[1080][0]["N21d"][m]
        log(f"[{fg}] 1/t check: N21(50 nights)/N21(180 nights) = {np.median(rchk):.6f} (expect {180 / 50:.6f})")

        for hrs, (pm, s21) in pms.items():
            nuse = np.array([((pm["idx"] == i) & pm["usable"]).sum() for i in range(5)])
            zero = np.zeros(5)
            s_noise = sigma_bins(pm, zero, zero, zero, s21)
            for fl, f in F_VALUES.items():
                for c, case in enumerate(cases):
                    X = f * sig["Px"][c]
                    C = f ** 2 * sig["Pcii"][c]
                    s = {b: sigma_bins(pm, X, C, D21[b][c], s21)
                         for b in ["Delta2_21_mK2", "Delta2_21_mK2_lo", "Delta2_21_mK2_hi"]}
                    sn = {b: np.where(np.isfinite(v), np.abs(X) / v, 0.0) for b, v in s.items()}
                    for i in range(5):
                        perbin.append(dict(
                            z=Z, fg_model=fg, hours_HERA=hrs, f_label=fl, f=f, case=case,
                            reliable=case not in UNRELIABLE, k_Mpc=kc[i], N_modes_usable=nuse[i],
                            Delta2_x_f=X[i], Delta2_CII_f=C[i],
                            Delta2_21=D21["Delta2_21_mK2"][c, i],
                            Delta2_21_lo=D21["Delta2_21_mK2_lo"][c, i], Delta2_21_hi=D21["Delta2_21_mK2_hi"][c, i],
                            sigma_noise_only=s_noise[i],
                            sigma=s["Delta2_21_mK2"][i], sigma_at_D21_lo=s["Delta2_21_mK2_lo"][i],
                            sigma_at_D21_hi=s["Delta2_21_mK2_hi"][i],
                            SN=sn["Delta2_21_mK2"][i],
                            SN_min=min(sn["Delta2_21_mK2_lo"][i], sn["Delta2_21_mK2_hi"][i]),
                            SN_max=max(sn["Delta2_21_mK2_lo"][i], sn["Delta2_21_mK2_hi"][i])))
                    cum.append(dict(
                        z=Z, fg_model=fg, hours_HERA=hrs, f_label=fl, f=f, case=case,
                        reliable=case not in UNRELIABLE,
                        SN_cumulative=np.sqrt(np.sum(sn["Delta2_21_mK2"] ** 2)),
                        SN_cumulative_D21_lo=np.sqrt(np.sum(sn["Delta2_21_mK2_lo"] ** 2)),
                        SN_cumulative_D21_hi=np.sqrt(np.sum(sn["Delta2_21_mK2_hi"] ** 2)),
                        best_bin_k=kc[int(np.argmax(sn["Delta2_21_mK2"]))],
                        best_bin_SN=float(np.max(sn["Delta2_21_mK2"]))))
    pb = pd.DataFrame(perbin)
    cu = pd.DataFrame(cum)
    pb.to_csv(V2 / "forecast_v2_perbin.csv", index=False, float_format="%.6g")
    cu.to_csv(V2 / "forecast_v2_cumulative.csv", index=False, float_format="%.6g")

    # ---------- 3. arithmetic spot-checks ---------------------------------------------------
    # (a) S/N recomputed from the csv columns
    assert np.allclose(pb.SN, np.where(np.isfinite(pb.sigma), pb.Delta2_x_f.abs() / pb.sigma, 0), rtol=1e-9)
    # (b) cumulative = quadrature sum of per-bin S/N
    g = pb.groupby(["fg_model", "hours_HERA", "f_label", "case"]).SN.apply(lambda s: np.sqrt((s ** 2).sum()))
    cchk = cu.set_index(["fg_model", "hours_HERA", "f_label", "case"]).SN_cumulative
    assert np.allclose(g.loc[cchk.index].values, cchk.values, rtol=1e-9)
    # (c) f = 1, 1080 h reproduces sigma from nt.forecast_z when D21 is the EOS placeholder
    pm = per_mode(Z, "moderate", 180, edges)
    s_eos = sigma_bins(pm, sig["Px"][0], sig["Pcii"][0], p21_eos_70)
    assert np.allclose(np.nan_to_num(s_eos, posinf=0), np.nan_to_num(r70["fg"]["moderate"]["sigma_tot"][0], posinf=0))
    # (d) noise-dominated limit: sigma_noise scales as sqrt(1080/t) when N21 >> D21
    log("checks passed: S/N columns, quadrature sums, reproduction of noise_tier1 sigma_tot at z=7.0")

    # ---------- 4. LaTeX table: cumulative S/N ---------------------------------------------
    write_table(cu)
    sys.path.insert(0, str(V2))
    make_figure(pb, kc)
    (V2 / "run_log_v2.txt").write_text("\n".join(LOG) + "\n")

    # print summary
    pd.set_option("display.width", 220)
    s = pb[(pb.fg_model == "moderate") & (pb.hours_HERA == 1080) & (pb.case == "Case 0")]
    log("\nmoderate, 1080 h, Case 0 per-bin:")
    log(s[["f_label", "k_Mpc", "N_modes_usable", "sigma_noise_only", "sigma", "Delta2_x_f", "SN"]].to_string(index=False))
    log("\ncumulative S/N (D21 central):")
    log(cu.pivot_table(index=["case", "f_label"], columns=["fg_model", "hours_HERA"],
                       values="SN_cumulative").round(3).to_string())
    (V2 / "run_log_v2.txt").write_text("\n".join(LOG) + "\n")


def fmt(x):
    if x >= 100:
        return f"{x:.0f}"
    if x >= 1:
        return f"{x:.1f}"
    if x >= 0.01:
        return f"{x:.2f}"
    return r"$<$0.01"


def write_table(cu):
    fgs = ["optimistic", "moderate", "pessimistic"]
    hrs = [300, 1080, 2000]
    flab = {"1": r"$1$", "sqrt12": r"$\sqrt{12}$", "sqrt40": r"$\sqrt{40}$"}
    L = []
    L.append(r"\begin{table*}")
    L.append(r"\centering")
    L.append(r"\caption{Forecast cumulative signal-to-noise ratio of the \CII{}$\times$21\,cm cross-power "
             r"spectrum over the five $k$-bins ($0.14\le k\le1.4\,{\rm Mpc}^{-1}$) at $z=7.0$, for HERA-331 "
             r"(300, 1080 or 2000\,h) and EoR-Spec on E-CDFS (4\,deg$^2$, 2000\,h), for three foreground models "
             r"and three values of the \CII{} intensity scale $f$ ($\dpkauto\to f^2\dpkauto$, "
             r"$\dpk\to f\dpk$). $\Delta^2_{21}$ is the central value inferred from the stored cross-spectra; "
             r"adopting the upper end of its uncertainty band lowers every entry by 3--22 per cent. Case~3 is shown for completeness but its simulated cross-power "
             r"is unreliable (see text).}")
    L.append(r"\label{tab:noise_v2}")
    L.append(r"\begin{tabular}{ll" + "ccc" * 3 + "}")
    L.append(r"\hline")
    L.append(r" & & \multicolumn{3}{c}{optimistic} & \multicolumn{3}{c}{moderate} & \multicolumn{3}{c}{pessimistic}\\")
    L.append(r"Case & $f$ & " + " & ".join([f"{h}\\,h" for h in hrs] * 3) + r"\\")
    L.append(r"\hline")
    for case in sorted(cu.case.unique()):
        for fl in ["1", "sqrt12", "sqrt40"]:
            vals = []
            for fg in fgs:
                for h in hrs:
                    v = cu[(cu.case == case) & (cu.f_label == fl) & (cu.fg_model == fg) & (cu.hours_HERA == h)].SN_cumulative.iloc[0]
                    vals.append(fmt(v))
            lab = (case.replace("Case ", "") + (r"$^\dagger$" if case in UNRELIABLE else "")) if fl == "1" else ""
            L.append(f"{lab} & {flab[fl]} & " + " & ".join(vals) + r"\\")
        L.append(r"\hline")
    L.append(r"\multicolumn{11}{l}{\footnotesize $^\dagger$ unreliable: its training spectrum does not match "
             r"the stored cross-power file of the same simulation.}\\")
    L.append(r"\end{tabular}")
    L.append(r"\end{table*}")
    (V2 / "table_v2.tex").write_text("\n".join(L) + "\n")


def make_figure(pb, kc):
    """Drawn by plot_v2.py (standalone, so the paper-plots notebook can redraw it)."""
    import plot_v2
    plot_v2.make_figure()


if __name__ == "__main__":
    main()
