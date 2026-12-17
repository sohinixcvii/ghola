"""
plot_v2.py -- draws fig_v2_sigma_sn.pdf from forecast_v2_perbin.csv.

Standalone (numpy + matplotlib only, no 21cmSense / pandas) so the paper-plots
notebook can redraw it in the `cii_emu` env.  forecast_v2.py calls the same
function after computing the CSV.  All text is set to
emulator_v2/mnras_style.FONT_PT printed points at save time.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

V2 = Path(__file__).resolve().parent
REPO = V2.parent.parent
CASES = ["Case 0", "Case 1", "Case 2", "Case 3", "Case 4"]
UNRELIABLE = {"Case 3"}
CASE_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # as noise_tier1.py
CASE_MARKERS = ["o", "s", "D", "^", "v"]


def load_perbin(path=V2 / "forecast_v2_perbin.csv"):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for key in ("hours_HERA",):
            r[key] = int(float(r[key]))
        for key in ("k_Mpc", "sigma_noise_only", "Delta2_x_f", "SN"):
            r[key] = float(r[key])
        r["reliable"] = r["reliable"] == "True"
    return rows


def _series(rows, key, **sel):
    out = [r for r in rows if all(r[k] == v for k, v in sel.items())]
    out.sort(key=lambda r: r["k_Mpc"])
    return np.array([r[key] for r in out], float)


def make_figure(rows=None, out=V2 / "fig_v2_sigma_sn.pdf"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    sys.path.insert(0, str(REPO / "emulator_v2"))
    import mnras_style as ms

    rows = load_perbin() if rows is None else rows
    kc = np.unique([r["k_Mpc"] for r in rows])
    fls = [("1", "-", r"$f=1$"), ("sqrt12", "--", r"$f=\sqrt{12}$"), ("sqrt40", ":", r"$f=\sqrt{40}$")]

    def cap(a):
        return np.where(np.isfinite(a), a, np.nan)

    with ms.context():
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(ms.COL_W, 8.2), sharex=True,
                                     constrained_layout=True)
        base = dict(case="Case 0", f_label="1")
        lo = cap(_series(rows, "sigma_noise_only", fg_model="optimistic", hours_HERA=1080, **base))
        hi = cap(_series(rows, "sigma_noise_only", fg_model="pessimistic", hours_HERA=1080, **base))
        a1.fill_between(kc, np.fmin(lo, hi), np.fmax(lo, hi), color="0.87", lw=0,
                        label="opt.–pess., 1080 h")
        for h, ls, lw in [(300, (0, (4, 1.5)), 0.9), (1080, "-", 1.4), (2000, (0, (1, 1)), 1.1)]:
            y = cap(_series(rows, "sigma_noise_only", fg_model="moderate", hours_HERA=h, **base))
            a1.plot(kc, y, ls=ls, color="0.15", lw=lw, label=rf"$\sigma_N$, {h} h")
        for fl, ls, lab in fls:
            mx = []
            for k in kc:
                v = [abs(r["Delta2_x_f"]) for r in rows if r["f_label"] == fl and r["fg_model"] == "moderate"
                     and r["hours_HERA"] == 1080 and r["reliable"] and r["k_Mpc"] == k]
                mx.append(max(v))
            a1.plot(kc, mx, ls=ls, color="#257de0", lw=1.0, marker="o", ms=2.5,
                    label=rf"max$|\Delta^2_\times|$, {lab}")
        a1.set_yscale("log")
        a1.set_ylabel(r"$\sigma,\ |\Delta^2_\times|$  [mK Jy sr$^{-1}$]")
        a1.set_ylim(1e1, 1e13)
        a1.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=5))
        # legends sit outside the panels: at the size of the tick labels they
        # would cover the curves
        a1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=1,
                  handlelength=1.6, columnspacing=0.8, labelspacing=0.25)
        a1.set_title(r"HERA-331 $\times$ EoR-Spec, $z=7.0$", fontsize=7)

        for c, case in enumerate(CASES):
            for fl, ls, lab in fls:
                y = _series(rows, "SN", case=case, f_label=fl, fg_model="moderate", hours_HERA=1080)
                y = np.where(y > 0, y, np.nan)
                a2.plot(kc, y, ls=ls, color=CASE_COLORS[c], lw=1.0 if case not in UNRELIABLE else 0.6,
                        marker=CASE_MARKERS[c], ms=2.5, mec="white", mew=0.3,
                        alpha=1.0 if case not in UNRELIABLE else 0.45)
        for c, case in enumerate(CASES):
            a2.plot([], [], color=CASE_COLORS[c], marker=CASE_MARKERS[c], ms=3, lw=1,
                    label=case + (" (unreliable)" if case in UNRELIABLE else ""))
        for fl, ls, lab in fls:
            a2.plot([], [], ls=ls, color="0.3", lw=1, label=lab)
        a2.axhline(1, color="0.5", lw=0.6)
        a2.text(kc[-1], 1.4, "S/N = 1", ha="right", va="bottom", fontsize=4.5, color="0.35")
        a1.text(0.98, 0.04, "(a)", transform=a1.transAxes, ha="right", fontsize=5)
        a2.text(0.02, 0.95, "(b) moderate, 1080 h", transform=a2.transAxes, ha="left", va="top", fontsize=5)
        a2.set_yscale("log")
        a2.set_ylim(1e-15, 3e3)
        a2.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=5))
        a2.set_ylabel(r"S/N per bin")
        a2.set_xscale("log")
        a2.set_xticks(kc); a2.set_xticklabels([f"{x:.2g}" for x in kc], rotation=45, ha="right",
                                             rotation_mode="anchor"); a2.minorticks_off()
        a2.set_xlabel(r"$k\ [{\rm Mpc}^{-1}]$")
        fig.legend(*a2.get_legend_handles_labels(), frameon=False, loc="outside lower center",
                   ncol=2, handlelength=1.6, columnspacing=0.8, labelspacing=0.25)
        ms.scale_fonts(fig, print_width=ms.COL_W)   # printed at \columnwidth
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
    print(f"  Saved: {out}")


if __name__ == "__main__":
    make_figure()
