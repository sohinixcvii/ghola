#!/usr/bin/env python
"""
noise_tier1.py -- Tier-1 analytic noise forecast for the [CII] x 21 cm
cross-power spectrum (HERA x FYST/CCAT-prime EoR-Spec).

Run in the `cii_noise` conda env (21cmSense v2 needs numpy>2, which would have
modified `cii_emu`; see ASSUMPTIONS.md):

    conda activate cii_noise
    python noise_forecast/noise_tier1.py            # fiducial z + z-sensitivity
    python noise_forecast/noise_tier1.py --sanity   # also the Pober+2014 replication

Outputs (all in noise_forecast/):
    noise_tier1.npz, noise_tier1.csv, hera_standalone.csv, mode_counts.csv,
    figures/fig_tier1_errors.pdf, figures/fig_tier1_noise_modes.pdf, run_log.txt

Every number in CONFIG carries its source; see ASSUMPTIONS.md for discussion.
Units: Delta^2_x in mK Jy/sr, Delta^2_21 in mK^2, Delta^2_CII in (Jy/sr)^2,
P(k) in [Delta^2 units] Mpc^3, k in Mpc^-1 (NOT h/Mpc) unless stated.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import astropy.units as un
import joblib
import numpy as np
from astropy import constants as const
from astropy.cosmology import FlatLambdaCDM
from astropy.cosmology.units import littleh, with_H0

import py21cmsense
from py21cmsense import (GaussianBeam, Observation, Observatory, PowerSpectrum,
                         hera, theory)
from py21cmsense import conversions as conv

# ═════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═════════════════════════════════════════════════════════════════════════════
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATA_DIR = REPO / "data"
CII_DIR = REPO.parent / "CII_EMU"
GP_PATH = CII_DIR / "sign_separated_CII" / "gp_emulator" / "gp_models.joblib"
CII_K_PATH = CII_DIR / "data" / "k.txt"
CII_NBINS_PATH = CII_DIR / "data" / "nbins.txt"

# --- Redshift ---------------------------------------------------------------
# z = 7.2: thesis ch. 2 ("CII intensity map at z=7.2"; "simulated at the same
# redshift") for the CII maps, which share the identical k-grid and nbins with the
# cross-power data (same 215 Mpc N-body box). INFERRED for the cross-power.
Z_FID = 7.2
Z_SENS = [6.0, 7.0, 8.0]       # instrument-only sensitivity runs (signal kept at z_sim)

# --- Cosmology: paper Sect. 2 (Planck 2020) ---------------------------------
H0, OM0, OBH2 = 67.66, 0.3111, 0.02242
COSMO = FlatLambdaCDM(H0=H0, Om0=OM0, Ob0=OBH2 / (H0 / 100) ** 2, Tcmb0=2.7255)
HH = H0 / 100.0

# --- Simulation box -----------------------------------------------------------
SIM_BOX_L = 215.0              # Mpc comoving; Murmu+2021 Sect. 3 (215^3 cMpc^3)

# --- Five MCMC test cases: paper Sect. 5.1; rows = exact matches in the test set
CASES = [  # (label, (Mhmin [1e10 Msun/h], Nion, Rmfp [Mpc]), row in data/*)
    ("Case 0", (5.54, 181, 8.0), 3252),
    ("Case 1", (4.63, 200, 17.3), 1144),
    ("Case 2", (5.84, 20, 24.2), 6794),
    ("Case 3", (0.98, 153, 12.7), 1452),
    ("Case 4", (1.89, 20, 12.7), 911),
]

# --- HERA (Pober+2014 observing model; array per task spec) --------------------
HERA_CFG = dict(
    hex_num=11,                # 3*11*10+1 = 331 dishes (task spec); hex_num=14 -> 547 (Pober+14)
    split_core=False,          # split_core=True gives 320 dishes (HERA-350 core layout)
    outriggers=False,
    dish=14.0,                 # m
    latitude_deg=-30.7215,     # HERA site
    trcv_K=100.0,              # Pober+14 Table 1
    tsky_K_at_ref=60.0,        # Pober+14: T_sky = 60 K (lambda/1 m)^2.55
    tsky_ref_MHz=299.792458,   # lambda = 1 m
    tsky_index=2.55,
    hours_per_day=6.0,         # Pober+14 (9 x 40 min fields)
    n_days=180,                # -> 1080 h
    bandwidth_MHz=8.0,         # Pober+14; one redshift slice
    n_channels=82,             # 97.6 kHz channels (21cmSense default; HERA ~97.7 kHz)
    integration_s=60.0,
    buffer_h_Mpc=0.1,          # Pober+14 moderate/pessimistic buffer
)
# Pober+14 Table 2. 21cmSense v2.2.1 rejects 'pessimistic' in its validator; its
# definition (moderate wedge + incoherent addition of non-redundant baselines) is
# reproduced with foreground_model='moderate', coherent=False.
FG_MODELS = {
    "optimistic":  dict(fg="optimistic", coherent=True),
    "moderate":    dict(fg="moderate",   coherent=True),
    "pessimistic": dict(fg="moderate",   coherent=False),
}
FG_FIDUCIAL = "moderate"

# --- EoR-Spec: CCAT-prime Collab. 2023 (ApJS 264, 7) Table 1 (DSS rows) --------
EORSPEC_TAB = dict(
    nu_GHz=np.array([220.0, 280.0, 350.0, 410.0]),
    beam_arcsec=np.array([58.0, 48.0, 37.0, 33.0]),
    n_det=np.array([6912, 6912, 6144, 6144]),
    nei_Jy_sr_sqrt_s=np.array([13000.0, 18000.0, 53000.0, 98000.0]),  # FoV-averaged (array) NEI
    n_white=np.array([2.6e9, 4.9e9, 3.9e10, 1.2e11]),                # Mpc^3 Jy^2 sr^-2
)
EORSPEC_R = 100.0              # CCAT23 Sect. 2.2/4.3; Huber+24
EORSPEC_N_SPEC = 42            # CCAT23 Table 1 note c: survey time split over 42 spectral elements
EORSPEC_BAND_GHZ = (210.0, 420.0)
DSS_TOTAL = dict(area_deg2=8.0, hours=4000.0)  # CCAT23 Table 2 (2 x 4 deg^2, 2 x 2000 h)
# Overlap field: E-CDFS only (dec -27.8 is inside HERA's drift stripe at -30.7;
# E-COSMOS at dec +2.2 is ~33 deg off zenith, outside the ~7.5 deg HERA beam).
FIELD = dict(name="E-CDFS", dec_deg=-27.8, area_deg2=4.0, hours=2000.0)
SPEC_WINDOW = "lorentzian"     # FPI profile is Lorentzian (CCAT23 Table 1 note c); 'gaussian' | 'none'
BEAM_WINDOW = True             # Gaussian transverse beam damping on/off (ablation only)
ABLATIONS = [("gaussian", True), ("none", True), ("none", False)]   # (SPEC_WINDOW, BEAM_WINDOW) at Z_FID
NU_CII_GHZ = 1900.5369         # [CII] 157.74 um rest frequency
NU_21_MHZ = 1420.405751

# --- Mode counting ------------------------------------------------------------
REL_TOL_SIM_COUNT = 0.05       # acceptance for lattice vs data/nbins

OUT = HERE
CASE_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # validated slots 1-5
CASE_MARKERS = ["o", "s", "D", "^", "v"]

# ═════════════════════════════════════════════════════════════════════════════
LOG_LINES: list[str] = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG_LINES.append(s)


def k_hMpc_to_Mpc(k):
    return k.to_value(un.Mpc ** -1, with_H0(COSMO.H0))


# ─────────────────────────────────────────────────────────────────────────────
# 1. Simulation bins and lattice mode counting
# ─────────────────────────────────────────────────────────────────────────────
def lattice_modes(Lx, Ly, Lz, kmax):
    """Independent (half-space) Fourier modes of a real field in a Lx*Ly*Lz box
    (z = line of sight), with 0 < |k| < kmax. Returns (k, k_perp, |k_par|)."""
    fx, fy, fz = 2 * np.pi / Lx, 2 * np.pi / Ly, 2 * np.pi / Lz
    nx = np.arange(-int(kmax / fx) - 1, int(kmax / fx) + 2)
    ny = np.arange(-int(kmax / fy) - 1, int(kmax / fy) + 2)
    NX, NY = np.meshgrid(nx, ny, indexing="ij")
    kperp_plane = np.hypot(NX * fx, NY * fy)
    out_k, out_perp, out_par = [], [], []
    for nz in range(0, int(kmax / fz) + 2):
        if nz == 0:   # half-plane at nz=0: ny>0, or ny==0 & nx>0
            sel = (NY > 0) | ((NY == 0) & (NX > 0))
        else:
            sel = np.ones_like(NX, bool)
        kp = kperp_plane[sel]
        kz = nz * fz
        kk = np.sqrt(kp ** 2 + kz ** 2)
        m = (kk < kmax) & (kk > 0)
        out_k.append(kk[m]); out_perp.append(kp[m]); out_par.append(np.full(m.sum(), kz))
    return np.concatenate(out_k), np.concatenate(out_perp), np.concatenate(out_par)


def derive_sim_bins():
    """Back out log-bin edges and the box size from data/k and the 6-bin CII nbins
    (identical first 5 bins to data/nbins). Continuum, half-space counting:
        N_i = (4pi/3)(k_hi^3 - k_lo^3) / (2 (2pi/L)^3)."""
    k6 = np.loadtxt(CII_K_PATH)
    n6 = np.loadtxt(CII_NBINS_PATH)
    k5, n5 = np.loadtxt(DATA_DIR / "k"), np.loadtxt(DATA_DIR / "nbins")
    assert np.allclose(k6[:5], k5) and np.allclose(n6[:5], n5), "CII/cross grids differ"
    r = np.mean((n6[2:] / n6[1:-1]) ** (1 / 3))          # bins 1..5, lattice noise small
    kf = 2 * np.pi / SIM_BOX_L
    # top edge of bin 4 from its count, then geometric edges
    khi4 = (2 * n6[4] * kf ** 3 / (4 * np.pi / 3 * (1 - r ** -3))) ** (1 / 3)
    edges = khi4 * r ** (np.arange(7) - 5.0)
    # mode-weighted mean k in each continuum shell (compare with data/k)
    kmean = 0.75 * (edges[1:] ** 4 - edges[:-1] ** 4) / (edges[1:] ** 3 - edges[:-1] ** 3)
    # box size implied by each bin, half-space convention, given these edges
    L_impl = 2 * np.pi * (n6 / (0.5 * 4 * np.pi / 3 * (edges[1:] ** 3 - edges[:-1] ** 3))) ** (1 / 3)
    return dict(r=r, edges=edges, kmean_cont=kmean, k=k6, nbins=n6, L_implied=L_impl)


def count_sim_box(edges):
    k, _, _ = lattice_modes(SIM_BOX_L, SIM_BOX_L, SIM_BOX_L, edges[-1])
    idx = np.digitize(k, edges) - 1
    n = np.array([(idx == i).sum() for i in range(len(edges) - 1)])
    kmean = np.array([k[idx == i].mean() for i in range(len(edges) - 1)])
    return n, kmean


# ─────────────────────────────────────────────────────────────────────────────
# 2. Signals
# ─────────────────────────────────────────────────────────────────────────────
def load_signals():
    params = np.loadtxt(DATA_DIR / "params_silva"); params[:, 0] *= 0.0073
    dpk = np.loadtxt(DATA_DIR / "data_amp_total_silva") * 10.0      # undo /10 storage
    xhi = np.loadtxt(DATA_DIR / "xhi_params")[:, 3]
    rows = [c[2] for c in CASES]
    for (lab, tru, row) in CASES:
        assert np.allclose(params[row], tru, rtol=0.02, atol=0.06), (lab, params[row], tru)
    Px = dpk[rows]                                                     # (5 cases, 5 bins), mK Jy/sr

    # CII auto from the GP emulator: target is ln(Delta^2)/10 (np.log, natural log)
    bundle = joblib.load(GP_PATH)
    a, b = 0.0054715129886556465, -0.4332125692935345   # params_t = a*Mhmin + b (fit, exact to 4e-16)
    mh = params[rows, 0]
    Xs = bundle["scaler"].transform((a * mh + b)[:, None])
    Pcii = np.stack([np.exp(10 * g.predict(Xs)) for g in bundle["gps"]], axis=1)[:, :5]
    return dict(Px=Px, Pcii=Pcii, xhi=xhi[rows], params=params[rows])


def p21_placeholder(z, kc):
    """Placeholder 21 cm auto Delta^2 [mK^2]: EOS2021 21cmFAST coeval spectra shipped
    with 21cmSense (Munoz+2022, 'EOS2021' / Mesinger+2016 lineage), k in 1/Mpc."""
    m = theory.EOS2021()
    kk = kc / HH if m.use_littleh else kc
    return m.delta_squared(z, kk).to_value(un.mK ** 2)


# ─────────────────────────────────────────────────────────────────────────────
# 3. HERA with 21cmSense
# ─────────────────────────────────────────────────────────────────────────────
def build_hera_ps(z, fg, coherent, hex_num=None, theory_model=None, tsky=None):
    f = NU_21_MHZ / (1 + z) * un.MHz
    c = HERA_CFG
    antpos = hera(hex_num or c["hex_num"], separation=c["dish"] * un.m,
                  split_core=c["split_core"], outriggers=c["outriggers"])
    obsy = Observatory(antpos=antpos,
                       beam=GaussianBeam(frequency=f, dish_size=c["dish"] * un.m),
                       latitude=np.deg2rad(c["latitude_deg"]) * un.rad,
                       Trcv=c["trcv_K"] * un.K)
    tsky = tsky or (c["tsky_K_at_ref"], c["tsky_ref_MHz"], c["tsky_index"])
    obs = Observation(observatory=obsy,
                      time_per_day=c["hours_per_day"] * un.hour,
                      n_days=c["n_days"],
                      bandwidth=c["bandwidth_MHz"] * un.MHz,
                      n_channels=c["n_channels"],
                      integration_time=c["integration_s"] * un.s,
                      tsky_amplitude=tsky[0] * 1000 * un.mK,
                      tsky_ref_freq=tsky[1] * un.MHz,
                      spectral_index=tsky[2],
                      coherent=coherent,
                      cosmo=COSMO)
    return PowerSpectrum(observation=obs,
                         horizon_buffer=c["buffer_h_Mpc"] * littleh / un.Mpc,
                         foreground_model=fg,
                         theory_model=theory_model or theory.EOS2021())


def hera_geometry(ps):
    obs = ps.observation
    z = obs.redshift
    dkdu = float(k_hMpc_to_Mpc(conv.dk_du(z, COSMO)))       # Mpc^-1 per wavelength
    slope = (conv.dk_deta(z, COSMO) / (obs.frequency * conv.dk_du(z, COSMO))).to_value("")
    if ps.foreground_model == "optimistic":
        slope_eff, buf = slope * np.sin(obs.observatory.beam.first_null.to_value(un.rad) / 2), 0.0
    else:
        slope_eff, buf = slope, HERA_CFG["buffer_h_Mpc"] * HH
    kpar_pos = k_hMpc_to_Mpc(obs.kparallel[obs.kparallel > 0])
    beam = obs.observatory.beam
    return dict(z=z, freq_MHz=obs.frequency.to_value(un.MHz), dkdu=dkdu, slope=slope,
                slope_eff=slope_eff, buffer=buf, kpar_max=kpar_pos.max(),
                dkpar=kpar_pos.min(), fwhm_deg=np.rad2deg(beam.fwhm.to_value(un.rad)),
                Tsys_K=obs.Tsys.to_value(un.K), n_lst=obs.n_lst_bins,
                bl_max_m=obs.bl_max.to_value(un.m), bl_min_m=obs.bl_min.to_value(un.m),
                n_ant=len(obs.observatory.antpos),
                kperp_max=obs.bl_max.to_value(un.m) / beam.wavelength.to_value(un.m) * dkdu,
                kperp_min=obs.bl_min.to_value(un.m) / beam.wavelength.to_value(un.m) * dkdu)


def hera_standalone(ps, edges):
    """Thermal-only HERA sensitivity on our 5 bins (full 1080 h drift survey), plus the
    effective per-sample noise Nbar and the effective number of independent samples
    N_eff such that sigma = Nbar / sqrt(N_eff). Replicates 21cmSense's _nsamples_2d."""
    obs = ps.observation
    nb = len(edges) - 1
    s1 = np.zeros(nb); s2 = np.zeros(nb)
    uv = ps.uv_coverage
    iv, iu = np.where(uv > 0)
    dkdu_h = conv.dk_du(obs.redshift, COSMO)
    kpar = obs.kparallel
    for a, b_ in zip(iu, iv):
        u, v = obs.ugrid[a], obs.ugrid[b_]
        trms = obs.Trms[b_, a]
        if np.isinf(trms):
            continue
        umag = np.hypot(u, v)
        kperp = umag * dkdu_h
        hor = ps.horizon_limit(umag)
        kp = kpar[kpar >= hor]
        if not len(kp):
            continue
        N = ps.thermal_noise(kp, kperp, trms).to_value(un.mK ** 2)
        k = k_hMpc_to_Mpc(np.sqrt(kp ** 2 + kperp ** 2))
        idx = np.digitize(k, edges) - 1
        ok = (idx >= 0) & (idx < nb)
        # both signs of k_par are independent samples (half uv-plane)
        np.add.at(s1, idx[ok], 2 * obs.n_lst_bins / N[ok])
        np.add.at(s2, idx[ok], 2 * obs.n_lst_bins / N[ok] ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma = np.where(s2 > 0, 1 / np.sqrt(s2), np.inf)
        neff = np.where(s2 > 0, s1 ** 2 / s2, 0.0)
        nbar = np.where(s1 > 0, neff / s1, np.inf)
    # cross-check against 21cmSense's own 2D output binned the same way
    s2d = ps.calculate_sensitivity_2d(thermal=True, sample=False)
    inv = np.zeros(nb)
    kpar_all = k_hMpc_to_Mpc(obs.kparallel)
    for kperp, arr in s2d.items():
        k = np.sqrt(kpar_all ** 2 + k_hMpc_to_Mpc(kperp) ** 2)
        idx = np.digitize(k, edges) - 1
        a_ = arr.to_value(un.mK ** 2)
        ok = (idx >= 0) & (idx < nb) & np.isfinite(a_)
        np.add.at(inv, idx[ok], 1 / a_[ok] ** 2)
    sigma_21cms = np.where(inv > 0, 1 / np.sqrt(np.where(inv > 0, inv, 1)), np.inf)
    return dict(sigma=sigma, neff=neff, nbar=nbar, sigma_21cmsense=sigma_21cms)


def hera_field_noise_vs_kperp(ps, dk_perp, nbins_perp):
    """Per-mode HERA noise power P_N(k_perp) [mK^2 Mpc^3] for ONE field (one LST bin),
    azimuthally averaged in annuli of width dk_perp with inverse-variance weighting over
    all uv cells (uncovered cells count as infinite noise):
        1/P_N,eff(k_perp) = < 1/P_N(u) >_annulus ,  P_N(u) = X^2 Y Omega_eff B Trms(u)^2."""
    obs = ps.observation
    Trms = obs.Trms.to_value(un.mK)
    U, V = np.meshgrid(obs.ugrid, obs.ugrid, indexing="xy")   # Trms[iv, iu]
    kperp_cell = np.hypot(U, V) * hera_geometry_cache["dkdu"]
    norm = (ps.X2Y * obs.observatory.beam.b_eff * obs.bandwidth).to(
        un.Mpc ** 3 / littleh ** 3)
    norm_Mpc3 = norm.to_value(un.Mpc ** 3, with_H0(COSMO.H0))
    with np.errstate(divide="ignore"):
        invPN = np.where(np.isfinite(Trms), 1.0 / (norm_Mpc3 * Trms ** 2), 0.0)
    invPN[obs.ugrid.size // 2, obs.ugrid.size // 2] = 0.0         # no autocorrelations
    jcell = np.rint(kperp_cell / dk_perp).astype(int)
    grid_edge = (obs.ugrid.max() * hera_geometry_cache["dkdu"])
    inv_ann = np.zeros(nbins_perp)
    for j in range(1, nbins_perp):
        m = jcell == j
        if m.any() and (j + 0.5) * dk_perp <= grid_edge * np.sqrt(2):
            inv_ann[j] = invPN[m].mean()
    with np.errstate(divide="ignore"):
        PN = np.where(inv_ann > 0, 1.0 / inv_ann, np.inf)
    symm = np.allclose(np.isfinite(Trms), np.isfinite(Trms[::-1, ::-1]))
    return PN, symm


hera_geometry_cache: dict = {}

# ─────────────────────────────────────────────────────────────────────────────
# 4. EoR-Spec
# ─────────────────────────────────────────────────────────────────────────────
def dchi_dnu_cii(z):
    """Comoving LOS distance per GHz of observed [CII] frequency [Mpc/GHz]."""
    return (const.c * (1 + z) ** 2 / (COSMO.H(z) * NU_CII_GHZ * un.GHz)).to_value(un.Mpc / un.GHz)


def eorspec_params(z):
    nu = NU_CII_GHZ / (1 + z)
    t = EORSPEC_TAB
    flags = []
    if nu < t["nu_GHz"][0]:
        nei = t["nei_Jy_sr_sqrt_s"][0]
        beam = t["beam_arcsec"][0] * t["nu_GHz"][0] / nu
        flags.append(f"nu={nu:.1f} GHz below 220 GHz table row: NEI held at 220 GHz value, beam scaled 1/nu")
    else:
        nei = np.interp(nu, t["nu_GHz"], t["nei_Jy_sr_sqrt_s"])
        beam = np.interp(nu, t["nu_GHz"], t["beam_arcsec"])
        flags.append(f"NEI and beam linearly interpolated in nu between table rows")
    if not (EORSPEC_BAND_GHZ[0] <= nu <= EORSPEC_BAND_GHZ[1]):
        flags.append("OUTSIDE EoR-Spec band")
    dnu = nu / EORSPEC_R
    return dict(nu=nu, nei=nei, beam_arcsec=beam, dnu=dnu, flags=flags)


def eorspec_white_noise(z, nei, dnu, area_deg2, hours):
    """P_N = sigma_vox^2 V_vox, with sigma_vox^2 = NEI^2/t_vox and
    t_vox = t_survey Omega_pix / (A N_spec)  (array-level NEI, see ASSUMPTIONS):
        P_N = NEI^2 chi^2 (dchi/dnu) dnu A N_spec / t_survey   [Jy^2 sr^-2 Mpc^3]."""
    chi = COSMO.comoving_distance(z).to_value(un.Mpc)
    A = area_deg2 * (np.pi / 180) ** 2
    vol_per_sr = chi ** 2 * dchi_dnu_cii(z) * dnu
    return nei ** 2 * vol_per_sr * A * EORSPEC_N_SPEC / (hours * 3600.0)


def eorspec_window2(z, beam_arcsec, dnu, kperp, kpar):
    chi = COSMO.comoving_distance(z).to_value(un.Mpc)
    sig_perp = chi * np.deg2rad(beam_arcsec / 3600.0) / np.sqrt(8 * np.log(2))
    dr_par = dchi_dnu_cii(z) * dnu                     # comoving width of one resolution element
    lnW2 = -(kperp * sig_perp) ** 2 if BEAM_WINDOW else 0.0 * kperp
    if SPEC_WINDOW == "none":
        pass
    elif SPEC_WINDOW == "lorentzian":                    # FT of Lorentzian, HWHM = dr/2
        lnW2 = lnW2 - dr_par * np.abs(kpar)
    else:                                              # Gaussian, FWHM = dr
        lnW2 = lnW2 - (kpar * dr_par / np.sqrt(8 * np.log(2))) ** 2
    return lnW2, sig_perp, dr_par


# ─────────────────────────────────────────────────────────────────────────────
# 5. Forecast at one redshift
# ─────────────────────────────────────────────────────────────────────────────
def overlap_geometry(z, hgeo):
    chi = COSMO.comoving_distance(z).to_value(un.Mpc)
    A_rad = FIELD["area_deg2"] * (np.pi / 180) ** 2
    hera_beam_sr = 1.13 * np.deg2rad(hgeo["fwhm_deg"]) ** 2
    in_stripe = abs(FIELD["dec_deg"] - HERA_CFG["latitude_deg"]) < hgeo["fwhm_deg"] / 2
    A_ov = min(A_rad, hera_beam_sr) if in_stripe else 0.0
    L_perp = np.sqrt(A_ov) * chi
    # LOS: intersect HERA slice with EoR-Spec band (in redshift)
    f0, B = NU_21_MHZ / (1 + z), HERA_CFG["bandwidth_MHz"]
    zh = sorted([NU_21_MHZ / (f0 + B / 2) - 1, NU_21_MHZ / (f0 - B / 2) - 1])
    zc = sorted([NU_CII_GHZ / EORSPEC_BAND_GHZ[1] - 1, NU_CII_GHZ / EORSPEC_BAND_GHZ[0] - 1])
    zlo, zhi = max(zh[0], zc[0]), min(zh[1], zc[1])
    L_par = max(0.0, (COSMO.comoving_distance(zhi) - COSMO.comoving_distance(zlo)).to_value(un.Mpc))
    L_par_hera = (COSMO.comoving_distance(zh[1]) - COSMO.comoving_distance(zh[0])).to_value(un.Mpc)
    return dict(chi=chi, A_ov_deg2=A_ov / (np.pi / 180) ** 2, hera_beam_deg2=hera_beam_sr / (np.pi / 180) ** 2,
                in_stripe=in_stripe, L_perp=L_perp, L_par=L_par, L_par_hera=L_par_hera,
                V_ov=L_perp ** 2 * L_par, z_hera=zh, z_overlap=(zlo, zhi))


def forecast_z(z, edges, sig, p21, verbose=True):
    nb = 5
    e5 = edges[:6]
    kc = np.loadtxt(DATA_DIR / "k")
    res = dict(z=z)
    es = eorspec_params(z)
    PN_cii = eorspec_white_noise(z, es["nei"], es["dnu"], FIELD["area_deg2"], FIELD["hours"])
    res["eorspec"] = dict(es, PN=PN_cii)

    per_fg = {}
    for fgname, fgc in FG_MODELS.items():
        ps = build_hera_ps(z, fgc["fg"], fgc["coherent"])
        hgeo = hera_geometry(ps)
        hera_geometry_cache.clear(); hera_geometry_cache.update(hgeo)
        geo = overlap_geometry(z, hgeo)
        dk_perp = 2 * np.pi / geo["L_perp"]
        kk, kperp, kpar = lattice_modes(geo["L_perp"], geo["L_perp"], geo["L_par"], e5[-1])
        idx = np.digitize(kk, e5) - 1
        nperp = int(np.rint(kperp.max() / dk_perp)) + 2
        PN21_perp, symm = hera_field_noise_vs_kperp(ps, dk_perp, nperp)
        PN21 = PN21_perp[np.rint(kperp / dk_perp).astype(int)]
        wedge = kpar >= hgeo["slope_eff"] * kperp + hgeo["buffer"]
        in_kpar = kpar <= hgeo["kpar_max"]
        usable = wedge & in_kpar & np.isfinite(PN21) & (idx >= 0)
        lnW2, sig_perp, dr_par = eorspec_window2(z, es["beam_arcsec"], es["dnu"], kperp, kpar)
        fac = kk ** 3 / (2 * np.pi ** 2)
        with np.errstate(over="ignore"):
            N21d = fac * PN21                                  # mK^2 (Delta^2 form)
            Nciid = fac * PN_cii * np.exp(-lnW2)               # (Jy/sr)^2
        # bin-level diagnostics
        n_all = np.array([(idx == i).sum() for i in range(nb)])
        n_kperp = np.array([((idx == i) & np.isfinite(PN21)).sum() for i in range(nb)])
        n_wedge = np.array([((idx == i) & np.isfinite(PN21) & wedge).sum() for i in range(nb)])
        n_use = np.array([((idx == i) & usable).sum() for i in range(nb)])

        def hmean(x, m):
            if not m.any():
                return np.inf
            with np.errstate(divide="ignore", over="ignore"):
                return 1.0 / np.mean(1.0 / x[m])

        N21_eff = np.array([hmean(N21d, (idx == i) & usable) for i in range(nb)])
        Ncii_eff = np.array([hmean(Nciid, (idx == i) & usable) for i in range(nb)])
        kperp_hi = np.array([kperp[(idx == i) & usable].max() if n_use[i] else np.nan for i in range(nb)])
        kpar_lo = np.array([kpar[(idx == i) & usable].min() if n_use[i] else np.nan for i in range(nb)])

        # Gaussian errors: per-mode var = [Px^2 + (P21+N21)(PCII+NCII)]/2, inverse-variance over modes
        ncase = len(CASES)
        s_noise = np.full(nb, np.inf)
        s_tot = np.full((ncase, nb), np.inf)
        s_tot_rmin = np.full((ncase, nb), np.inf)        # P21 = |r|<=1 lower bound Px^2/PCII
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            for i in range(nb):
                m = (idx == i) & usable
                if not m.any():
                    continue
                vN = N21d[m] * Nciid[m] / 2
                s_noise[i] = 1 / np.sqrt(np.sum(1 / vN))
                for c in range(ncase):
                    X, C = sig["Px"][c, i], sig["Pcii"][c, i]
                    v = (X ** 2 + (p21[i] + N21d[m]) * (C + Nciid[m])) / 2
                    s_tot[c, i] = 1 / np.sqrt(np.sum(1 / v))
                    p21min = X ** 2 / C
                    v = (X ** 2 + (p21min + N21d[m]) * (C + Nciid[m])) / 2
                    s_tot_rmin[c, i] = 1 / np.sqrt(np.sum(1 / v))
        hs = hera_standalone(ps, e5)
        per_fg[fgname] = dict(
            hgeo=hgeo, geo=geo, symm=symm, n_all=n_all, n_kperp=n_kperp, n_wedge=n_wedge,
            n_use=n_use, N21_eff=N21_eff, Ncii_eff=Ncii_eff, sigma_noise=s_noise,
            sigma_tot=s_tot, sigma_tot_p21min=s_tot_rmin, kperp_hi=kperp_hi, kpar_lo=kpar_lo,
            sig_perp=sig_perp, dr_par=dr_par, hera=hs,
            # cylindrical noise curves for Fig. 2
            PN21_perp=PN21_perp, dk_perp=dk_perp)
        if verbose:
            log(f"  [{fgname:11s}] Nant={hgeo['n_ant']} Tsys={hgeo['Tsys_K']:.0f}K "
                f"FWHM={hgeo['fwhm_deg']:.2f}deg kperp[{hgeo['kperp_min']:.4f},{hgeo['kperp_max']:.3f}] "
                f"wedge: kpar >= {hgeo['slope_eff']:.3f} kperp + {hgeo['buffer']:.4f}  uv-symmetric={symm}")
            log(f"     modes: all={n_all} kperp-ok={n_kperp} +wedge={n_wedge} usable={n_use}")
    res["fg"] = per_fg
    res["kc"] = kc
    return res


# ─────────────────────────────────────────────────────────────────────────────
# 6. Pober+2014 replication (sanity)
# ─────────────────────────────────────────────────────────────────────────────
def pober_replication():
    out = {}
    model = theory.Legacy21cmFAST()
    for fgname, fgc in FG_MODELS.items():
        ps = build_hera_ps(9.5, fgc["fg"], fgc["coherent"], hex_num=14, theory_model=model)
        out[fgname] = dict(n_ant=len(ps.observation.observatory.antpos),
                           signif=float(ps.calculate_significance()),
                           signif_thermal=float(ps.calculate_significance(sample=False)),
                           k1d=k_hMpc_to_Mpc(ps.k1d) / HH,
                           s1d_thermal=ps.calculate_sensitivity_1d(thermal=True, sample=False).to_value(un.mK ** 2),
                           s1d_total=ps.calculate_sensitivity_1d().to_value(un.mK ** 2))
        log(f"  Pober-replication z=9.5 HERA-{out[fgname]['n_ant']} {fgname:11s}: "
            f"{out[fgname]['signif']:.1f} sigma (thermal-only {out[fgname]['signif_thermal']:.1f})")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 7. Figures
# ─────────────────────────────────────────────────────────────────────────────
def make_figures(fid, binsinfo, sim_counts, sig):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(REPO / "emulator_v2"))
    try:
        import mnras_style as ms
        ms.use_mnras(); COL_W = ms.COL_W
    except Exception:  # pragma: no cover
        COL_W = 3.32
    (OUT / "figures").mkdir(exist_ok=True)
    kc = fid["kc"]
    fgd = fid["fg"]
    TOP = 1e7

    def capped(a):
        return np.where(np.isfinite(a), a, np.nan)

    # ---- Figure 1 -----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(COL_W, 2.9))
    mod, opt, pes = fgd["moderate"], fgd["optimistic"], fgd["pessimistic"]
    lo = np.fmin(capped(opt["sigma_noise"]), capped(pes["sigma_noise"]))
    hi = np.fmax(capped(opt["sigma_noise"]), capped(pes["sigma_noise"]))
    ax.fill_between(kc, lo, hi, color="0.85", lw=0, label="noise-only, optimistic–pessimistic")
    ax.plot(kc, capped(mod["sigma_noise"]), "-", color="0.15", lw=1.4, label=r"noise-only $\sigma_N$ (moderate)")
    for c, (lab, _, _) in enumerate(CASES):
        ax.plot(kc, capped(mod["sigma_tot"][c]), "--", color=CASE_COLORS[c], lw=0.9)
        ax.plot(kc, np.abs(sig["Px"][c]), CASE_MARKERS[c], color=CASE_COLORS[c], ms=4.5,
                mec="white", mew=0.5, label=rf"$|\Delta^2_\times|$ {lab}")
    unc = ~np.isfinite(mod["sigma_noise"])
    for i in np.where(unc)[0]:
        ax.annotate("no usable\nmodes", (kc[i], 3e5), ha="center", va="center", fontsize=6, color="0.3")
    ax.plot([], [], "--", color="0.4", lw=0.9, label=r"$\sigma_{\rm tot}$ per case (moderate)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$k\ [{\rm Mpc}^{-1}]$")
    ax.set_ylabel(r"$\Delta^2_\times,\ \sigma\ [{\rm mK\,Jy\,sr^{-1}}]$")
    ax.set_xticks(kc); ax.set_xticklabels([f"{x:.3g}" for x in kc]); ax.minorticks_off()
    ax.set_ylim(1e-1, TOP)
    ax.set_title(rf"HERA-331 $\times$ EoR-Spec ({FIELD['name']}), $z={fid['z']}$", fontsize=7)
    ax.legend(fontsize=5, ncol=2, loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "fig_tier1_errors.pdf"); plt.close(fig)

    # ---- Figure 2: (a) 21 cm [mK^2], (b) [CII] [(Jy/sr)^2], (c) mode counts ----
    fig, axs = plt.subplots(1, 3, figsize=(2 * COL_W, 2.4))
    styles = {"optimistic": ":", "moderate": "-", "pessimistic": "--"}
    ax = axs[0]
    for name, d in fgd.items():
        ax.plot(kc, capped(d["N21_eff"]), styles[name], color="#257de0", lw=1.2,
                label=rf"$N_{{21}}$ per mode, {name}")
    ax.plot(kc, capped(mod["hera"]["sigma"]), "-", color="#00b894", lw=1.0,
            label=r"HERA alone, $\delta\Delta^2_{21}$ (1080 h)")
    ax.plot(kc, binsinfo["p21"], "s", color="0.3", ms=3, mec="white", mew=0.4,
            label=r"$\Delta^2_{21}$ placeholder (EOS2021)")
    ax.set_ylabel(r"$\Delta^2\ [{\rm mK}^2]$")
    ax.set_title("(a) 21 cm, HERA-331", fontsize=7)
    ax = axs[1]
    fac = kc ** 3 / (2 * np.pi ** 2)
    ax.plot(kc, fac * fid["eorspec"]["PN"], ":", color="#f47230", lw=1.2, label=r"white $P_N$, no window")
    ax.plot(kc, capped(mod["Ncii_eff"]), "-", color="#f47230", lw=1.4, label=r"$N_{\rm CII,eff}$ (moderate modes)")
    ax.plot(kc, capped(opt["Ncii_eff"]), "--", color="#f47230", lw=1.0, label=r"$N_{\rm CII,eff}$ (optimistic modes)")
    for c in range(len(CASES)):
        ax.plot(kc, sig["Pcii"][c], CASE_MARKERS[c], color=CASE_COLORS[c], ms=3, mec="white", mew=0.4,
                label=r"$\Delta^2_{\rm CII}$ (GP), cases 0–4" if c == 0 else None)
    ax.set_ylabel(r"$\Delta^2\ [({\rm Jy\,sr^{-1}})^2]$")
    ax.set_title("(b) [CII], EoR-Spec", fontsize=7)
    for ax in axs[:2]:
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"$k\ [{\rm Mpc}^{-1}]$")
        ax.set_xticks(kc); ax.set_xticklabels([f"{x:.2g}" for x in kc]); ax.minorticks_off()
        ax.legend(fontsize=4.5, frameon=False, loc="upper left")
    ax = axs[2]
    w = 0.16
    x = np.arange(5)
    ax.bar(x - 2 * w, binsinfo["nbins"][:5], w, color="0.65", label="data/nbins")
    ax.bar(x - w, sim_counts[:5], w, color="0.3", label="lattice, 215 Mpc box")
    ax.bar(x, mod["n_all"], w, color="#257de0", label=r"$V_{\rm ov}$, all")
    for j, (name, col) in enumerate([("optimistic", "#00b894"), ("moderate", "#f2a600"),
                                     ("pessimistic", "#ee7fac")]):
        ax.bar(x + (j + 1) * w, np.maximum(fgd[name]["n_use"], 0.8), w, color=col,
               label=f"usable, {name}")
    ax.set_yscale("log"); ax.set_ylim(0.7, 3e8)
    ax.set_xticks(x); ax.set_xticklabels([f"{v:.2g}" for v in kc])
    ax.set_xlabel(r"$k$-bin centre $[{\rm Mpc}^{-1}]$"); ax.set_ylabel("independent modes")
    ax.set_title("(c) mode counts", fontsize=7)
    ax.legend(fontsize=4.5, frameon=False, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "fig_tier1_noise_modes.pdf"); plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 8. Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    global SPEC_WINDOW, BEAM_WINDOW
    ap = argparse.ArgumentParser()
    ap.add_argument("--sanity", action="store_true", help="also run the Pober+2014 replication")
    ap.add_argument("--no-zsens", action="store_true")
    args = ap.parse_args()
    py21cmsense.config.PROGRESS = False
    log(f"21cmSense {py21cmsense.__version__}, numpy {np.__version__}")

    # --- sim box / bins ---
    B = derive_sim_bins()
    sim_n, sim_kmean = count_sim_box(B["edges"])
    log("Sim bins: r =", f"{B['r']:.4f}", "edges =", np.round(B["edges"], 4))
    log("  continuum <k> =", np.round(B["kmean_cont"], 4), " data/k =", B["k"])
    log("  lattice   <k> =", np.round(sim_kmean, 4))
    log("  implied L (half-space) =", np.round(B["L_implied"], 1))
    log("  lattice N (L=215) =", sim_n, " data nbins =", B["nbins"].astype(int),
        " ratio =", np.round(sim_n / B["nbins"], 3))

    sig = load_signals()
    kc = np.loadtxt(DATA_DIR / "k")
    p21 = p21_placeholder(Z_FID, kc)
    log("P_x (sim rows) =\n", np.round(sig["Px"], 1))
    log("P_CII (GP) =\n", np.array2string(sig["Pcii"], precision=3))
    log("x_HI of cases =", sig["xhi"])
    log("P_21 placeholder EOS2021 z=%.1f =" % Z_FID, np.round(p21, 2))
    log("|r|<=1 lower bound on Delta^2_21 = Px^2/PCII =\n", np.round(sig["Px"] ** 2 / sig["Pcii"], 3))

    # EoR-Spec table reproduction
    log("EoR-Spec N_white reproduction (full DSS 8 deg^2, 4000 h):")
    t = EORSPEC_TAB
    for j, nu in enumerate(t["nu_GHz"]):
        zz = NU_CII_GHZ / nu - 1
        pn = eorspec_white_noise(zz, t["nei_Jy_sr_sqrt_s"][j], nu / EORSPEC_R,
                                 DSS_TOTAL["area_deg2"], DSS_TOTAL["hours"])
        log(f"  nu={nu:.0f} z={zz:.2f}: P_N={pn:.3g} vs table {t['n_white'][j]:.2g}  ratio {pn / t['n_white'][j]:.3f}")

    zlist = [Z_FID] + ([] if args.no_zsens else Z_SENS)
    results = {}
    for z in zlist:
        log(f"\n=== z = {z} ===")
        p21z = p21_placeholder(z, kc)
        results[z] = forecast_z(z, B["edges"], sig, p21z)
        results[z]["p21"] = p21z
        es = results[z]["eorspec"]
        g = results[z]["fg"]["moderate"]["geo"]
        log(f"  EoR-Spec: nu={es['nu']:.1f} GHz NEI={es['nei']:.0f} beam={es['beam_arcsec']:.1f}\" "
            f"dnu={es['dnu']:.3f} GHz P_N={es['PN']:.3g} Jy^2/sr^2 Mpc^3 flags={es['flags']}")
        m = results[z]["fg"]["moderate"]
        log(f"  window: sigma_perp={m['sig_perp']:.3f} Mpc, dr_par={m['dr_par']:.2f} Mpc ({SPEC_WINDOW})")
        log(f"  overlap: chi={g['chi']:.1f} A_ov={g['A_ov_deg2']:.2f} deg2 (HERA beam {g['hera_beam_deg2']:.1f} deg2, "
            f"in stripe {g['in_stripe']}) L_perp={g['L_perp']:.1f} L_par={g['L_par']:.1f} "
            f"(HERA slice {g['L_par_hera']:.1f}) V_ov={g['V_ov']:.3g} Mpc^3 (sim box {SIM_BOX_L ** 3:.3g})")

    # --- ablations of the EoR-Spec window at Z_FID (moderate only reported) ---
    fid_sw, fid_bw = SPEC_WINDOW, BEAM_WINDOW
    ablation = {}
    for sw, bw in ABLATIONS:
        SPEC_WINDOW, BEAM_WINDOW = sw, bw
        r = forecast_z(Z_FID, B["edges"], sig, results[Z_FID]["p21"], verbose=False)
        ablation[f"spec={sw},beam={bw}"] = {fg: r["fg"][fg]["sigma_noise"] for fg in FG_MODELS}
        log(f"  ablation spec={sw:10s} beam={bw!s:5s}: sigma_noise(moderate) =",
            np.array2string(r["fg"]["moderate"]["sigma_noise"], precision=3))
    SPEC_WINDOW, BEAM_WINDOW = fid_sw, fid_bw

    pober = pober_replication() if args.sanity else None

    # --- outputs ---
    fid = results[Z_FID]
    binsinfo = dict(nbins=B["nbins"], p21=fid["p21"])
    make_figures(fid, binsinfo, sim_n, sig)

    rows = []
    for z, r in results.items():
        for fgname, d in r["fg"].items():
            for c, (lab, tru, row) in enumerate(CASES):
                for i in range(5):
                    st = d["sigma_tot"][c, i]; sn = d["sigma_noise"][i]
                    X = sig["Px"][c, i]
                    rows.append(dict(
                        z=z, fg_model=fgname, case=lab, Mhmin=tru[0], Nion=tru[1], Rmfp=tru[2],
                        k_Mpc=kc[i], k_lo=B["edges"][i], k_hi=B["edges"][i + 1],
                        Px_mK_Jysr=X, Pcii_Jysr2=sig["Pcii"][c, i], P21_placeholder_mK2=r["p21"][i],
                        P21_min_r1_mK2=X ** 2 / sig["Pcii"][c, i],
                        N21_eff_mK2=d["N21_eff"][i], Ncii_eff_Jysr2=d["Ncii_eff"][i],
                        N_modes_overlap_all=d["n_all"][i], N_modes_usable=d["n_use"][i],
                        sigma_noise=sn, sigma_total=st, sigma_total_P21min=d["sigma_tot_p21min"][c, i],
                        SN_noise_only=abs(X) / sn if np.isfinite(sn) else 0.0,
                        SN_total=abs(X) / st if np.isfinite(st) else 0.0,
                        constrained=bool(d["n_use"][i] > 0),
                    ))
    with open(OUT / "noise_tier1.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r_ in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r_.items()})

    with open(OUT / "hera_standalone.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["z", "fg_model", "k_Mpc", "sigma21_thermal_mK2_full1080h", "sigma21_21cmSense_check",
                    "Nbar_per_sample_mK2", "N_eff_samples"])
        for z, r in results.items():
            for fgname, d in r["fg"].items():
                h = d["hera"]
                for i in range(5):
                    w.writerow([z, fgname, kc[i], f"{h['sigma'][i]:.5g}", f"{h['sigma_21cmsense'][i]:.5g}",
                                f"{h['nbar'][i]:.5g}", f"{h['neff'][i]:.5g}"])

    with open(OUT / "mode_counts.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["k_Mpc", "k_lo", "k_hi", "data_nbins", "lattice_215Mpc", "ratio",
                    "overlap_all_zfid", "usable_opt", "usable_mod", "usable_pes"])
        for i in range(5):
            w.writerow([kc[i], f"{B['edges'][i]:.4f}", f"{B['edges'][i+1]:.4f}", int(B["nbins"][i]), sim_n[i],
                        f"{sim_n[i] / B['nbins'][i]:.4f}", fid["fg"]["moderate"]["n_all"][i],
                        fid["fg"]["optimistic"]["n_use"][i], fid["fg"]["moderate"]["n_use"][i],
                        fid["fg"]["pessimistic"]["n_use"][i]])

    npz = dict(k=kc, edges=B["edges"], sim_nbins=B["nbins"], sim_lattice=sim_n, sim_kmean=sim_kmean,
               Px=sig["Px"], Pcii=sig["Pcii"], xhi_cases=sig["xhi"], z_list=np.array(zlist),
               fg_models=np.array(list(FG_MODELS)))
    for z, r in results.items():
        for fgname, d in r["fg"].items():
            tag = f"z{z:.1f}_{fgname}"
            for key in ["N21_eff", "Ncii_eff", "n_all", "n_use", "n_wedge", "n_kperp",
                        "sigma_noise", "sigma_tot", "sigma_tot_p21min", "kperp_hi", "kpar_lo"]:
                npz[f"{tag}_{key}"] = d[key]
            for key in ["sigma", "neff", "nbar"]:
                npz[f"{tag}_hera_{key}"] = d["hera"][key]
            npz[f"{tag}_geo"] = np.array([d["geo"]["L_perp"], d["geo"]["L_par"], d["geo"]["V_ov"]])
        npz[f"z{z:.1f}_p21"] = r["p21"]
        npz[f"z{z:.1f}_PN_cii"] = r["eorspec"]["PN"]
    for name, dd in ablation.items():
        for fg, v in dd.items():
            npz[f"ablation_{name}_{fg}_sigma_noise"] = v
    if pober:
        for fgname, d in pober.items():
            for key, v in d.items():
                npz[f"pober_{fgname}_{key}"] = np.asarray(v)
    np.savez(OUT / "noise_tier1.npz", **npz)
    (OUT / "run_log.txt").write_text("\n".join(LOG_LINES) + "\n")
    log("\nWrote noise_tier1.npz, noise_tier1.csv, hera_standalone.csv, mode_counts.csv, figures.")


if __name__ == "__main__":
    main()
