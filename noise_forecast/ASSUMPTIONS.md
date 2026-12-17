# Tier-1 noise forecast — assumptions and sources

Each entry is tagged by status:

- **[verified]**: read from code, data or a primary source, and reproduced numerically.
- **[sourced]**: taken from a cited paper.
- **[inferred]**: reasoned from indirect evidence. Each one says what the evidence is.
- **[choice]**: a modelling choice of mine, with the reason.

Nothing below is guessed silently. Numbers come from `run_log.txt`, written by `noise_tier1.py`.

## 0. Environment

- `pip install --dry-run "21cmSense<3"` in `cii_emu` would have upgraded **numpy 1.24.3 → 2.2.6**, because 21cmSense 2.2.1 requires `numpy>2`. `cii_emu` was therefore **not touched**.
- A separate env **`cii_noise`** was created: Python 3.10, 21cmSense 2.2.1 (v2 API), numpy 2.2.6, astropy 6.1.7 and scikit-learn 1.7.2. The scikit-learn version matches `cii_emu`, so the GP bundle unpickles identically.
- `noise_tier1.py` needs no TensorFlow. P_x comes straight from the simulation rows (§4a). The emulator comparison in §4a was run once, read-only, in `cii_emu`.

## 1. Set-up facts (Step 0)

### a) Redshift: z = 7.2 [inferred], with z = 6, 7, 8 as instrument sensitivity runs

- The repo, `data/`, the code and the paper sections never state the redshift of the cross-power simulations.
- The thesis (`PhD thesis and docs/.../2-Data Generation.tex`) says of the [CII] maps: *"CII intensity map at z=7.2"* and *"2167 such maps were simulated at the same redshift"*. Those are the maps behind the [CII] GP emulator.
- The [CII] dataset (`CII_EMU/data/k.txt`, `nbins.txt`) and the cross dataset (`data/k`, `data/nbins`) have **identical** k-centres and mode counts in the first five bins. They therefore come from the same 215 Mpc box with the same binning (see §1c).
- The parameters (Mhmin, Nion, Rmfp) are the ReionYuga parameters of Murmu, Majumdar & Datta 2021 (MNRAS 507, 2500). That work uses the same N-body box, with snapshots *"between z=6 and 7.2"* (their Sect. 3).
- x_HI spans 0–0.96 across the suite at fixed z, which is consistent with a single coeval snapshot.
- **Fiducial z = 7.2. Please confirm with co-authors.** In the z = 6, 7 and 8 runs only the instruments change. P_x, P_CII and the mode binning stay at the simulation values, while the placeholder P_21 is re-evaluated at each z.

### b) Units of Δ²_x: mK · Jy sr⁻¹ [inferred, not confirmed]

Δ² = k³P/(2π²) in every code path (thesis eq. 2.7; `GP_emu.py`; `visualize.py`). It is "dimensionless" only in the sense that the volume factor is removed: Δ² carries the units of the product of the two fields.

**21-cm side: mK.**
- Murmu+2021 eq. (4) gives T_b in mK.
- Empirical test on the data: the median |Δ²_x| falls monotonically to ≈0 as x_HI → 0 (e.g. 0.4–6 for x_HI < 0.05, against 300–475 for x_HI ≈ 0.5). This is what a T_b field in mK does. A normalised δ_21 = δT/T̄ would diverge as T̄ → 0.
- The 378 exactly-zero rows (x_HI = 0) also follow naturally from a mK field.

**[CII] side: Jy sr⁻¹.**
- Murmu+2021 eq. (2) and thesis eq. 2.3 give I_CII = Σ L_CII /(4π H(z) ΔV) · λ_CII, the specific intensity conventionally quoted in Jy sr⁻¹ (Silva+2015; Gong+2012).

**Product:** Δ²_x in **mK Jy sr⁻¹**, Δ²_21 in **mK²**, Δ²_CII in **(Jy sr⁻¹)²**.

**Explicit conversion used**
```
Δ²_x [mK Jy/sr]      = 10 × data_amp_total_silva                (stored /10)
Δ²_CII [(Jy/sr)²]    = exp(10 × GP output)                      (natural log, see note)
N_21 [mK²]           = k³/(2π²) · P_N,21 [mK² Mpc³]
N_CII,eff [(Jy/sr)²] = k³/(2π²) · P_N,CII [Jy² sr⁻² Mpc³] / W²(k)
σ_x [mK Jy/sr]       = [ (Δ²_x² + (Δ²_21+N_21)(Δ²_CII+N_CII,eff)) / (2N) ]^½
```
k is in Mpc⁻¹ throughout. 21cmSense works in h Mpc⁻¹, and every 21cmSense quantity is converted with `with_H0`.

**Caveats that change the answer**
- The simulated Δ²_CII sits a **near-constant factor ≈40 below** the Murmu+2021 fit Δ² = 1.41×10⁷ k^1.74, and **≈12 below** the Silva+2015 m1 fit, at every k. Both figures use the minimum-Mhmin map; the factor is 37–43 across the bins. A k-independent offset suggests a normalisation or unit difference: for example an h³ factor (h⁻³ = 3.2), a luminosity-unit convention, or (Jy sr⁻¹)² versus another intensity unit. The Murmu fit's own k units are not stated in the text I could read.
- If the true [CII] field is brighter by an amplitude factor a, then P_x → a·P_x while N_CII is unchanged. In the noise-dominated regime the cross S/N therefore scales ∝ a. For a = √40 ≈ 6.3, the optimistic bin-0 S/N would go from ≈1 to ≈6.
- **This must be confirmed with whoever ran the [CII] painting code.**
- The GP target is `np.log(Δ²)/10` (**natural** log; `GP_emu.py` line 63, `exp(10·pred)` in `validate`), not log10 as the task brief and the paper's Table 2 caption say. The paper text should be corrected.

### c) Simulation box: 215 Mpc, half-space mode counts [verified]

- The mode ratios n_{i+1}/n_i give a log-bin ratio r = 1.7858 (bins 1–5 of the 6-bin [CII] file).
- From the continuum half-space count N = (4π/3)(k_hi³ − k_lo³)/[2(2π/L)³], each bin implies L = 209.9, 215.2, 214.7, 214.9, 215.0, 215.2 Mpc. A full-sphere count would give ≈156 Mpc, which matches no published box.
- Box: Murmu+2021 Sect. 3 has *"215³ cMpc³, 3072³ grid, 1536³ particles"*, with coeval maps regridded to 384³ (0.56 cMpc).
- Derived bin edges: **[0.0937, 0.1674, 0.2989, 0.5338, 0.9532, 1.7023, (3.04)] Mpc⁻¹**.
- **Exact lattice count** on the 215 Mpc box with these edges, using the same code as the forecast: [302, 1853, 10538, 59816, 341274] against `data/nbins` [302, 1853, 10478, 59876, 341274]. Ratios are 1.000, 1.000, 1.006, 0.999, 1.000.
- The mode-averaged ⟨k⟩ per bin is [0.1361, 0.2441, 0.4377, 0.7817, 1.3962], against `data/k` [0.1360, 0.2441, 0.4371, 0.7813, 1.3959]. So the stored "centres" are mode-weighted mean |k|, not geometric centres.
- **Conclusion: `data/nbins` counts independent (half-space) modes of a real field.** The Gaussian formula with 1/(2N) is used with the same convention.
- Citation note: the paper's `silva2013` bib entry combines ApJ 763, 132 (the Lyα intensity-mapping paper) with a [CII]-type title. The SFR(M) relation follows Silva+2013 eq. 26 and L_CII(SFR) is Silva+2015 (ApJ 806, 209) model m1, per Murmu+2021. The simulation itself is Murmu+2021 / ReionYuga.

## 2. HERA (Step 1)

| Quantity | Value | Source / status |
|---|---|---|
| Array | hex_num = 11 → **331** × 14 m dishes, `split_core=False`, no outriggers | task spec [choice]; `split_core=True` gives 320 (HERA-350 core) |
| Latitude | −30.7215° | HERA site |
| T_rcv | 100 K | Pober+2014 Table 1 [sourced] |
| T_sky | 60 K (λ/1 m)^2.55 = 243 K at 173.2 MHz | Pober+2014 [sourced]. The 21cmSense default (260 K at 150 MHz, index 2.6) gives T_sys = 279 K instead of 343 K, i.e. N_21 × 0.66 |
| Observing | 6 h/day × 180 days = 1080 h, 60 s integrations | Pober+2014 [sourced] |
| Bandwidth | 8 MHz, 82 channels (97.6 kHz) | Pober+2014 (8 MHz) [sourced]. One slice: Δz = 0.38, L_∥ = 127.7 Mpc at z = 7.2 |
| ν_21 | 1420.4058/(1+z) = 173.2 MHz at z = 7.2 | — |
| Beam | 21cmSense GaussianBeam, FWHM = 7.49°, Ω = 63.4 deg² | 21cmSense 2.2.1 `beam.py` |
| LST bin | 34.9 min (beam crossing); 10.3 fields per day | 21cmSense |
| k_⊥ range | 0.0057–0.114 Mpc⁻¹ (baselines 14–280 m) | computed |
| k_∥ grid | Δk_∥ = 0.0492 Mpc⁻¹, max 1.97 Mpc⁻¹ | computed |
| Cosmology | Planck 2020 values of the paper, passed to every 21cmSense call | paper Sect. 2 |

**Foreground models**, Pober+2014 Table 2:
- *Optimistic*: wedge at the primary-beam edge, k_∥ ≥ 0.242 k_⊥.
- *Moderate* (fiducial): horizon plus 0.1 h Mpc⁻¹, k_∥ ≥ 3.211 k_⊥ + 0.0677 Mpc⁻¹.
- *Pessimistic*: the moderate wedge with **incoherent** addition of non-redundant baselines.

21cmSense 2.2.1 lists "pessimistic" in its code but its validator rejects it. The model is therefore reproduced as `foreground_model='moderate', coherent=False`, which is the Pober definition. The optimistic wedge uses 21cmSense's `sin(first_null/2)` factor; Pober used sin(FWHM/2).

**N_21 used in the cross forecast** [choice, standard]
- Per uv cell, 21cmSense's per-sample thermal noise is P_N(u) = X²Y Ω_eff B T_rms(u)², with T_rms = T_sys/√(2B t_uv). B cancels, giving the Parsons+2012 form X²Y Ω_eff T_sys²/(2 t_uv).
- t_uv is the time the uv cell accumulates in **one** LST bin over 180 days.
- The overlap field is a single 4 deg² patch, so it gets **one** field's integration. The 10.3 LST fields per day are different sky and do not average down the noise in the patch.
- Each overlap mode at k_⊥ takes the inverse-variance azimuthal average of 1/P_N over all uv cells in an annulus of width 2π/L_⊥. Uncovered cells count as infinite noise, which is the baseline-density n(u) form of Gong+2012 and McQuinn+2006.
- Modes beyond the longest baseline, at k_⊥ = 0, or inside the wedge get N_21 = ∞ and drop out.
- **"HERA standalone" σ (`hera_standalone.csv`)**: the full-survey thermal 1σ on Δ²_21 in our bins. It is the inverse-variance sum of 21cmSense's samples, both signs of k_∥, times n_LST. It matches `calculate_sensitivity_2d(thermal=True, sample=False)` binned on the same edges exactly.
- N_eff and N̄ are defined by σ = N̄/√N_eff, with N_eff = (Σ1/N)²/Σ(1/N²).

## 3. EoR-Spec (Step 2)

**CCAT-prime Collaboration 2023, ApJS 264, 7, Table 1 (DSS rows), verbatim**

| ν [GHz] | z_CII | Δν [GHz] | Beam ["] | N_beams (= N_det) | NEFD Q1/Q2/Q3 [mJy√s] | NEI [Jy sr⁻¹√s] | N_white [Mpc³ Jy² sr⁻²] |
|---|---|---|---|---|---|---|---|
| 220 | 7.64 | 2.2 | 58 | 6912 | 68/81/110 | 13 000 | 2.6×10⁹ |
| 280 | 5.79 | 2.8 | 48 | 6912 | 64/81/120 | 18 000 | 4.9×10⁹ |
| 350 | 4.43 | 3.5 | 37 | 6144 | 100/140/260 | 53 000 | 3.9×10¹⁰ |
| 410 | 3.64 | 4.1 | 33 | 6144 | 140/230/470 | 98 000 | 1.2×10¹¹ |

**Other EoR-Spec parameters**

| Quantity | Value | Source / status |
|---|---|---|
| R | ∼100, near-uniform; Δν = ν/R. Noise bandwidth is π/2 larger (Lorentzian FPI profile) | CCAT23 Sect. 2.2 and Table 1 note c; Huber+2024 [sourced] |
| Band | 210–420 GHz (LF arrays 210–315, HF 315–420) | CCAT23; Huber+2024 [sourced] |
| Detectors | 3 arrays: 2 × 1728 (LF) + 3072 (HF) = 6528 pixels | Huber+2024. CCAT23 lists 6912/6144 "N_beams". Not used directly, because the NEI is array-level |
| Field of view | 1.3° | Huber+2024 [sourced] |
| DSS survey | E-COSMOS + E-CDFS, ∼4 deg² each, 2000 h each, 4000 h total | CCAT23 Table 2, Sect. 3.2; Huber+24 "4000 hours" [sourced] |
| Spectral steps | 42 spectral elements per order share the survey time | CCAT23 note c. **Inconsistent** with "13 steps" in CCAT23 Sect. 4.3. 42 is used because it reproduces the table N_white |

**Inferred quantities**
- *NEI is array-level, not per-detector.* NEFD/Ω_beam = 0.081 Jy√s / 8.96×10⁻⁸ sr ≈ 9×10⁵ Jy sr⁻¹√s per detector, which is ≈√N_det × 13 000. Using the table NEI with no further √N_det factor reproduces the published N_white: the ratios are 1.013, 0.990, 1.005 and 1.034 at the four table frequencies.
- *Formula:*
  `P_N = NEI² · χ² (dχ/dν) Δν · A_survey · N_spec / t_survey`.
  This is σ_vox² V_vox with t_vox = t_survey Ω_pix/(A N_spec); Ω_pix cancels. It is independent of how the 4000 h is split, provided A/t is kept. E-CDFS alone (4 deg², 2000 h) gives the same P_N as the full DSS.
- *At z = 7.2:* ν_obs = 1900.537/8.2 = 231.8 GHz. NEI = 13 981 Jy sr⁻¹√s and beam = 56.0", both linearly interpolated between the 220 and 280 GHz rows. Δν = 2.318 GHz. **P_N = 3.03×10⁹ Jy² sr⁻² Mpc³.**
- *At z = 8:* ν = 211.2 GHz, below the first table row. The NEI is held at the 220 GHz value and the beam scaled ∝ 1/ν. The HERA slice also partly exits the EoR-Spec band (L_∥ = 81 of 134 Mpc).
- *Weather/yield:* the NEI is already a weighted average over the top three weather quartiles (note c). No extra 80% yield factor is applied.

**Instrument window**, applied as N_CII,eff = P_N / W²:
- *Transverse beam:* W_⊥² = exp(−k_⊥² σ_⊥²), with σ_⊥ = χ θ_FWHM/√(8 ln 2) = 1.024 Mpc at z = 7.2.
- *Spectral:* the FPI line profile is Lorentzian (CCAT23 note c). Its Fourier transform, for a FWHM of Δr_∥ = (dχ/dν)Δν = 27.65 Mpc, gives W_∥² = exp(−Δr_∥ |k_∥|). This is the fiducial [choice].
- The Gaussian alternative W_∥² = exp(−k_∥² Δr_∥²/(8 ln 2)) is run as an ablation. It is milder at k ≲ 0.25 Mpc⁻¹ and far harsher above that.
- **Effect:** at k_∥ = 0.44 Mpc⁻¹ the Lorentzian window gives W_∥² ≈ 5×10⁻⁶. R = 100 is the dominant limitation of this forecast.

## 4. Signals (Step 4)

### a) P_x

Exact rows of the held-out test set (seed-42 split). They are the mock observations of paper Sect. 5.1.

| Case | Truth (Mh, Nion, Rmfp) | Row | x_HI | Emulator Δ²_x [k₀…k₄] | Simulation Δ²_x [k₀…k₄] |
|---|---|---|---|---|---|
| 0 | (5.54, 181, 8.0) | 3252 | 0.64 | −204.5, −448.7, −656.2, 227.4, −23.7 | −198.8, −447.9, −691.6, 219.1, −25.9 |
| 1 | (4.63, 200, 17.3) | 1144 | 0.40 | −326.3, −321.6, −27.2, −38.9, 28.4 | −318.7, −327.1, −2.9, −45.6, 27.3 |
| 2 | (5.84, 20, 24.2) | 6794 | 0.94 | 60.8, 42.1, −189.2, −714.2, −439.0 | 58.2, 33.1, −179.4, −686.8, −427.1 |
| 3 | (0.98, 153, 12.7) | 1452 | 0.08 | 1.6, 2.9, 5.7, 1.1, −1.4 | −0.5, 0.6, −0.2, −0.0, −0.0 |
| 4 | (1.89, 20, 12.7) | 911 | 0.86 | −14.0, −141.9, −548.1, −912.6, −429.5 | −10.9, −137.9, −546.8, −932.5, −418.8 |

The **simulation** values are used. The emulator agrees to a few per cent except near zero crossings.

### b) P_CII

From the GP bundle `CII_EMU/sign_separated_CII/gp_emulator/gp_models.joblib`.
- Its input is `params_t` = 0.0054715 Mhmin − 0.43321. This linear map was fitted to `params_LH.txt`, exact to 4×10⁻¹⁶.
- Output is exp(10 × pred).
- Check at Mh = 5.54: the GP gives 1540, 5884, 22875 … against simulation row 1536, 5869, 22857 ….

### c) P_21

No 21-cm auto-power exists in either repo; only the cross and the [CII] auto were stored. Two versions are reported:
1. **Noise-only**, σ_N² = N_21 N_CII,eff/(2N). The P_21 and P_x terms are dropped.
2. **Full expression** with a labelled **placeholder** P_21: the EOS2021 21cmFAST coeval Δ²_21(k, z) shipped with 21cmSense (Muñoz et al. 2022). At z = 7.2 it gives [7.8, 11.4, 12.0, 11.9, 14.8] mK².

**A proper P_21 from the same ReionYuga runs is needed.** The placeholder is **inconsistent** with the simulations: |r| ≤ 1 implies Δ²_21 ≥ Δ²_x²/Δ²_CII, which is up to 56 mK² (Case 1, bin 0) and 34 mK² (Case 0, bin 1). The CSV therefore also gives σ_total with P_21 set to that lower bound (`sigma_total_P21min`). Across noise-only, placeholder and lower-bound versions, σ differs by at most ×3.7 in bin 0 (Case 1), ×2.0 in bin 1, and < 1.1 in bins ≥ 2, where noise dominates.

## 5. Overlap volume and mode counting (Step 3)

- **Field:** only E-CDFS (dec −27.8°, 2.9° from HERA zenith) lies inside HERA's drift stripe (FWHM/2 = 3.7°) [inferred from published field centres]. E-COSMOS (dec ≈ +2.2°) is ≈33° off zenith, outside the primary beam, so it does not overlap.
- **Overlap area:** min(HERA beam 63.4 deg², E-CDFS 4 deg²) = 4 deg². It is assumed square [choice], giving L_⊥ = 2° × χ = 310.0 Mpc (χ = 8879.6 Mpc).
- **Line of sight:** the HERA 8 MHz slice (z 7.01–7.39) lies inside the EoR-Spec LF band, so L_∥ = 127.7 Mpc.
- **V_ov = 1.23×10⁷ Mpc³**, 1.24 × the simulation box.
- **Mode counting:** an explicit half-space lattice with fundamental modes 2π/L_⊥ (0.0203 Mpc⁻¹) and 2π/L_∥ (0.0492 Mpc⁻¹). k_∥ is along the line of sight. Modes are binned on the simulation bin edges.
- **Cuts:**
  - k_⊥ must be covered by HERA baselines (0.0057–0.114 Mpc⁻¹). This is the tighter k_⊥ limit; EoR-Spec's beam limit is ~1/σ_⊥ ≈ 1 Mpc⁻¹.
  - k_∥ ≥ the wedge, and k_∥ ≤ 1.97 Mpc⁻¹.
- **Usable modes at z = 7.2:** optimistic [272, 384, 660, 1224, 2040], moderate [4, 48, 392, 1224, 2040], pessimistic as moderate. This is out of [406, 2261, 13000, 73981, 421371] modes in V_ov.
- **Binning:** σ per bin is the inverse-variance sum over usable modes, each with its own N_21(k_⊥) and W²(k_⊥, k_∥). Signals are held at the bin value. The tabulated N_21 and N_CII,eff are harmonic means over the usable modes of the bin.

## 6. Assumptions that materially change the answer

| Assumption | Fiducial | Effect |
|---|---|---|
| [CII] signal normalisation / units | sim values, Jy sr⁻¹ | S/N ∝ [CII] amplitude. The sims are ≈40× (power) below the Murmu+2021 fit |
| EoR-Spec spectral window | Lorentzian, R = 100 | bin 0: σ_N 4026 → 523 with no window; bins ≥ 2 change by many decades |
| Foreground model | moderate | bin 0: σ_N 201 (optimistic) / 4026 (moderate) / 4638 (pessimistic) |
| Overlap field | E-CDFS only, 4 deg² | σ ∝ A^-½ at fixed depth. A HERA-visible second field would gain √2 |
| Observing time | 1080 h HERA; 2000 h E-CDFS | σ_N ∝ (t_HERA t_CII)^-½ in the noise-dominated regime |
| z | 7.2 | z = 6/7/8 change σ_N(bin 0) by < 1.5× (moderate) |
| P_21 | placeholder (EOS2021) | σ_total changes by up to ×3.7 (bin 0), ×2 (bin 1), < ×1.1 (bins ≥ 2) between noise-only, placeholder and the |r|≤1 bound |
| T_sky model | Pober+2014 | 21cmSense default → N_21 × 0.66 |
