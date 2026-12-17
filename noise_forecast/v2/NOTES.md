# noise_forecast/v2: notes

Run with `conda activate cii_noise; python noise_forecast/v2/forecast_v2.py`.

The script imports `../noise_tier1.py` unchanged; it varies only the in-memory HERA `n_days`. No existing file, `cii_emu` or the MCMC was touched, and no git command was run.

## Outputs

| File | Contents |
|---|---|
| `forecast_v2_perbin.csv` | 1350 rows: 3 foreground models × 3 HERA times × 3 values of f × 5 cases × 5 bins. Columns: σ, σ at Δ²_21 lo/hi, S/N, S/N_min/max, noise-only σ, N_modes |
| `forecast_v2_cumulative.csv` | Quadrature-sum S/N, at the central, lo and hi Δ²_21 |
| `table_v2.tex` | Cumulative S/N table |
| `fig_v2_sigma_sn.pdf` | The figure |
| `noise_section_v2.tex` | The subsection (about 1 page) |
| `z70_vs_z72.csv` | Every changed number, z = 7.2 versus 7.0 |
| `run_log_v2.txt` | Run log |

## Assumptions

Everything is the same as Tier 1 (`../ASSUMPTIONS.md`), except for the items listed in the next section.

- **HERA:**
  - 331 × 14 m dishes, Pober+14 T_sky.
  - T_rcv = 100 K, 8 MHz band, 82 channels.
  - 6 h per night.
  - Foreground models: optimistic, moderate and pessimistic. Pessimistic is implemented as moderate with incoherent addition. In this per-field cross calculation it differs from moderate only through N21 (about 30% higher) and has the same mode counts.
- **EoR-Spec:**
  - CCAT23 Table 1 NEI and beam, interpolated to 237.6 GHz.
  - R = 100, N_spec = 42.
  - E-CDFS field, 4 deg², 2000 h.
  - Lorentzian spectral window and Gaussian beam window.
- **Mode counting:**
  - Overlap volume is the HERA beam × 8 MHz slice, about 1.19×10⁷ Mpc³.
  - Half-space modes counted in the simulation's bins.
- **Gaussian errors:**
  - Per-mode variance is [X² + (D21+N21)(C+Ncii)]/2.
  - Bins are taken as independent.
  - Cumulative S/N is the quadrature sum over bins.
- **Cosmology:** Planck 2020 (h = 0.6766) is used for the instrument geometry. The simulation itself uses h = 0.6704, so there is a small inconsistency (below 1% in distances).

## What changed versus v1

1. **Redshift.** z = 7.0 (the simulation snapshot, `halo_catalogue_7.000`) replaces 7.2.
2. **Δ²_21.** It is now per case, from `inputs/p21_test_cases.csv` (measured from the 21-cm maps of each test simulation), replacing the EOS2021 placeholder. The `_lo` value equals the central value; `_hi` is the cal = 1 bound.
3. **[CII] intensity scale.** f ∈ {1, √12, √40}, applied as Δ²_CII × f² and Δ²_x × f.
4. **HERA observing time.**
   - Runs at 300 h (50 nights) and 1080 h (180 nights).
   - The 2000 h case is the 1080 h run with N21 scaled by 1080/2000. 21cmSense needs an integer number of nights, and 2000/6 is not one.
   - The 1/t scaling was checked against direct runs. N21(333 nights)/N21(180) = 0.540541 exactly, and N21(50)/N21(180) = 3.600000.

## Numbers that changed from z = 7.2 to z = 7.0

The full list is in `z70_vs_z72.csv`; the main ones are below.

**Instrument and geometry:**

| Quantity | z = 7.2 | z = 7.0 |
|---|---|---|
| HERA frequency | 173.2 MHz | 177.6 MHz |
| HERA T_sys | 343 K | 328 K |
| HERA beam FWHM | 7.49° | 7.31° |
| Horizon wedge slope | 3.211 | 3.148 |
| Optimistic wedge slope | 0.242 | 0.231 |
| k_perp range | 0.0057–0.114 Mpc⁻¹ | 0.0059–0.118 Mpc⁻¹ |
| [CII] observed frequency | 231.8 GHz | 237.6 GHz |
| EoR-Spec NEI | 13981 | 14464 |
| EoR-Spec beam | 56.0″ | 55.1″ |
| EoR-Spec white P_N | 3.03e9 | 3.23e9 (×1.067) |
| Overlap volume | 1.227e7 Mpc³ | 1.193e7 Mpc³ |

**Usable modes:**

| Model | z = 7.2 | z = 7.0 |
|---|---|---|
| Moderate | [4, 48, 392, 1224, 2040] | [4, 32, 428, 1184, 2080] |
| Optimistic | [272, 384, 660, 1224, 2040] | [272, 364, 680, 1184, 2080] |

**Noise-only σ, moderate** (mK Jy/sr):

| z | Bin 1 | Bin 2 | Bin 3 | Bin 4 | Bin 5 |
|---|---|---|---|---|---|
| 7.2 | 4026 | 1.24e4 | 1.60e5 | 1.53e7 | 4.03e10 |
| 7.0 | 4179 | 1.17e4 | 1.07e5 | 1.79e7 | 5.50e10 |
| Ratio 7.0/7.2 | ×1.04 | ×0.94 | ×0.67 | ×1.17 | ×1.36 |

**Noise-only σ, optimistic, bin 0:** 200.6 at z = 7.2, 194.5 at z = 7.0.

**HERA-alone thermal σ_21:** about ×0.87 lower in every bin.

**Like-for-like σ_tot** (EOS2021 placeholder, f = 1):
- Optimistic: ×1.028.
- Moderate: ×1.112 in bin 0.

**The S/N changes because Δ²_21 changed, not because z changed.** Case Δ²_21 is 7–52 mK² in bin 0, against the EOS placeholder of 7.8 mK². Optimistic, 1080 h, f = 1, cumulative S/N:

| | Case 0 | Case 1 | Case 2 | Case 4 |
|---|---|---|---|---|
| v1 (placeholder) | 0.63 | 0.99 | 0.18 | 0.04 |
| v2 | 0.45 | 0.51 | 0.19 | 0.05 |

The v1 headline "S/N 1.6 in bin 0 (Case 1, optimistic)" was **noise-only**. With the case Δ²_21 the per-bin S/N is 0.51.

## Checks that ran (asserts in the script)

- The z = 7.0 noise-only σ reproduces the stored `z7.0_*` entries of `noise_tier1.npz` to 1e-6.
- `sigma_bins` with the EOS placeholder reproduces `noise_tier1.forecast_z` σ_tot exactly.
- The S/N columns equal |Δ²_x f|/σ.
- Cumulative S/N equals the quadrature sum of the per-bin values.
- The Δ²_x values in `P21_test_cases.csv` equal the training rows used by `load_signals`.

## Uncertain or caveated

- **Δ²_21 is inferred, not measured.**
  - No 21 cm boxes exist for the cases. Δ²_21 is derived from stored P_x and r, with Δ²_CII^B extrapolated, so it carries roughly a ×1.5 uncertainty.
  - The HI T₀ uses the wrong cosmology, so Δ²_21 is about 16% high and Δ²_x about 8% high.
- **Case 3 is unreliable.** Its training row does not match its stored cross file, so its S/N is essentially 0.
- **f is a single scaling.** A real change in the SFR model would also change the shape and the sign structure of Δ²_x; f only rescales the amplitude.
- **The cross Δ²_x and the GP Δ²_CII come from different halo realisations.** Δ²_CII^B is 1.4–1.7× Δ²_CII^A. In the forecast, C enters only through (C + N_CII) with N_CII ≫ C, so the effect on σ is negligible.
- **Model limits.** The forecast is Gaussian and single-field (E-CDFS only), with no foreground residuals, no interlopers and no light-cone effects. Bins are treated as independent.
- **The pessimistic model is close to moderate** in this per-field cross calculation, as noted under Assumptions.

## LaTeX notes

- `main.tex` is not on this disk, so I could not check labels or bib keys against it. The section uses:
  - the same keys as the v1 section: `pober2014`, `murray2024sense`, `murmu2021`, `ccatprime2021`;
  - one new key, `silva2015`, with its entry in `v2_refs.bib`;
  - the labels `sec:mcmc:setup`, `fig:noise_v2` and `tab:noise_v2`;
  - the macros `\CII`, `\dpk` and `\dpkauto`.
- I test-compiled it in a plain `article` wrapper and got no errors. The only warnings were the (expected) undefined citations and the table being 66 pt too wide for a single-column page. It fits in MNRAS `table*` (full page width).
- The figure path assumes the PDF is copied to `figures/fig_v2_sigma_sn.pdf`.
