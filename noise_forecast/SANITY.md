# Sanity checks

All numbers below come from `run_log.txt`, which `python noise_forecast/noise_tier1.py --sanity` writes.

## 1. HERA N_21 against Pober et al. 2014 / 21cmSense

### 1a. Replicating the Pober+2014 fiducial

I re-ran 21cmSense with the Pober+2014 set-up:
- HERA-547 (hex_num = 14), 14 m dishes.
- T_sys = 100 K + 60 K (λ/1 m)^2.55.
- 6 h × 180 nights, 8 MHz bandwidth.
- The Legacy 21cmFAST spectrum at z = 9.5 (x_HI ≈ 0.52) that ships with 21cmSense.
- Thermal plus sample variance, Pober Table 2 foreground models. "Pessimistic" is implemented as the moderate wedge with incoherent baselines.

| Foreground model | This run | Pober+2014 (Table 5 / Fig. 5 caption) | Ratio |
|---|---|---|---|
| Pessimistic | 32.8σ | 32.09σ | 1.02 |
| Moderate | 38.7σ | 38.20σ | 1.01 |
| Optimistic | 129.0σ | 133.15σ | 0.97 |

- The match is within 3% for all three models.
- The 3% optimistic offset is expected: 21cmSense v2 puts the optimistic wedge at sin(first_null/2), whereas Pober used sin(FWHM/2).
- Source of the published values: the HERA row of Pober+2014 Table 5, as read from the ar5iv HTML. The Fig. 5 caption gives the same 38/32/133σ.

**Conclusion: the 21cmSense set-up used here reproduces the standard HERA sensitivity.**

### 1b. Our own configuration at z = 7.2

The fiducial configuration is HERA-331, z = 7.2, 1080 h, thermal noise only, binned on our five bins (`hera_standalone.csv`):

| k [Mpc⁻¹] | δΔ²_21 optimistic [mK²] | δΔ²_21 moderate [mK²] | δΔ²_21 pessimistic [mK²] | Placeholder Δ²_21 [mK²] |
|---|---|---|---|---|
| 0.136 | 0.030 | 0.102 | 0.131 | 7.8 |
| 0.244 | 0.185 | 0.231 | 0.305 | 11.4 |
| 0.437 | 0.71 | 0.73 | 0.97 | 12.0 |
| 0.781 | 2.67 | 2.67 | 3.55 | 11.9 |
| 1.396 | 12.5 | 12.5 | 16.6 | 14.8 |

- On its own, HERA measures the 21-cm auto-spectrum at high S/N for k ≲ 0.8 Mpc⁻¹ under all three foreground models.
- My own inverse-variance re-binning of the 21cmSense samples gives exactly the same numbers as `calculate_sensitivity_2d(thermal=True, sample=False)` binned on the same edges (column `sigma21_21cmSense_check`).
- DeBoer et al. 2017 gives HERA-350 only as integrated SNRs (23σ foreground avoidance, 1080 h, Δz = 0.8 at z = 9.5). It gives no per-k noise level, so a per-bin comparison is not possible. That 23σ uses a different integration over Δz and T_sys = 100 + 120(ν/150 MHz)^−2.55 K, so it is not directly comparable with the numbers above.

### 1c. Per-mode noise in the overlap field

For the 4 deg² overlap field, N_21 per mode (moderate) is [4.3, 23.5, 262, 2003, 11890] mK².

- This is larger than the full-survey δΔ²_21 above because it is the noise of individual modes in one LST field, with no averaging over modes.
- Consistency check: N̄/√N_eff from `hera_standalone.csv` gives 2.29/√506 = 0.102 mK² at k = 0.136, the full-survey value above.

**No mismatch beyond a factor of 2.**

## 2. Mode counts against `data/nbins`

The same lattice code that counts modes in the overlap volume, run on a 215 Mpc periodic box with the derived bin edges:

| k [Mpc⁻¹] | data/nbins | Lattice (215 Mpc, half-space) | Ratio | Lattice ⟨k⟩ | data/k |
|---|---|---|---|---|---|
| 0.136 | 302 | 302 | 1.000 | 0.1361 | 0.1360 |
| 0.244 | 1853 | 1853 | 1.000 | 0.2441 | 0.2441 |
| 0.437 | 10478 | 10538 | 1.006 | 0.4377 | 0.4371 |
| 0.781 | 59876 | 59816 | 0.999 | 0.7817 | 0.7813 |
| 1.396 | 341274 | 341274 | 1.000 | 1.3962 | 1.3959 |

- The residual 0.6% in bins 2 and 3 most likely comes from floating-point bin edges in the original code: a few lattice shells sit exactly on an edge. The edges here are reconstructed, not read from that code.
- A full-sphere count would need L ≈ 156 Mpc, which matches no published box. Half-space counting with L = 215 Mpc (Murmu+2021) fits every bin.
- Overlap volume: V_ov = 1.24 × V_box, so its total mode counts are [406, 2261, 13000, 73981, 421371], about 1.24 × nbins as expected.

**No mismatch beyond a factor of 2.**

## 3. EoR-Spec white noise against CCAT-prime 2023 Table 1

The formula `P_N = NEI² χ² (dχ/dν)(ν/R) A N_spec / t` with N_spec = 42, A = 8 deg² and t = 4000 h reproduces the published N_white:

| ν [GHz] | Computed | Table | Ratio |
|---|---|---|---|
| 220 | 2.63×10⁹ | 2.6×10⁹ | 1.013 |
| 280 | 4.85×10⁹ | 4.9×10⁹ | 0.990 |
| 350 | 3.92×10¹⁰ | 3.9×10¹⁰ | 1.005 |
| 410 | 1.24×10¹¹ | 1.2×10¹¹ | 1.034 |

## 4. Mismatches beyond a factor of ~2

1. **[CII] signal amplitude: ×40 (power).**
   - The simulated Δ²_CII at the smallest M_h,min is a k-independent factor of 37–43 below the Murmu+2021 fit (Δ² = 1.41×10⁷ k^1.74), and 10–12× below their quoted Silva+2015 m1 fit.
   - Because the offset is flat in k, the likely cause is a normalisation or unit difference (an h³ factor, a luminosity unit, or a different intensity unit), not physics. A different redshift (z = 7.2 vs their z ≈ 6.4–6.8) or the light-cone/coeval difference would not produce a flat ×40.
   - The cross-spectrum S/N scales linearly with the true [CII] amplitude in the noise-dominated regime, so this is the single most important open item.
2. **Placeholder P_21 vs the simulations: up to ×7.**
   - Since |r| ≤ 1, Δ²_21 ≥ Δ²_x²/Δ²_CII. That bound is 56 mK² for Case 1 at k = 0.136 and 34 mK² for Case 0 at k = 0.244, against 7.8 and 11.4 mK² from EOS2021.
   - Either the ReionYuga 21-cm fluctuations are larger than EOS2021 at z = 7.2 (plausible for x_HI = 0.4–0.64), or the [CII] normalisation in item 1 is off. If [CII] were ×40 brighter in power, the bound would drop by ×40 and become consistent.
3. **Pober+2014 array size: ×1.65 in dish count.** Pober's fiducial "HERA" has 547 dishes, not 331. The replication in §1a uses 547; the forecast uses the 331 you specified.
4. **EoR-Spec spectral steps: ×3.2.** CCAT23 Sect. 4.3 says "13 steps"; Table 1 note c says "42 spectral elements". With 13, P_N would be 3.2× lower. I used 42 because it reproduces the published N_white.
5. **Paper likelihood (not a forecast input; factor √2).** Paper Eq. (3) uses σ = |y|/√(N/2). For half-space N, which §2 shows `nbins` is, the pure cosmic-variance error on a cross-spectrum is σ² = (P_x² + P_21 P_CII)/(2N) ≥ P_x²/N. On an auto-spectrum it is P/√N. This should be checked when the new error budget is put into the likelihood.
