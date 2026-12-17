# data/

Simulation data for the [CII] × 21 cm cross-power spectrum emulator (paper Sect. 2).

**The data files are not in the public repository**; they are available from the authors on reasonable request. Place them in this folder to retrain or re-validate the emulator. Using the trained emulator (`emulator_v2.emulator.Emulator`) and redrawing the paper figures from the saved results do not need them. `emulator_v2/emulator.py::load_data` reads these files and applies the unit conversions below.

## Files

| File | Shape | Description |
|------|-------|-------------|
| `params_silva` | (7204, 3) | Parameters `(Mhmin_raw, Nion, Rmfp)`. M_h,min is stored as an integer: multiply by 0.0073 to get it in 10¹⁰ M☉/h. R_mfp is in Mpc. |
| `data_amp_total_silva` | (7204, 5) | Cross-power Δ²_×(k), signed, **divided by 10**. Multiply by 10 to recover Δ²_× in mK Jy sr⁻¹. |
| `k` | (5,) | Wavenumber of each bin: the mode-weighted mean \|k\|, in Mpc⁻¹ (no factors of h). The values are 0.136, 0.244, 0.437, 0.781 and 1.396. |
| `nbins` | (5,) | Number of Fourier modes in each bin. |
| `xhi_params` | (7204, ≥4) | Auxiliary simulation outputs. Column 3 is the neutral hydrogen fraction x_HI. |

## Notes

- **The split.** It is made in code, with a fixed seed, so no pre-split files are needed. There are 1441 test simulations (20%) and 5763 training simulations, and Keras holds out the last 865 training simulations for validation. See `emulator_v2/emulator.py::make_split`.
- **The sign of Δ²_×.** It changes with scale and parameters; between 49% and 83% of the values in each bin are negative. The arcsinh output transform handles these sign changes.
- **Zero spectra.** 378 spectra are exactly zero in all five bins. They come from fully ionised boxes (x_HI = 0) and are physical, not missing values.
- **818 rows don't match their stored spectra.** These are the rows with raw M_h,min ∈ {10, 93.16, 134.74}, and they do not match the cross-spectrum files stored for the same simulation. The rows are kept unchanged because the published model was trained on them.
