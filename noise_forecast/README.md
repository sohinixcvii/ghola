# noise_forecast/

This is an analytic forecast of the noise on the [CII] × 21 cm cross-power spectrum, for HERA × FYST/CCAT-prime EoR-Spec. Paper Sect. 5.4, `fig:noise_v2` and `tab:noise_v2` come from `v2/`.

## Environment

Use the conda env `cii_noise`, not `cii_emu`. 21cmSense 2.2 needs numpy ≥ 2, while the emulator env has numpy 1.24. The env has:
- Python 3.10.22
- 21cmSense (`py21cmsense`) 2.2.1
- numpy 2.2.6, astropy 6.1.7, pandas 2.3.3, scikit-learn 1.7.2, matplotlib 3.10.9

## What the paper uses: `v2/`

```bash
conda activate cii_noise
python noise_forecast/v2/forecast_v2.py
```

Rerunning the forecast needs two inputs that are not in this repository: the simulation data in `data/` (available on request; see `data/README.md`) and the [CII] auto-power GP emulator, which `noise_tier1.py` loads from a sibling checkout `../CII_EMU/`. The figure does not need either: `plot_v2.py` redraws it from the saved CSVs.

The forecast is at the simulation redshift z = 7.0. Δ²_21 is taken per test case from `v2/inputs/p21_test_cases.csv`, measured from the 21-cm maps of each test simulation. The forecast also varies:
- the [CII] intensity scale, f ∈ {1, √12, √40};
- the HERA observing time, 300, 1080 and 2000 h;
- the foreground model: optimistic, moderate and pessimistic.

| File | What it is |
|---|---|
| `v2/forecast_v2.py` | The forecast. It imports `../noise_tier1.py` for the instrument models. |
| `v2/plot_v2.py` | Draws `fig_v2_sigma_sn.pdf` from the CSV. It needs only numpy and matplotlib, so `emulator_v2/paper_figures.py` can redraw the figure in `cii_emu`. |
| `v2/forecast_v2_perbin.csv`, `v2/forecast_v2_cumulative.csv` | σ and S/N per bin, and the cumulative S/N. |
| `v2/table_v2.tex` | The cumulative S/N table, used as `sections/table_noise.tex` in the paper. |
| `v2/noise_section_v2.tex`, `v2/v2_refs.bib` | Draft text of the paper subsection and its references. |
| `v2/z70_vs_z72.csv`, `v2/run_log_v2.txt` | Every number that changed from z = 7.2 to 7.0, and the run log. |
| `v2/NOTES.md` | **Assumptions, checks and caveats; read this first.** |

## Tier 1 (superseded, kept for its instrument code and checks)

`noise_tier1.py` holds the instrument models that `v2/` reuses. On its own it runs the first forecast, which wrongly assumed z = 7.2 and used a placeholder Δ²_21.

```bash
python noise_forecast/noise_tier1.py             # fiducial z = 7.2, plus z = 6, 7 and 8
python noise_forecast/noise_tier1.py --sanity    # also replicates Pober et al. 2014
```

The remaining files, by use:
- **Still apply:**
  - `ASSUMPTIONS.md`: the source of every instrument number. Everything except the redshift and Δ²_21 still applies to v2.
  - `SANITY.md`: the 21cmSense set-up reproduces the HERA sensitivities of Pober et al. (2014) to within 3%.
- **Superseded by `v2/`:**
  - outputs: `noise_tier1.csv`, `noise_tier1.npz`, `hera_standalone.csv`, `mode_counts.csv`, `figures/`, `run_log.txt`;
  - draft text: `tier1_section.tex`, `tier1_refs.bib`.
