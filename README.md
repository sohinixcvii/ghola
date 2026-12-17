# emulator_v2/

This folder contains the code, trained model and results behind every number, table and figure in the paper on the [CII] × 21 cm cross-power spectrum emulator.

## Contents

| File | Purpose |
|---|---|
| `emulator.py` | **Core.** Loads the data, fixes the train/test split, defines the arcsinh output transform and the network, and provides the `Emulator` class. All settings are defined here. |
| `train_v2.py` | Trains the network. Writes the model, the two scalers and the training history. |
| `validation.py` | Evaluates the trained model on the test set: point accuracy, MC-Dropout calibration and sensitivity. |
| `network_grid.py` | Retrains the network for the network-size grid, the 5-fold cross-validation and the learning curve (78 trainings). |
| `ablation_v1.py` | Compares v1 and v2 on the same test points. |
| `mcmc.py` | Runs the MCMC parameter-recovery test on 50 mock observations. |
| `plots.py` | One plotting function per paper figure. |
| `architecture_fig.py` | Draws the network schematic (Fig. 1). |
| `mnras_style.py` | Figure sizes and fonts for MNRAS. `FONT_PT = 12`: every piece of text in every figure prints at this size. |
| `paper_figures.py` | Draws every paper figure from the saved results; can copy them to the paper. |
| `paper_plots.ipynb` | The same as `paper_figures.py`, one section of the paper per cell. |
| `cross_model_v2_best.h5` | **The trained emulator used in the paper.** It holds the weights from the epoch with the lowest validation loss (epoch 405). |
| `arcsinh_scale.npy` | Output scale σ_i for each k bin. |
| `param_scaler_mean.npy`, `param_scaler_std.npy` | Input standardisation. |
| `history_v2.npy` | Keras training history: loss, validation loss and learning rate per epoch. |
| `v1_baseline/` | The first-generation emulator (`v1_model.h5`) and its test-set parameters. Used only by `ablation_v1.py`. |
| `results/` | Outputs of the scripts above (see [Results](#results)). |
| `figures/` | The 20 paper figures, under the file names the paper uses. |
| `archive/` | Superseded code and results, kept locally only (it is in `.gitignore`). Nothing here uses it. See `archive/README.md`. |

## Environment

Use the conda env `cii_emu`. The versions it was run with are:
- Python 3.10.19
- TensorFlow 2.13.0 (`tensorflow-macos` on Apple silicon) and Keras 2.13.1
- numpy 1.24.3, scipy 1.15.3, scikit-learn 1.7.2
- emcee 3.1.6, corner 2.2.3, matplotlib 3.10.8, h5py 3.15.1

`../environment.yml` lists them. The scripts resolve every path from their own location, so they can be run from any directory.

## Using the emulator

```python
import sys; sys.path.insert(0, "path/to/Cross_Emu/emulator_v2")
from emulator import Emulator

emu = Emulator()
emu([[1.0, 100.0, 20.0]])          # theta = (M_h,min [1e10 M_sun/h], N_ion, R_mfp [Mpc])
# -> array([[-19.23, 11.31, 1.16, 7.84, -3.17]])   Delta^2_x at emu.k [Mpc^-1]
```

- **Batching.** `emu` takes any number of parameter sets as an (n, 3) array. A call for 24 walkers takes about 0.4 ms on a laptop CPU.
- **Prior range.** The prior is 0.073 ≤ M_h,min ≤ 5.99, 10 ≤ N_ion ≤ 200 and 1.12 ≤ R_mfp ≤ 40.32 Mpc. The simulations reach only M_h,min = 5.84, so above that the emulator extrapolates.
- **Output units.** The output is Δ²_× in the units of the training data: `data_amp_total_silva` × 10, in mK Jy sr⁻¹.

## Reproducing the paper

Run these from this folder in the `cii_emu` env. Each step writes files that the later steps read. All the outputs are already in `results/`, so you can start at any step.

| Step | Command | Time | Writes | Paper |
|---|---|---|---|---|
| 1 | `python train_v2.py` | about 2 min | `cross_model_v2_best.h5`, scalers, `history_v2.npy` | Sect. 3, Fig. 2 |
| 2 | `python validation.py` | 15 s | `results/validation/`; `results/tables/data_summary_rows.tex`, `point_accuracy_rows.tex` | Tables 2, 4; Sect. 4.1, 4.2, 4.4; NLPD in Table 5 |
| 3 | `python network_grid.py run W N` (several workers), then `python network_grid.py aggregate` | about 2 min per training, 78 trainings | `results/network_grid/`; `results/tables/network_grid_rows.tex`, `cv_rows.tex` | Sect. 4.3, Table 5, App. B, Table B1 |
| 4 | `python ablation_v1.py` | 10 s | `results/ablation_v1.json`; `results/tables/ablation_v1_rows.tex` | App. A, Table A1 |
| 5 | `python mcmc.py --checks` | about 20–30 min | `results/mcmc_v3/` (chains, `summary.txt`, the two MCMC tables) | Sect. 5, Table 6, App. C, Table C1 |
| 6 | `python paper_figures.py` | 20 s | `figures/*.pdf` | all figures |

**Which steps need the simulation data.** The data in `../data/` are not in the public repository (available on request; see `../data/README.md`). Without them you can:
- use the trained emulator (`Emulator`);
- run `network_grid.py aggregate` and `mcmc.py --summary`, which rebuild every table from the saved results;
- redraw 18 of the 20 figures with `paper_figures.py`.

`pred_vs_true` and `relative_error_cdf` plot all 1441 test spectra, so they need the data. So do steps 1–4, the training runs of step 3, and new MCMC runs in step 5, which draw their mock data and the emulator covariance from the test set.

Notes on the steps:
- **Step 1, retraining.** Training is seeded, but TensorFlow on CPU is not bit-for-bit deterministic, so a retrained network differs slightly from the shipped one: test RMSE scatters by about ±2 between trainings (App. B). Steps 2 to 6 use whichever model is in `cross_model_v2_best.h5`. With the shipped model, steps 2 to 5 reproduce every published number exactly.
- **Step 6, noise figure.** `fig_v2_sigma_sn.pdf` is drawn from `../noise_forecast/v2/forecast_v2_perbin.csv`. That CSV comes from a separate forecast in the `cii_noise` env (see `../noise_forecast/README.md`).
- **Step 6, copying to the paper.** `python paper_figures.py --copy-to /path/to/cross_emu_paper` copies the figures into the paper's `figures/` folder and the two MCMC tables into its `sections/` folder. It overwrites what is there. `paper_plots.ipynb` does the same when `COPY_TO_PAPER = True`.

### Which script makes each paper item

| Paper item | File | Made by |
|---|---|---|
| Fig. 1, architecture | `architecture.pdf` | `architecture_fig.py` |
| Fig. 2, training loss | `training_loss.pdf` | `history_v2.npy` |
| Fig. 3, predicted vs true | `pred_vs_true.pdf` | model + `validation.py` (R²) |
| Fig. 4, per-bin metrics | `per_kbin_metrics.pdf` | `validation.py` |
| Fig. 5, fractional-error CDF | `relative_error_cdf.pdf` | model |
| Figs 6, 7, MC-Dropout residuals and calibration | `standardised_residuals.pdf`, `calibration_curve.pdf` | `validation.py` (`mc_dropout.npz`) |
| Fig. 8, learning curve | `stability.pdf` | `network_grid.py` |
| Fig. 9, sensitivity | `sensitivity.pdf` | `validation.py` |
| Figs 10 to 15, MCMC | `mcmc_trace_case1.pdf`, `mcmc_ess_tau.pdf`, `mcmc_corner_case{0,1,4}.pdf`, `parameter_recovery.pdf`, `mcmc_coverage.pdf` | `mcmc.py` |
| Fig. 16, noise forecast | `fig_v2_sigma_sn.pdf` | `../noise_forecast/v2/` |
| Fig. B1, network grid | `hpo_grid.pdf` | `network_grid.py` |
| Fig. C1, corners for Cases 2 and 3 | `mcmc_corner_case{2,3}.pdf` | `mcmc.py` |
| Tables 2, 4 | rows in `results/tables/` | `validation.py` |
| Table 5 | CV rows in `results/tables/cv_rows.tex`; NLPD in `results/validation/validation.json` | `network_grid.py`, `validation.py` |
| Tables 6, C1 | `results/mcmc_v3/table_mcmc_{main,all}.tex`, which the paper `\input`s | `mcmc.py` |
| Table A1 | `results/tables/ablation_v1_rows.tex` | `ablation_v1.py` |
| Table B1 | `results/tables/network_grid_rows.tex` | `network_grid.py` |

The figure numbers follow the order in which the figures appear in the paper. Check them against the compiled PDF if the paper changes.

**How the hand-typed tables were checked.** Tables 2, 4, A1 and B1 are typed into the paper's `.tex` files. On 17 December 2026 the generated rows were compared with them, and every value agreed.

## Method in brief

**Data.** There are 7204 simulations, each with three parameters and Δ²_× in five k bins (`../data/`).
- The test set is 20% (1441 simulations), from `train_test_split(random_state=42)`.
- Keras holds out the **last** 15% of the remaining rows (865) for validation. That leaves 4898 simulations for training.

**Network.**
- Inputs are standardised (StandardScaler over all 7204).
- Each output bin is transformed as arcsinh(y/σ_i), with σ_i the standard deviation of the training rows.
- The network is a residual MLP: a dense input projection, then 6 pre-activation residual blocks of 64 units (BN → Dense(ELU) → BN → Dense → Dropout 0.05 → add → ELU), then BN and a linear output.
- The loss is MSE in arcsinh space. Training uses legacy Adam with learning rate 5×10⁻⁴ and batch size 64, ReduceLROnPlateau (×0.5, patience 30), and early stopping with patience 80.

**MC Dropout.** There are 300 passes with dropout on, seeded with 1234.

**Sensitivity.** S_ij = ⟨|∂Δ²_i/∂θ̃_j|⟩, where θ̃_j is θ_j divided by its prior width. The average is over 5000 points drawn uniformly from the prior (seed 7), with centred differences of 10⁻³ prior widths.

**MCMC** (`mcmc.py` docstring).
- The likelihood is Gaussian with C = diag(σ_d²) + C_emu:
  - σ_d is the larger of |d|/√N_modes and 10% of max|d|.
  - C_emu is the residual covariance on the 1391 test simulations that are not mock cases.
- There are 50 mock cases.
- The sampler is emcee with 24 walkers started uniformly over the prior, and a fixed seed per case.
- Chains are 10 000 steps (3000 burn-in). Cases 1 and 3, and any chain shorter than 50 τ̂, run 60 000 steps (10 000 burn-in).
- `python mcmc.py --checks` also reruns Cases 0 to 4 with a second seed (`seed2/`) and without C_emu (`noemu/`).

## Results

```
results/
├── validation/
│   ├── validation.json      split sizes, dataset summary, point metrics,
│   │                        MC-Dropout calibration, sensitivity matrices
│   └── mc_dropout.npz       MC-Dropout mean, std and standardised residuals
├── network_grid/
│   ├── runs/*.json          one file per training (78)
│   └── summary.json         grid, CV and learning-curve summaries
├── ablation_v1.json         v1 vs v2 metrics (both test sets)
├── mcmc_v3/
│   ├── caseNN.npz           chain thinned x10 (float32), truth, mock data,
│   │                        sigma_d, seed, tau, ESS, quantiles, coverage
│   ├── setup.npz            test indices of the 50 cases, C_emu
│   ├── summary.txt          coverage and per-case table
│   ├── table_mcmc_main.tex  Table 6 (complete tabular)
│   ├── table_mcmc_all.tex   Table C1 (complete tabular)
│   ├── seed2/               cases 0-4, second seed
│   └── noemu/               cases 0-4, no emulator covariance
└── tables/                  LaTeX rows of the hand-typed tables, for checking
```

`mcmc.load_case(path)` reads a case file and returns the samples after burn-in as `flat`. `mcmc.collect()` stacks all the cases.

## Known data issues

**818 training rows do not match their stored spectra.** These are the rows with raw M_h,min ∈ {10, 93.16, 134.74}. The rows are left in the data, so the published model was trained on them. MCMC cases drawn from them are flagged in `summary.txt` and Table C1: Cases 3, 24, 31, 33 and 35. Case 3's "truth" spectrum is essentially zero.

**There are 378 all-zero spectra.** They come from fully ionised boxes (x_HI = 0) and are physical, not missing data.
