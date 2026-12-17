# archive/

Superseded code, results, figures and notes, moved here on 2026-12-17 when
`emulator_v2/` was consolidated so that it reproduces every number and figure in
the paper. Nothing in `emulator_v2/` imports or reads anything in this folder.

This folder is in `.gitignore`: it is kept locally and is not part of the
release (see the warning about `compute_paper_values.py` below).

## code/

| File | What it was | Replaced by |
|---|---|---|
| `validate_and_mcmc.py` | Validation metrics, MC Dropout, sensitivity, 5-fold CV, training-size stability, MCMC, and all their plots, in one script | `validation.py`, `network_grid.py`, `mcmc.py`, `plots.py` |
| `replot_paper_figures.py` | Redrew some paper figures from cached results | `paper_figures.py` |
| `compute_paper_values.py` | Printed numbers for the paper's tables; drew `gp_fits.pdf`, `architecture.pdf` and `hpo_results.pdf` | `validation.py`, `ablation_v1.py`, `architecture_fig.py` |
| `Cross_emu_v2.ipynb` | Early interactive notebook for the v2 emulator | `paper_plots.ipynb` |

Known problems with this code, which is why it was replaced:

- **`run_cross_validation` and `run_stability` did not use the final configuration.** They trained N_res = 4, N_u = 48 networks for at most 150 epochs, with no learning-rate schedule. The learning-curve subsets were drawn with an unseeded `np.random.choice`. Their CV R² of 0.945 and the learning curve are not valid; the paper uses the reruns in `network_grid.py`.
- **`compute_paper_values.py` draws `hpo_results.pdf` from invented numbers.** The values in its section 8 are typed in and given random scatter "to make it look like real HPO data". That figure was never in the paper; the paper's network-size figure (`hpo_grid.pdf`) comes from the 48 real trainings in `network_grid.py`. **Do not publish or reuse this part.**
- **`compute_paper_values.py` decodes the v1 model with the wrong scale.** It multiplies by 100 instead of 1000. `ablation_v1.py` uses the correct decoding.
- **`plot_pred_vs_true` drew a random subset.** It showed 500 of the 1441 test points, chosen by the global numpy RNG.
- **The old sensitivity was taken with respect to standardised parameters on the test set.** The paper's definition uses prior-width units averaged over the prior (`eq:sensitivity`).

## results/

These are the outputs of the code above, kept for the record:
- `mcmc_case{0..4}_{chain,flat,truth}.npy`, `mcmc_summary.txt`: the earlier 5-case MCMC. It started near the truth and had no emulator error in the likelihood. Replaced by `results/mcmc_v3/`.
- `cv_results.npy`, `stability.npy`: the invalid CV and learning curve described above.
- `point_metrics.csv`, `full_summary.txt`, `nlpd_*.npy`, `coverage_*.npy`, `sensitivity.npy`: the old validation outputs.

The point metrics in these files equal the new ones. The old MC-Dropout draws were not seeded explicitly, so the NLPD and the coverage differ from the new ones in the third decimal (NLPD 3.8788 against 3.8795 pooled, and 3.573 against 3.580 in the last bin; the paper quotes the new values).

## figures/

Figures not used in the paper:
- `history_v2.pdf`, `predictions_v2.pdf`, `frac_errors_v2.pdf`: written by the old `train_v2.py`.
- `hpo_results.pdf`: the invented-data figure described above.
- `gp_fits.pdf`: the [CII] auto-power GP. That part was removed from the paper.
- `mcmc_trace_case{0,2,3,4}.pdf`: only the Case 1 trace is in the paper.

## cross_model_v2.h5

The final-epoch save of the published training run. Training used `EarlyStopping(restore_best_weights=True)`, so this file holds essentially the same weights as `cross_model_v2_best.h5`. The paper uses the `_best` file.

## docs/

- `MANUAL.md` (August 2026): development manual. It covers v1 and v2, the v1 failure analysis and an accuracy roadmap.
- `ARCHITECTURE.md` (12 August 2026): implementation reference.

Both describe the old 5-case MCMC (walkers started at the truth, no emulator covariance), the old CV, and the GP baseline. The current description is in `../README.md`.
