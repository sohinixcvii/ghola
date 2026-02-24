# Cross-Power Spectrum Emulator

Fast neural-network surrogate for the 21 cm × galaxy cross-power spectrum during the Epoch of Reionisation (EoR).  Replaces expensive radiative-transfer simulations (~hours each) with millisecond-speed predictions, enabling MCMC parameter inference.

---

## Quick start

```bash
# 1. Activate the conda environment
conda activate cii_emu

# 2. (optional) explore the original model
jupyter notebook Cross_emu_revisit.ipynb

# 3. Train the improved v2 emulator
cd emulator_v2
python train_v2.py
# → saves cross_model_v2_best.h5, arcsinh_scale.npy, param_scaler_*.npy

# 4. Interactive analysis
jupyter notebook Cross_emu_v2.ipynb
```

---

## Repository layout

```
Cross_Emu/
├── data/                        # simulation inputs/outputs
│   ├── params_silva             # (7204 × 3) parameter sets
│   ├── data_amp_total_silva     # (7204 × 5) cross-power amplitudes / 10
│   ├── k                        # 5 wavenumber bin centres  [Mpc⁻¹]
│   └── nbins                    # number of Fourier modes per bin
│
├── emulator_v2/                 # ← improved emulator (this work)
│   ├── train_v2.py              # standalone training + evaluation script
│   ├── Cross_emu_v2.ipynb       # interactive analysis notebook
│   └── figures/                 # generated plots
│
├── Cross_emu_revisit.ipynb      # original analysis notebook (v1)
├── functions.py                 # v1 model builder + utilities
├── ann_input.py                 # v1 hyperparameter config
├── functions_mcmc.py            # CosmoHammer likelihood module
├── mcmc_input.py                # MCMC bounds and starting points
├── Cross_emu.py                 # v1 training script
├── Hyperparameter_tuning_amp.py # HyperBand/Bayesian HPO
├── MCMC.py / MCMC_emcee*.py     # sampling scripts
└── MANUAL.md                    # full technical documentation
```

---

## Requirements

| Package | Version |
|---------|---------|
| tensorflow-macos | 2.13 |
| keras | 2.13 |
| keras-tuner | 1.4.8 |
| numpy | ≥1.24 |
| scipy | ≥1.10 |
| scikit-learn | ≥1.7 |
| matplotlib | ≥3.7 |

All dependencies are installed in the `cii_emu` conda environment.

---

## v1 → v2: key improvements

| | v1 | v2 |
|---|---|---|
| Output encoding | 10 neurons: 5 sign-bits + 5 amplitude/100 | 5 neurons: `arcsinh(dpk/σₖ)` |
| Sign handling | Hard threshold at 0.5 → discontinuity | Continuous through zero |
| Architecture | 52 × Dense(72, ELU) | 6 Residual blocks × 64 units + BatchNorm |
| Loss | MSE on encoded outputs | MSE in arcsinh space ≈ fractional-error loss |
| LR policy | Fixed 2 × 10⁻⁵ | ReduceLROnPlateau from 5 × 10⁻⁴ |
| Evaluation | Global R², NRMSE | Per-k-bin Acc@5/10/20%, R², NRMSE |

---

## Training the v2 emulator

```bash
cd emulator_v2
python train_v2.py
```

The script will:
1. Load data from `../data/`
2. Standardise inputs and apply the arcsinh output transform
3. Build and train the residual MLP
4. Print per-k-bin fractional accuracy at 5 %, 10 %, 20 % thresholds
5. Save model, scalers, training history, and diagnostic plots

### Changing hyperparameters

Edit the `HP` dict at the top of `train_v2.py`:

```python
HP = dict(
    n_res_blocks = 6,    # number of residual blocks (try 8–10 for higher accuracy)
    n_units      = 64,   # neurons per layer          (try 96–128)
    dropout_rate = 0.05, # regularisation
    lr           = 5e-4, # initial learning rate
)
```

---

## Using the emulator in MCMC

```python
from emulator_v2.train_v2 import make_predictor

predict = make_predictor(
    model_path      = 'emulator_v2/cross_model_v2_best.h5',
    scale_path      = 'emulator_v2/arcsinh_scale.npy',
    param_mean_path = 'emulator_v2/param_scaler_mean.npy',
    param_std_path  = 'emulator_v2/param_scaler_std.npy',
)

# params in physical units: [Mhmin (10^10 M☉/h), Nion, Rmfp (Mpc)]
dpk_pred = predict([[2.95, 110.0, 20.7]])   # shape (1, 5)
```

---

## Branches

| Branch | Description |
|--------|-------------|
| `main` | Production v1 model (cross_model_silva.h5) |
| `v2-improved-emulator` | arcsinh + residual MLP v2 emulator |

---

## References

- Silva et al. (2013): original cross-power spectrum simulations
- CosmoHammer documentation: https://cosmo-docs.phys.ethz.ch/cosmoHammer
- emcee documentation: https://emcee.readthedocs.io
