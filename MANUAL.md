# Cross-Power Spectrum Emulator — Technical Manual

---

## Table of contents

1. [Problem statement](#1-problem-statement)
2. [Physical background](#2-physical-background)
3. [Dataset description](#3-dataset-description)
4. [Data pipeline](#4-data-pipeline)
5. [v1 emulator architecture](#5-v1-emulator-architecture)
6. [v1 failure analysis](#6-v1-failure-analysis)
7. [v2 emulator architecture](#7-v2-emulator-architecture)
8. [Training procedure](#8-training-procedure)
9. [Evaluation metrics](#9-evaluation-metrics)
10. [MCMC integration](#10-mcmc-integration)
11. [Achieving 90 %+ per-k-bin accuracy](#11-achieving-90-per-k-bin-accuracy)
12. [File reference](#12-file-reference)

---

## 1. Problem statement

We want an emulator `f : θ → P(k)` that maps a 3-dimensional astrophysical parameter vector

```
θ = (Mhmin,  Nion,  Rmfp)
```

to the 5-bin cross-power spectrum

```
P(k) = (Δ²(k₀), Δ²(k₁), Δ²(k₂), Δ²(k₃), Δ²(k₄))
```

evaluated at fixed wavenumbers `k = [0.136, 0.244, 0.437, 0.781, 1.396]` Mpc⁻¹.

**Goal**: achieve ≥ 90 % fractional accuracy (|pred − true| / |true| < 10 %) at **every** k-bin on held-out test data (excluding near-zero samples where the fractional metric is physically ill-defined).

**Motivation**: Each simulation run takes O(hours) on a supercomputer. The emulator replaces this with a < 1 ms forward pass, enabling thousands of MCMC likelihood evaluations per second.

---

## 2. Physical background

### Cross-power spectrum

The 21 cm × galaxy (or 21 cm × CII) cross-power spectrum quantifies the spatial correlation between the 21 cm brightness temperature fluctuations and galaxy overdensity at the same redshift during the Epoch of Reionisation (EoR, z ≈ 6–12).

The dimensionless power spectrum is defined as:

```
Δ²(k) = k³ / (2π²) × P(k)
```

where `P(k)` is the 3D power spectrum.

### Why the spectrum can change sign

The cross-correlation is positive when both fields are overdense in the same regions. During EoR, ionised bubbles form preferentially around the most massive halos (galaxies). Inside these bubbles the 21 cm signal is suppressed, creating an *anti-correlation* between 21 cm and galaxy density. The sign of `Δ²(k)` depends sensitively on the ionisation state, parameterised by the neutral fraction `x_HI`.

This sign-changing behaviour is the primary challenge for emulation: the power spectrum passes through zero as parameters change, and any discontinuous representation of the sign will fail near these boundaries.

### Parameters

| Symbol | Description | Physical range |
|--------|-------------|---------------|
| `Mhmin` | Minimum halo mass for star formation | 0.073 – 5.99 × 10¹⁰ M☉/h |
| `Nion` | Ionisation efficiency per stellar baryon | 10 – 200 |
| `Rmfp` | Mean free path of ionising photons | 1.12 – 40.32 Mpc |

Raw parameter values in the dataset encode `Mhmin` as an integer 1–820 (approximate); conversion to physical units requires `× 0.0073 × 10¹⁰ M☉/h`.

---

## 3. Dataset description

### Files

| File | Shape | Contents |
|------|-------|----------|
| `data/params_silva` | (7204, 3) | `(Mhmin_raw, Nion, Rmfp)` — raw integer + floats |
| `data/data_amp_total_silva` | (7204, 5) | `Δ²(k) / 10` — divided by 10 for storage |
| `data/k` | (5,) | Wavenumber bin centres [Mpc⁻¹] |
| `data/nbins` | (5,) | Number of Fourier modes per bin |
| `data/xhi_params` | (7204, 4+) | Neutral fraction and related quantities per simulation |
| `data/data_sign_silva_total` | (7204, 10) | Legacy: columns 0–4 = binary sign, 5–9 = `|Δ²|/10` |

### Statistics

```
Total simulations  : 7204
k-bin 0 (k=0.136) : min=-574   max=+139   std=150   n_zeros(|Δ²|<1)=441
k-bin 1 (k=0.244) : min=-831   max=+235   std=221   n_zeros=445
k-bin 2 (k=0.437) : min=-1295  max=+333   std=304   n_zeros=461
k-bin 3 (k=0.781) : min=-1392  max=+313   std=318   n_zeros=504
k-bin 4 (k=1.396) : min=-781   max=+327   std=163   n_zeros=543
```

**Key observation**: k-bin 4 has 3266 positive vs 3560 negative samples (nearly 50/50), making it the hardest bin for sign prediction and the primary source of v1 failures.

---

## 4. Data pipeline

### Loading and unit conversion

```python
params = np.loadtxt('data/params_silva')
params[:, 0] *= 0.0073         # integer → physical Mhmin
dpk    = np.loadtxt('data/data_amp_total_silva') * 10.0   # undo /10 storage
k      = np.loadtxt('data/k')
```

### v1 encoding (legacy)

The v1 pipeline stores and predicts a 10-element vector:

```
output[0:5]  = binary sign flag  (0 = negative, 1 = positive)
output[5:10] = |Δ²(k)| / 100
```

Reconstruction uses a hard threshold:

```python
def inv_tr2(y):
    # columns 0:5 = sign neurons, columns 5:10 = amplitude
    for j in range(5):
        if abs(y[j]) < 0.5:
            dpk[j] = -100 * abs(y[j+5])   # negative
        else:
            dpk[j] =  100 * abs(y[j+5])   # positive
```

**Problem**: the threshold at 0.5 creates a **hard discontinuity** in the loss landscape around sign-change boundaries. Predictions just above or below 0.5 reconstruct to ±dpk, creating enormous fractional errors.

### v2 encoding (arcsinh transform)

```python
# Fit on training data only
scale = np.std(dpk_train, axis=0)          # per-k-bin scale factor
dpk_t = np.arcsinh(dpk / scale)            # forward transform

# Inverse transform for evaluation / MCMC
dpk_reconstructed = np.sinh(dpk_t) * scale
```

Properties of arcsinh:
- Maps ℝ → ℝ continuously through zero — **no discontinuity at sign changes**
- For large |x|: `arcsinh(x/σ) ≈ sign(x) · log(2|x|/σ)` → log compression of dynamic range
- For small |x|: approximately linear → smooth gradients near zero
- MSE in arcsinh space ≈ fractional-error loss for large |Δ²|, absolute-error loss near zero

### Input standardisation

```python
from sklearn.preprocessing import StandardScaler
scaler   = StandardScaler().fit(params_train)
params_t = scaler.transform(params)    # zero-mean, unit-variance per parameter
```

---

## 5. v1 emulator architecture

### Network topology

```
Input (3)
  → Dense(3, linear)           # identity-like projection
  → [Dense(72, ELU) × 52]      # 52 hidden layers
  → Dropout(0.158)              # single dropout layer (at end only)
  → Dense(10, linear)           # output: 5 sign + 5 amplitude neurons
```

### Hyperparameters (from HyperBand search)

| Parameter | Value |
|-----------|-------|
| Hidden layers | 52 |
| Neurons/layer | 72 |
| Activation | ELU |
| Dropout rate | 0.158 |
| Learning rate | 2.02 × 10⁻⁵ |
| Optimizer | Adam (legacy, M-series compatible) |
| Loss | MSE |
| Batch size | 64 |
| Early stopping patience | 40 |

### Performance (v1)

| Metric | Value |
|--------|-------|
| Global R² | 0.969 |
| Global NRMSE | 0.021 |
| Cases with mean frac. err. > 50% | ~509 / 7204 (7%) |

---

## 6. v1 failure analysis

### Root causes of high-error cases

1. **Sign encoding discontinuity**: The threshold-at-0.5 reconstruction creates a hard discontinuity. Predictions within ε of the threshold map to ±Δ²(k), causing fractional errors that diverge as |Δ²| → 0.

2. **k-bin 4 is ~50/50 positive/negative**: With 3266 positive and 3560 negative samples, the sign neuron must operate near its decision boundary for a substantial fraction of the parameter space. Small regression errors in the sign neuron propagate to huge fractional errors.

3. **No per-k-bin loss weighting**: MSE on the 10-element encoded output treats all bins and samples uniformly. Bins with large |Δ²| dominate; near-zero cases (where fractional accuracy is critical for MCMC) are deprioritised.

4. **Dynamic range mismatch**: Standard deviations range from 150 (k-bin 0) to 318 (k-bin 3). The uniform /100 normalisation does not account for this spread.

5. **Deep narrow architecture without residual connections**: 52 sequential Dense layers risk vanishing/exploding gradients; no skip connections to aid gradient flow.

### Error distribution by k-bin

Fractional errors cluster at near-zero |Δ²| values for every k-bin — the sign-change boundary is the primary locus of failure. K-bin 4 has the broadest error distribution due to its balanced positive/negative split.

---

## 7. v2 emulator architecture

### Network topology

```
Input (3)
  → Dense(64, ELU, he_normal)            # input projection
  → [ResBlock(64) × 6]                   # 6 pre-activation residual blocks
  → BatchNormalization()
  → Dense(5, linear)                     # direct dpk output (arcsinh space)

ResBlock(n_units):
    BN → Dense(n_units, ELU, he_normal)
       → BN → Dense(n_units, he_normal)
       → Dropout(rate)
       → Add(residual)
       → ELU
```

### Hyperparameters (v2 defaults)

| Parameter | Value | Notes |
|-----------|-------|-------|
| Residual blocks | 6 | Increase to 8–10 for higher accuracy |
| Units/block | 64 | Increase to 96–128 if needed |
| Dropout rate | 0.05 | Light regularisation |
| Initial LR | 5 × 10⁻⁴ | Reduced by ReduceLROnPlateau |
| LR reduction factor | 0.5 | When val_loss stagnates for 30 epochs |
| Min LR | 1 × 10⁻⁷ | |
| Optimizer | Adam (legacy) | Required for M-series Mac stability |
| Loss | MSE | Applied in arcsinh-transformed space |
| Batch size | 64 | |
| Early stopping patience | 80 epochs | |
| Max epochs | 2000 | |

### Parameter count

With 6 residual blocks, 64 units:
- Input projection: 3 × 64 + 64 = 256
- Each ResBlock: 2 × (64 × 64 + 64) = 8448 (×6 = 50,688)
- Output layer: 64 × 5 + 5 = 325
- BatchNorm layers: ~256 additional parameters
- **Total: ~51,525 parameters** (≈ 112 training samples per parameter)

---

## 8. Training procedure

### Workflow

```
data/params_silva  ──┐
                     ├──► StandardScaler ──► params_t  ──────────────────────┐
data/data_amp_total  ┘                                                         │
  × 10                                                                         │
      │                                                                        │
      ▼                                                              train_test_split
  ArcSinhTransform.fit(y_train) ──► dpk_t                                      │
                                                                               ▼
                                                              ResidualMLP.fit(params_t, dpk_t)
                                                                               │
                                              ┌────────────────────────────────┘
                                              │
                              model.predict → dpk_t_pred
                                              │
                              ArcSinhTransform.inverse_transform → dpk_pred
                                              │
                              evaluate_per_kbin(dpk_true, dpk_pred, k)
```

### Data split

- 80 % training (5763 samples)
- 20 % test (1441 samples), held out completely
- Within training: 15 % validation for early stopping and LR reduction

### Preventing data leakage

The `ArcSinhTransform.scale_` is computed **only on the training portion** of the data before the train/test split. This ensures the test set is fully unseen.

### Running training

```bash
conda activate cii_emu
cd emulator_v2
python train_v2.py
```

Output files:
- `cross_model_v2_best.h5` — best checkpoint by validation loss
- `cross_model_v2.h5` — final epoch model
- `arcsinh_scale.npy` — per-k-bin scale factors (shape: 5,)
- `param_scaler_mean.npy` — StandardScaler mean (shape: 3,)
- `param_scaler_std.npy` — StandardScaler std (shape: 3,)
- `history_v2.npy` — training history dictionary
- `figures/` — diagnostic plots

---

## 9. Evaluation metrics

### Per-k-bin fractional accuracy

For each k-bin `i` separately, we compute the fraction of test samples with fractional error below a threshold:

```
Acc@T(i) = mean( |pred_i - true_i| / |true_i|  < T,
                 over all samples where |true_i| > abs_floor )
```

Default `abs_floor = 1.0` (in units of Δ²). Samples with |Δ²| < abs_floor are near zero-crossings where fractional error is dominated by noise rather than model error; they are excluded from Acc@T but included in R² and NRMSE.

### Other metrics

| Metric | Formula |
|--------|---------|
| R² | `1 - SS_res / SS_tot` (sklearn convention) |
| NRMSE | `RMSE / (max - min)` of true values |
| Mean fractional error | `mean(|pred - true| / |true|)` |

### Interpretation

The target `Acc@10% ≥ 90%` means: for at least 90% of test samples (with |Δ²| > 1), the emulator's prediction is within 10% of the simulation value, at **every** k-bin independently.

---

## 10. MCMC integration

### Likelihood function (existing)

The CosmoHammer and emcee pipelines use a Gaussian likelihood weighted by the shot-noise covariance:

```
cov_i = Δ²_data(k_i)² / N_modes(k_i)

log L = -0.5 × Σ_i [ (Δ²_emu(k_i) - Δ²_data(k_i))² / cov_i ]
```

### Using the v2 emulator in MCMC

Replace the `functions_mcmc.py` model call with the v2 predictor:

```python
# In functions_mcmc.py or your likelihood module:
from emulator_v2.train_v2 import make_predictor

_predict = make_predictor(
    model_path      = 'emulator_v2/cross_model_v2_best.h5',
    scale_path      = 'emulator_v2/arcsinh_scale.npy',
    param_mean_path = 'emulator_v2/param_scaler_mean.npy',
    param_std_path  = 'emulator_v2/param_scaler_std.npy',
)

def model_prediction(params_physical):
    """params_physical = [Mhmin (10^10 M_sun/h), Nion, Rmfp (Mpc)] — all physical units."""
    return _predict(np.atleast_2d(params_physical))[0]
```

The `make_predictor` function handles:
- Input standardisation (all parameters in physical units)
- arcsinh inverse transform
- Returns `dpk` in physical units (Δ²)

### Prior bounds (unchanged from v1)

```python
prior_bounds = {
    "mhmin": (0.073, 5.99),   # 10^10 M_sun/h, physical
    "nion" : (10.0, 200.0),
    "rmfp" : (1.12, 40.32),   # Mpc
}
```

---

## 11. Achieving 90 %+ per-k-bin accuracy

### What limits fractional accuracy near zero

For samples where |Δ²_true(k)| ≈ 0 (sign-change boundary), any prediction away from zero will produce infinite fractional error. This is a **physical** limitation, not a model one. The arcsinh transform minimises this by training with an effective absolute-error loss near zero.

**Recommendation**: set `abs_floor ≥ 1.0` when reporting accuracy. Values below this are at the noise floor of the simulations.

### Ordered roadmap to reach ≥ 90 % Acc@10 % at all k-bins

| Step | Change | Expected gain | Effort |
|------|--------|---------------|--------|
| 1 | Switch to arcsinh + residual MLP (v2, this work) | Largest gain; fixes sign discontinuity | Done |
| 2 | Increase `n_res_blocks` to 8–10 | Moderate | 5 min |
| 3 | Increase `n_units` to 96–128 | Moderate | 5 min |
| 4 | Custom pseudo-fractional loss (see below) | Targets fractional metric directly | 20 min |
| 5 | Per-k-bin separate models | Allows per-bin tuning | 30 min |
| 6 | Sample-weighting: down-weight near-zero cases | Focuses capacity on well-constrained regions | 20 min |
| 7 | Additional simulations at sign-boundary | Fundamentally reduces ambiguity | Days |

### Custom pseudo-fractional loss (Option 4)

```python
import tensorflow as tf

def pseudo_fractional_loss(scale, floor_frac=0.05):
    """MSE weighted by inverse amplitude in original (non-arcsinh) space."""
    scale_tf = tf.constant(scale, dtype=tf.float32)
    floor    = floor_frac * scale_tf

    def loss(y_true_t, y_pred_t):
        y_true  = tf.sinh(y_true_t) * scale_tf
        y_pred  = tf.sinh(y_pred_t) * scale_tf
        denom   = tf.maximum(tf.abs(y_true), floor)
        return tf.reduce_mean(tf.square((y_pred - y_true) / denom))

    return loss

# Usage:
model.compile(
    optimizer=tf.keras.optimizers.legacy.Adam(5e-4),
    loss=pseudo_fractional_loss(asn_tf.scale_),
    metrics=['mse'],
)
```

### Per-k-bin separate models (Option 5)

Train 5 independent `3 → 1` models using the same arcsinh transform per bin:

```python
models = []
for i in range(5):
    m = build_model(n_in=3, n_out=1, n_res_blocks=8, n_units=64)
    m.fit(X_tr, y_tr[:, i:i+1], ...)
    models.append(m)

# Prediction
dpk_pred = np.hstack([
    asn_tf.scale_[i] * np.sinh(models[i].predict(X_te))
    for i in range(5)
])
```

---

## 12. File reference

### Core files

| File | Purpose |
|------|---------|
| `emulator_v2/train_v2.py` | v2 training script (standalone, imports nothing from v1) |
| `emulator_v2/Cross_emu_v2.ipynb` | Interactive analysis, v1 vs v2 comparison |
| `functions.py` | v1 model builder, `inv_tr`, `inv_tr2`, `par_tr_std_sc` |
| `ann_input.py` | v1 hyperparameters and Keras metric definitions |
| `functions_mcmc.py` | CosmoHammer Core + Likelihood modules |
| `mcmc_input.py` | Prior bounds, MCMC starting positions, walker counts |
| `Cross_emu.py` | v1 training entry point |
| `Cross_emu_revisit.ipynb` | v1 analysis and benchmarking |
| `Hyperparameter_tuning_amp.py` | HyperBand / Bayesian HPO for v1 |

### MCMC files

| File | Purpose |
|------|---------|
| `MCMC.py` | CosmoHammer controller |
| `MCMC_emcee.py` | emcee-based sampling |
| `MCMC_emcee_raghu.py` | Alternative emcee implementation |
| `MCMC_plots.ipynb` | Corner plot visualisation |

### Saved models

| File | Architecture | R² | Notes |
|------|-------------|-----|-------|
| `cross_model_silva.h5` | 52 × Dense(72) sign+amp | 0.969 | v1 production |
| `cross_bestmodel_silva.h5` | Same, best checkpoint | 0.969 | v1 best val_loss |
| `emulator_v2/cross_model_v2_best.h5` | 6 ResBlock(64) arcsinh | 0.9953 | v2 (465 epochs) |

### Data files

| File | Shape | Units | Notes |
|------|-------|-------|-------|
| `data/params_silva` | (7204, 3) | raw, raw, Mpc | Mhmin needs ×0.0073 |
| `data/data_amp_total_silva` | (7204, 5) | Δ²/10 | multiply by 10 to get Δ² |
| `data/data_sign_silva_total` | (7204, 10) | mixed | legacy v1 encoding |
| `data/k` | (5,) | Mpc⁻¹ | k-bin centres |
| `data/nbins` | (5,) | dimensionless | Fourier modes per bin |
| `data/xhi_params` | (7204, ≥4) | dimensionless | column 3 = neutral fraction x_HI |
| `data/params_train_silva` | (≤7204, 3) | raw | pre-split training params |
| `data/params_test_silva` | (≤7204, 3) | raw | pre-split test params |
| `data/pk_train_silva` | (≤7204, 10) | Δ²/10 | legacy v1 format |
| `data/pk_test_silva` | (≤7204, 10) | Δ²/10 | legacy v1 format |
