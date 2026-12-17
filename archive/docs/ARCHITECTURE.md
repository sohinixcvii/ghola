# Architecture Reference — Cross-Power Spectrum Emulator

Implementation reference for this repository: exact transforms, exact layer
order, exact hyperparameters, exact likelihood algebra. Every number here was
verified against the code and the shipped artefacts on 2026-08-12; §8 lists the
verification commands and §9 records where the code and the rest of the repo's
prose disagree.

`README.md` is the quick start. `MANUAL.md` is the physics and workflow guide.
This file is what you read before changing anything.

**The four components this document was written to specify:**

| Component | Section | Source of truth |
|-----------|---------|-----------------|
| arcsinh transform + inverse | [§3](#3-arcsinh-transform--inverse) | `emulator_v2/train_v2.py` — `ArcSinhTransform` |
| Model architecture | [§4](#4-model-architecture) | `emulator_v2/train_v2.py` — `_res_block`, `build_model` |
| MCMC setup | [§5](#5-mcmc-setup) | `emulator_v2/validate_and_mcmc.py` |
| GP kernel setup | [§6](#6-gp-kernel-setup-external-comparison-baseline) | `emulator_v2/compute_paper_values.py` §5 → sibling CII repo |

---

## 1. What this repository is

This is a **cross-power spectrum emulator project**. It trains a fast neural
surrogate for the 21 cm × galaxy cross-power spectrum during the Epoch of
Reionisation, replacing an O(hours) radiative-transfer simulation with a
sub-millisecond forward pass so that MCMC parameter inference becomes tractable.

The emulator is a **residual multilayer perceptron** (§4) trained on an
**arcsinh-transformed** target (§3):

```
f : θ = (Mhmin, Nion, Rmfp)  ⟼  Δ²_×(k)  at 5 fixed wavenumbers
```

Everything else in the repo — validation, uncertainty quantification, MCMC
recovery tests, paper tables — is built on that one model. §6's Gaussian Process
is the sole exception: it is an external baseline for a *different* spectrum,
loaded for one comparison table, and it is not an emulator of the cross-power
spectrum.

### 1.1 Pipeline

```
data/params_silva ──► ×0.0073 on col 0 ──► StandardScaler ──┐  (fit on ALL rows, §3.5)
                                                            │
data/data_amp_total_silva ──► ×10 ──────────────────────────┤
                                                            ▼
                                              train_test_split(0.20, seed=42)
                                                            │
                                    ┌───────────────────────┴──────────┐
                                    ▼                                  ▼
                        ArcSinhTransform.fit(y_train)              (test held out)
                                    │
                                    ▼
                    build_model() ──► CrossEmu_v2 ──► fit(validation_split=0.15)
                                    │
                    ┌───────────────┼────────────────────┐
                    ▼               ▼                    ▼
        cross_model_v2_best.h5   arcsinh_scale.npy   param_scaler_{mean,std}.npy
                    │
                    ├──► validate_and_mcmc.py ──► results/, figures/
                    ├──► compute_paper_values.py ──► paper tables
                    └──► make_predictor() ──► external MCMC drivers
```

### 1.2 Files

| File | Role |
|------|------|
| `emulator_v2/train_v2.py` | **Core module.** Data loading, `ArcSinhTransform`, `build_model`, evaluation, plots, `make_predictor`. Everything else imports from here. |
| `emulator_v2/validate_and_mcmc.py` | Validation suite + emcee parameter recovery. Imports `load_data`, `ArcSinhTransform`, `build_model`, `SEED`, `TEST_FRAC`, `VAL_FRAC`. |
| `emulator_v2/compute_paper_values.py` | Paper tables and figures. Also generates `figures/architecture.pdf` and `figures/hpo_results.pdf`. |
| `emulator_v2/Cross_emu_v2.ipynb` | Interactive walkthrough of the same pipeline (26 cells). |
| `emulator_v2/cross_model_v2_best.h5` | Best-validation checkpoint — the model every downstream script loads. |
| `emulator_v2/cross_model_v2.h5` | Final-epoch model. Identical architecture; not used downstream. |
| `emulator_v2/arcsinh_scale.npy` | `ArcSinhTransform.scale_`, shape (5,). |
| `emulator_v2/param_scaler_{mean,std}.npy` | `StandardScaler` state, shape (3,). |
| `emulator_v2/history_v2.npy` | Training history dict: `loss`, `rmse`, `val_loss`, `val_rmse`, `lr`. |

Reproducibility constants, all in `train_v2.py` and imported everywhere else:
`SEED = 42`, `TEST_FRAC = 0.20`, `VAL_FRAC = 0.15`, `EPOCHS = 2000`,
`BATCH_SIZE = 64`, `PATIENCE = 80`.

---

## 2. Data

### 2.1 Inputs

`load_data()` reads four files from `../data` and applies two unit corrections:

```python
params = np.loadtxt(f"{data_dir}/params_silva")
params[:, 0] *= 0.0073                                        # raw int → 10^10 M☉/h
dpk    = np.loadtxt(f"{data_dir}/data_amp_total_silva") * 10.0  # undo /10 storage
k      = np.loadtxt(f"{data_dir}/k")
nbins  = np.loadtxt(f"{data_dir}/nbins")
```

7204 samples, 3 parameters, 5 k-bins.

| Quantity | Value |
|----------|-------|
| `k` [Mpc⁻¹] | `[0.136035, 0.244056, 0.437095, 0.781264, 1.395910]` |
| `nbins` (Fourier modes/bin) | `[302, 1853, 10478, 59876, 341274]` |
| `Mhmin` raw → physical | `[10, 800]` → `[0.073, 5.84]` ×10¹⁰ M☉/h — 20 distinct values |
| `Nion` | `[10, 200]` — 22 distinct values |
| `Rmfp` [Mpc] | `[1.12, 40.32]` — 20 distinct values |

The design is a partially-filled grid: 20 × 22 × 20 = 8800 possible nodes, 7204
populated.

### 2.2 Target statistics

Per k-bin, over all 7204 samples, in physical Δ² units:

| k-bin | k [Mpc⁻¹] | min | max | std | negative | positive | exactly 0 |
|-------|-----------|-----|-----|-----|----------|----------|-----------|
| 0 | 0.1360 | −574.0 | +139.0 | 149.51 | 5976 (83.0%) | 847 | 381 |
| 1 | 0.2441 | −831.3 | +235.3 | 220.94 | 5753 (79.9%) | 1073 | 378 |
| 2 | 0.4371 | −1294.9 | +333.4 | 303.80 | 5981 (83.0%) | 845 | 378 |
| 3 | 0.7813 | −1392.2 | +312.8 | 317.50 | 5800 (80.5%) | 1026 | 378 |
| 4 | 1.3959 | −780.8 | +326.9 | 162.63 | 3560 (49.4%) | 3266 | 378 |

Two features drive every design decision downstream:

1. **The target changes sign.** Ionised bubbles form around massive halos and
   suppress 21 cm there, anti-correlating the two fields. `Δ²_×(k)` passes
   through zero as the ionisation state varies. Any representation with a
   discontinuity at the sign boundary fails exactly where the physics is most
   delicate — this is what sank v1's sign-bit encoding, and it is why §3 exists.
2. **k-bin 4 is nearly balanced** (49.4% negative, against 79.9–83.0% for the
   others). Its zero crossing sits in the middle of the sampled parameter space
   rather than at an edge, which makes it the hardest bin — and it is indeed the
   worst performer on every accuracy metric (§7).

### 2.3 The 378 exact zeros are physical, not missing data

378 rows (5.2%) are **exactly zero in all five k-bins simultaneously**. These are
not corrupt entries. Cross-referencing `data/xhi_params` column 3:

```
x_HI for the 378 all-zero rows :  mean 0.00000, min 0.0, max 0.0
x_HI for all other rows        :  mean 0.51220
```

Every one of them has **x_HI = 0 exactly — reionisation complete.** With no
neutral hydrogen there is no 21 cm signal, so the cross-power spectrum is
genuinely, identically zero. Their parameters confirm the physics: relative to
the rest of the suite they have lower `Mhmin` (mean 48.3 vs 424.5 raw — more
galaxies), higher `Nion` (143.7 vs 108.1) and longer `Rmfp` (31.9 vs 20.1) —
all three push toward earlier and more complete reionisation.

Consequences, none of which the code special-cases:

- The **fully-ionised limit is a legitimate part of the training target.** The
  emulator must learn to return 0 there. `arcsinh(0) = 0` and `sinh(0) = 0`
  exactly, so §3's transform represents this regime with no epsilon, no clipping
  and no branch — a concrete advantage over v1, whose sign-bit encoding had no
  clean representation for "identically zero".
- They are **included** in `scale_` (§3.4), in R², and in NRMSE. They are easy
  points, so they inflate R² somewhat relative to a signal-only evaluation.
- They are **excluded** from Acc@X% by `abs_floor = 1.0`, correctly — fractional
  error is undefined at zero.
- The split puts **315 in train and 63 in test**.
- They are a **latent hazard for MCMC** (§5.8): an all-zero observed spectrum
  drives the likelihood covariance to exactly zero.

Three further rows have `Δ²(k₀)` stored as `±0` with the other bins at ~10⁻⁵ —
noise-floor rows, distinct from the 378.

Note that `data/README.md` describes the near-zero samples only as "cases where
|Δ²| ≈ 0 near sign-change boundaries". That conflates two different populations:
genuine sign-crossings (where Δ² is small in *some* bins) and the fully-ionised
x_HI = 0 limit (where it is exactly zero in *all* bins). They need different
handling and should not be described as one thing.

### 2.4 Split

```
train_test_split(params_t, dpk, test_size=0.20, random_state=42)
  → 5763 train / 1441 test
model.fit(..., validation_split=0.15)          # last 15% of the shuffled train array
  → 864 validation / 4899 effective training
```

`validation_split` in Keras takes the **last** fraction of the array *before*
shuffling. Since `train_test_split` already shuffled, this is an unbiased slice.

---

## 3. arcsinh transform + inverse

### 3.1 The class

`ArcSinhTransform` in `emulator_v2/train_v2.py` is the only class in the training
module, and the entire fitted state is one vector:

```python
class ArcSinhTransform:
    """Per-k-bin arcsinh normalisation:  y_t = arcsinh(y / sigma_k)."""

    def fit(self, y):
        self.scale_ = np.std(y, axis=0)          # shape (n_kbins,)
        assert np.all(self.scale_ > 0), "Zero variance in at least one k-bin"
        return self

    def transform(self, y):           return np.arcsinh(y / self.scale_)
    def inverse_transform(self, y_t): return np.sinh(y_t) * self.scale_
    def fit_transform(self, y):       return self.fit(y).transform(y)

    def save(self, path):             np.save(path, self.scale_)

    @classmethod
    def load(cls, path):
        obj = cls(); obj.scale_ = np.load(path); return obj
```

Forward and inverse:

```
y_t = arcsinh(y / σ_k)          σ_k = std(y_train[:, k])
y   = sinh(y_t) · σ_k
```

`sinh(arcsinh(x)) = x` identically, so the round trip is lossless to float
precision — no clipping, no epsilon, no sign branch anywhere in the pipeline.
Because the state is a single array, it round-trips through a bare `.npy` rather
than a pickle, which is why `arcsinh_scale.npy` is portable across TF versions.

### 3.2 Why arcsinh

| Regime | Behaviour | Consequence |
|--------|-----------|-------------|
| \|y\| ≫ σ_k | `arcsinh(y/σ) ≈ sign(y)·log(2\|y\|/σ)` | Log compression of a ~3-decade range |
| \|y\| ≪ σ_k | `arcsinh(y/σ) ≈ y/σ` | Linear and smooth through the zero crossing |
| y = 0 | `arcsinh(0) = 0` exactly | Represents the x_HI = 0 limit (§2.3) exactly |
| all y | `d/dy = 1/√(σ² + y²)` ∈ (0, 1/σ] | Bounded, non-vanishing gradient — unlike `log` or `1/x` |

The payoff: **MSE in arcsinh space behaves as a fractional-error loss where
|Δ²| is large and an absolute-error loss near zero.** That is the correct
weighting for this problem — relative accuracy matters in the tails, and near a
zero crossing relative accuracy is not a meaningful quantity.

Contrast with v1, which predicted 5 sign bits plus 5 amplitudes and reconstructed
with `if abs(y[j]) < 0.5`. That threshold is a hard discontinuity sitting exactly
on the sign boundary: predictions an epsilon either side reconstruct to ±Δ², so
fractional error diverges precisely where the data is densest in k-bin 4.

### 3.3 Fitted scale factors

Shipped in `arcsinh_scale.npy`, reproduced exactly from the split:

```
k [Mpc⁻¹]:   0.1360    0.2441    0.4371    0.7813    1.3959
σ_k      :  149.7639  220.4612  302.9440  318.9788  162.5362
```

Same physical units as `dpk` (after the ×10 correction). Resulting transformed
training range: **[−2.273, +1.449]** — asymmetric, because ~80% of samples are
negative.

### 3.4 Fitting order and the leakage boundary

This is easy to misread, so the exact order from `train_v2.main`:

```python
param_scaler = StandardScaler()
params_t     = param_scaler.fit_transform(params)        # ← fit on ALL 7204 rows

X_tr, X_te, y_tr_raw, y_te_raw = train_test_split(
    params_t, dpk, test_size=TEST_FRAC, random_state=SEED)

asn_tf = ArcSinhTransform().fit(y_tr_raw)                # ← fit on TRAIN targets only
y_tr   = asn_tf.transform(y_tr_raw)
y_te   = asn_tf.transform(y_te_raw)
```

- **Output transform: clean.** Fitted *after* the split, on `y_tr_raw` alone. No
  test target influences `scale_`.
- **Input scaler: not clean.** Fitted on all 7204 rows *before* the split, so
  test rows contribute to the input mean and std. In practice the effect is
  negligible — the parameter grid is a fixed design, so its mean and std are
  properties of the design rather than of the targets — but it is real leakage
  and the pipeline should not be described as leakage-free without qualification.

`MANUAL.md` §8 states the arcsinh scale is computed "only on the training portion
of the data **before** the train/test split", which inverts the actual order. The
code is right; that sentence is not.

`validate_and_mcmc.load_everything()` and `compute_paper_values.py` both replay
this exact sequence with the same seed, so all three scripts see an identical
split, identical scalers, and identical `scale_`. Verified — see §8.

### 3.5 Where the inverse is applied

Five call sites; two inline the arithmetic instead of calling the method:

| Site | Form |
|------|------|
| `train_v2.main` — test evaluation | `asn_tf.inverse_transform(y_pred_t)` |
| `validate_and_mcmc.main` — point metrics | `asn_tf.inverse_transform(y_pred_t)` |
| `validate_and_mcmc.mc_predict` — per MC-Dropout draw | `asn_tf.inverse_transform(model(X, training=True))` |
| `train_v2.make_predictor` | inlined `np.sinh(y_t) * asn_scale` |
| `validate_and_mcmc._make_log_likelihood_vectorized` | inlined `np.sinh(pred_t) * asn_scale` |

The inlined pair avoids constructing an object inside a hot loop and is
numerically identical. If `scale_` semantics change, all five must change
together.

In `mc_predict` the inverse is applied **per draw, before averaging**. Since
`sinh` is non-linear, the physical-space MC-Dropout mean is *not* the inverse of
the arcsinh-space mean. Inverting first is the correct order for the
physical-space predictive distribution that the NLPD and coverage diagnostics
report.

---

## 4. Model architecture

### 4.1 There is no model class

The network is built **functionally** by `build_model()`, which returns a
compiled `keras.Model` named `"CrossEmu_v2"`:

```python
def build_model(n_in=3, n_out=5, n_res_blocks=6,
                n_units=64, dropout_rate=0.05, lr=5e-4) -> keras.Model
```

There is no `ResidualMLP` class or any other subclass of `keras.Model` in this
repository — references to one describe the design, not an importable symbol.
The only class in `train_v2.py` is `ArcSinhTransform`.

### 4.2 Residual block

```python
def _res_block(x, n_units, dropout_rate):
    residual = x
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Dense(n_units, activation="elu", kernel_initializer="he_normal")(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Dense(n_units, kernel_initializer="he_normal")(x)   # linear
    if dropout_rate > 0.0:
        x = keras.layers.Dropout(dropout_rate)(x)
    x = keras.layers.Add()([x, residual])
    x = keras.layers.Activation("elu")(x)
    return x
```

**Pre-activation**: normalisation precedes each Dense, the second Dense is
linear, and the non-linearity comes *after* the residual add. The identity path
from `residual` to `Add` carries no BN, no dropout and no weights, so gradients
reach the input projection undamped.

Dropout sits on the residual branch only — the skip path is never dropped. This
is what makes MC Dropout well-behaved: at inference with `training=True` the
stochasticity perturbs the learned correction while the identity signal stays
intact, so predictive spread grows smoothly instead of collapsing.

### 4.3 Full topology

```
Input(3)  "params"
  → Dense(64, elu, he_normal)                    "input_proj"
  → _res_block(64) × 6
  → BatchNormalization()
  → Dense(5, linear)                             "dpk_arcsinh"
```

46 Keras layers. The output is **linear, in arcsinh space**, converted to
physical Δ² only downstream by `sinh(·) × σ_k`. The network never sees a sign
flag — sign is carried continuously by the sign of the linear output, which is
the whole point of §3.

### 4.4 Parameter count

Read directly from `cross_model_v2_best.h5`:

```
Total          : 53,829
Trainable      : 52,165
Non-trainable  :  1,664     # 13 BatchNorm layers × 128 moving-statistic entries
```

| Component | Params |
|-----------|--------|
| `input_proj` Dense(3→64) | 256 |
| Per residual block: BN 256 + Dense 4160 + BN 256 + Dense 4160 | 8,832 |
| × 6 blocks | 52,992 |
| Final BatchNormalization | 256 |
| Output Dense(64→5) | 325 |
| **Total** | **53,829** |

At 4,899 effective training samples that is ≈ 0.09 samples per parameter. The
model is heavily over-parameterised for the data and relies on BN, dropout and
early stopping rather than capacity control.

`MANUAL.md` §7 quotes ≈51,525, which under-counts the BatchNorm layers.

### 4.5 Compilation

```python
opt = tf.keras.optimizers.legacy.Adam(learning_rate=lr)
model.compile(optimizer=opt, loss="mse",
              metrics=[keras.metrics.RootMeanSquaredError(name="rmse")])
```

`optimizers.legacy.Adam` is deliberate: the non-legacy Adam is unstable on Apple
M-series under `tensorflow-macos` 2.13. Do not "modernise" this line.

| Setting | Value |
|---------|-------|
| `n_res_blocks` / `n_units` / `dropout_rate` / `lr` | 6 / 64 / 0.05 / 5×10⁻⁴ (`HP`) |
| Loss | MSE **in arcsinh space** |
| Batch size / max epochs | 64 / 2000 |
| `EarlyStopping` | `val_loss`, patience 80, `restore_best_weights=True` |
| `ModelCheckpoint` | `cross_model_v2_best.h5`, `save_best_only=True` |
| `ReduceLROnPlateau` | `val_loss`, factor 0.5, patience 30, `min_lr=1e-7` |

### 4.6 The shipped checkpoint

From `history_v2.npy`:

- **485 epochs run**, terminated by `EarlyStopping`.
- **Best epoch 405**, `val_loss = 1.1781 × 10⁻³` (arcsinh-space MSE).
- LR annealed through six halvings:
  `5e-4 → 2.5e-4 → 1.25e-4 → 6.25e-5 → 3.125e-5 → 1.5625e-5 → 7.8125e-6`.

`README.md` says "465 epochs, early stopping at 385". The history file says 485
and 405; use the history file.

---

## 5. MCMC setup

`emulator_v2/validate_and_mcmc.py`. A second, simpler entry point —
`train_v2.make_predictor` — exists for embedding the emulator in an external
likelihood; §5.9 covers it.

### 5.1 Configuration

```python
N_MCMC_CASES  = 5
MCMC_NWALKERS = 24        # 8 × ndim, well above emcee's 2 × ndim minimum
MCMC_NSTEPS   = 3000
MCMC_NBURN    = 600
ndim          = 3

PRIOR = dict(mhmin=(0.073, 5.99), nion=(10.0, 200.0), rmfp=(1.12, 40.32))
PARAM_KEYS = ["mhmin", "nion", "rmfp"]
```

Priors are uniform over the box; outside it the log-probability is `−inf`.

**The `mhmin` upper bound exceeds the data.** Physical `Mhmin` in
`params_silva` tops out at `800 × 0.0073 = 5.84`, but the prior allows 5.99 — a
2.6% extrapolation band the emulator was never trained on. `Nion` and `Rmfp`
bounds match their data ranges exactly.

### 5.2 Likelihood

`_make_log_likelihood_vectorized` precomputes everything step-invariant:

```python
cov     = obs_dpk ** 2 / nbins                     # shot noise per k-bin
min_cov = 0.01 * np.max(np.abs(obs_dpk)) ** 2      # variance floor
cov     = np.maximum(cov, min_cov)
inv_cov = 1.0 / cov
```

```
log L(θ) = −½ Σ_k  (Δ²_emu,k(θ) − Δ²_obs,k)² / cov_k
```

Per step, for the whole ensemble at once:

```python
ps     = (positions[valid] - p_mean) / p_std       # inline StandardScaler
pred_t = model(ps_tf, training=False).numpy()      # ONE batched forward pass
pred   = np.sinh(pred_t) * asn_scale               # inline inverse arcsinh
ll     = -0.5 * np.sum(inv_cov * (pred - obs_dpk)**2, axis=1)
```

Two deliberate choices:

- `model(x, training=False)` rather than `model.predict(x)` — `predict()` carries
  per-call overhead that dominates at this batch size, and dropout must stay
  **off** so the likelihood is deterministic. MC Dropout (`training=True`) is used
  only for uncertainty diagnostics, never inside MCMC.
- Out-of-prior walkers are filtered *before* the forward pass; their entries keep
  the `-np.inf` the output array was initialised with.

### 5.3 The variance floor suppresses the shot-noise term entirely

The floor is not a rarely-triggered safety net — **it is active in every k-bin of
every case, always**, and this is provable rather than empirical:

```
cov_k    = obs_k² / nbins_k  ≤  obs_k² / min(nbins)  =  obs_k² / 302
min_cov  = 0.01 · max_j|obs_j|²  ≥  0.01 · obs_k²          (by definition of max)

obs_k²/302 = 0.0033 · obs_k²  <  0.01 · obs_k²  ≤  min_cov
```

Since `min(nbins) = 302 > 100`, the shot-noise variance is *always* below the
floor. Confirmed numerically: 5/5 bins floored in all 5 cases.

So `nbins` **has no effect on any posterior in this repository**, and the
effective likelihood is not shot-noise-weighted at all:

```
log L(θ) = −½ Σ_k (pred_k − obs_k)² / (0.01 · max_j|obs_j|²)
```

— a flat, unweighted sum of squared residuals with a single effective
per-bin σ = **0.1 × max|obs|**, i.e. 10% of the case's peak amplitude.

This is worth knowing before quoting the likelihood as shot-noise-weighted in a
paper. It is not necessarily the wrong choice: a flat 10%-of-peak error bar is
loosely comparable to the emulator's own per-bin RMSE (§7), so it partially
compensates for §5.8. But it is compensating by accident, and `nbins` being
inert is not what the code's docstring says.

### 5.4 Prior handling — what emcee receives is a log-posterior

```python
sampler = emcee.EnsembleSampler(MCMC_NWALKERS, ndim, log_like_batch, vectorize=True)
```

Despite the name, `log_like_batch` **is** the log-posterior: the prior box is
enforced inside it, returning `-np.inf` out of bounds. The prior is flat, so
`log posterior = log likelihood + const` inside the box and no separate term is
needed.

The module-level `_log_prior(theta)` is **dead code** — defined, never called.
Do not compose it with `log_like_batch`; the bound check would apply twice.

`vectorize=True` hands the full `(nwalkers, ndim)` array to the callable once per
step rather than calling it 24 times — the difference between one batched
TensorFlow call and 24 serial ones.

### 5.5 Walker initialisation

```python
p0 = true_params + 0.05 * (hi - lo) * rng.standard_normal((MCMC_NWALKERS, ndim))
p0 = np.clip(p0, lo, hi)
```

A Gaussian ball centred on the **true** parameters, width 5% of the prior range
per dimension, clipped into the box. RNG seeded `SEED + case_idx`, so each case
is independently reproducible.

This is truth-informed initialisation — appropriate for a recovery test, where
the question is whether the posterior is centred and correctly sized rather than
whether the sampler can locate the mode cold. But it means the reported τ and ESS
describe mixing near the mode and should not be presented as evidence of global
convergence.

### 5.6 Case selection

```python
params_te_phys = param_scaler.inverse_transform(X_te)
idx_grid = np.round(np.linspace(0, len(X_te)-1, N_MCMC_CASES)).astype(int)
# → [0, 360, 720, 1080, 1440]
```

The inline comment says cases are spread "across parameter space", but
`np.linspace` indexes into `X_te`, which is in **shuffled** order. The five cases
are an arbitrary — though deterministic and exactly reproducible — sample, not a
stratified sweep. Cases 2 and 4 both land on `Nion = 20`, and case 2 sits exactly
at the `Mhmin` data maximum of 5.84.

### 5.7 Diagnostics

```python
tau  = sampler.get_autocorr_time(discard=MCMC_NBURN, quiet=True)   # NaN on failure
neff = flat_samples.shape[0]        # (3000 − 600) × 24 = 57,600
ess  = neff / (2 * np.maximum(tau, 1.0))
```

plus posterior median, 68% (16/84) and 95% (2.5/97.5) intervals, bias
`median − truth`, and containment flags.

**The ESS formula carries a factor of 2 that `README.md` omits.** `README.md`
documents `ESS = (nsteps − nburn) × nwalkers / tau`; the code divides by `2τ`.
The values in `results/mcmc_summary.txt` follow the code. The `2τ` convention is
the more conservative and defensible one, but the two must be reconciled before
either number is published.

`quiet=True` downgrades emcee's "chain shorter than 50τ" error to a warning. With
τ up to ~108 and 2400 post-burn-in steps per walker, chains run ~22τ, so these τ
estimates are indicative rather than converged.

Outputs per case `i`: `results/mcmc_case{i}_{chain,flat,truth}.npy`,
`figures/mcmc_{trace,corner}_case{i}.pdf`. Aggregate:
`figures/parameter_recovery.pdf`, `figures/mcmc_ess_tau.pdf`,
`results/mcmc_summary.txt`.

### 5.8 Known limitations

**Emulator error is not propagated.** The likelihood models only the (inert,
§5.3) shot-noise term and its floor. Per-bin emulator RMSE of 9–22 in physical
Δ² units (§7) never enters `cov`, so posteriors are narrower than they should be.
Adding a per-bin emulator-variance term is the natural fix; the floor is a crude
stand-in, not a substitute.

**All-zero observed spectra would break the likelihood.** For one of the 63
fully-ionised test rows (§2.3), `obs_dpk` is identically zero, so
`cov = 0`, `min_cov = 0`, and `inv_cov = 1/0 = inf` → NaN log-probability. The
current `idx_grid` misses all 63, so this has never fired, but any change to
`N_MCMC_CASES` or the selection rule can trigger it. A guard on
`max|obs_dpk| > 0` before building the likelihood would close it.

**Case 3 is a null detection, not a sampler failure.** Its observed spectrum is
`[−0.5, +0.6, −0.2, −0.0, −0.0]` at x_HI = 0.08 — nearly fully ionised, carrying
almost no signal. Every parameter combination that produces near-complete
reionisation fits it equally well, so the posterior is close to the prior along a
broad degenerate direction. That is why it recovers 0/3 parameters in the 68% CI
with `ΔNion = +41.6`. Reporting it alongside four informative cases without that
context overstates the failure.

### 5.9 External use — `make_predictor`

```python
from train_v2 import make_predictor

predict = make_predictor(
    model_path      = 'emulator_v2/cross_model_v2_best.h5',
    scale_path      = 'emulator_v2/arcsinh_scale.npy',
    param_mean_path = 'emulator_v2/param_scaler_mean.npy',
    param_std_path  = 'emulator_v2/param_scaler_std.npy',
)

dpk = predict([[2.95, 110.0, 20.7]])   # physical units in → (1, 5) Δ² out
```

It closes over the loaded model and the three scaler arrays, applying input
standardisation and the inverse arcsinh internally.

**Inputs must be in physical units** — `Mhmin ∈ [0.073, 5.84]`, *not* the raw
10–800 integers — because `load_data` applies `×0.0073` before the scaler is fit.
Notebook cell 24 gets this wrong: it passes `2.95/0.0073 ≈ 404`, labelled "mean
params in raw units", which is ~230σ outside the training distribution. The
correct sanity-check input is `[[2.95, 109.95, 20.71]]`.

One further caveat: `make_predictor` calls `model.predict(..., verbose=0)`, not
`model(...)`, so it carries per-call overhead and is **not** suitable as a
per-step MCMC likelihood at scale. For that, use the batched pattern in §5.2.

Shipped scaler constants:

```
param_scaler_mean : [  2.95490, 109.94795,  20.71468]
param_scaler_std  : [  1.75105,  54.65809,  11.96321]
```

---

## 6. GP kernel setup (external comparison baseline)

### 6.1 Scope

The Gaussian Process is **not** a cross-power emulator and is not trained in this
repository. It emulates the **CII auto-power spectrum** and lives in the sibling
project `CII_EMU/sign_separated_CII/gp_emulator/`. `compute_paper_values.py` §5
loads its serialised bundle purely to fill "TABLE 7 — GP Emulator Accuracy (CII
auto-power)" and to draw `figures/gp_fits.pdf`.

It is documented here because that comparison is part of this repo's paper
output, and because the contrast explains why the cross-power problem needs a
neural network rather than a GP:

| | Cross-power (this repo, §4) | CII auto-power (GP baseline) |
|---|---|---|
| Inputs | 3-D: `(Mhmin, Nion, Rmfp)` | 1-D: `Mhmin` (alpha fixed at 0.395) |
| Outputs | 5 k-bins, one model | 6 k-bins, one GP each |
| Target space | `arcsinh(Δ²/σ_k)` | `log(Δ²)/10` |
| Sign | Changes sign; passes through zero | Strictly positive |
| Training points | 5763 | 1950 |

A GP is well suited to the CII case precisely because it is a smooth,
strictly-positive, effectively 1-D interpolation with dense sampling. It is a
poor fit for the cross-power problem: the target changes sign, the input space is
3-D, and an exact GP over 5763 points would need a dense 5763² solve per k-bin.

### 6.2 Kernel

From `CII_EMU/sign_separated_CII/gp_emulator/GP_emu.py::train_gps`:

```python
kernel = (
    ConstantKernel(1.0, constant_value_bounds=(1e-3, 1e3)) *
    Matern(length_scale=0.1, length_scale_bounds=(1e-3, 1e1), nu=2.5) +
    WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-10, 1e-1))
)

gp = GaussianProcessRegressor(
    kernel=kernel,              # fit() clones internally, so one kernel object
    n_restarts_optimizer=3,     #   is safely reused across all 6 bins
    alpha=1e-6,
    normalize_y=True,
)
```

```
k(x, x') = C · Matérn_{ν=2.5}(x, x'; ℓ)  +  σ²_white · δ(x, x')
```

The bounds are part of the specification, not decoration — they clip the
log-marginal-likelihood optimiser and stop the length scale collapsing on densely
sampled 1-D data:

| Term | Initial | Bounds | Role |
|------|---------|--------|------|
| `ConstantKernel` | 1.0 | (1e-3, 1e3) | Overall signal amplitude |
| `Matern.length_scale` | 0.1 | (1e-3, 1e1) | Correlation length in **scaled** Mhmin units |
| `Matern.nu` | 2.5 | fixed | Smoothness |
| `WhiteKernel.noise_level` | 1e-5 | (1e-10, 1e-1) | Absorbs simulation/numerical noise |
| `alpha` | 1e-6 | — | Fixed Cholesky jitter on the kernel diagonal — **separate from and additive to** `WhiteKernel` |
| `normalize_y` | True | — | Per-bin mean/std normalisation inside each GP |
| `n_restarts_optimizer` | 3 | — | Restarts from random inits to avoid local LML maxima |

**On ν = 2.5:** a Matérn process with ν = 2.5 has sample paths that are **twice**
mean-square differentiable (in general ⌈ν⌉ − 1 times). It is standard in
cosmological emulators — smooth enough to interpolate a physical response
function, less rigid than the RBF limit (ν → ∞), which over-smooths and produces
over-confident error bars.

**On `normalize_y=True`:** although all six targets are already in `log(Δ²)/10`
space, their levels and variances differ by bin. Normalising inside each GP makes
`ConstantKernel` and `WhiteKernel` mean the same thing in every bin and keeps the
LML optimisation well-conditioned.

**On one GP per bin:** six independent 1950² kernel matrices are cheap; a single
multi-output GP would need an 11700² matrix and would have to model cross-bin
covariances that nothing downstream consumes.

### 6.3 Training and serialisation

```
X        = params[:, 0:1]                            # Mhmin only, (n, 1)
y        = log(k³·P(k)/(2π²)) / 10                   # (n, 6)
split    = train_test_split(test_size=0.1, random_state=42, shuffle=True)
X_scaled = StandardScaler().fit_transform(X_train)   # fit on train only
for i in range(6): gps[i].fit(X_scaled, y_train[:, i])
joblib.dump({'scaler': scaler, 'gps': gps}, 'gp_models.joblib')
```

Accuracy is reported in **physical** space — predictions are mapped back with
`exp(10·pred)` before the percentage error is taken, so the figures are not
flattered by the log compression.

### 6.4 This block currently fails

The GP section is wrapped in `try/except` and **fails silently**, printing
`[GP] Error: …` and leaving `gp_mape_list = [None]*6`, so Table 7 and
`figures/gp_fits.pdf` cannot presently be regenerated:

1. **Stale paths.** Lines 149–150 point at `../../CII/sign_separated_CII/`; the
   sibling directory is now `CII_EMU/`. Same stale prefix at line 191 for
   `cii_model.h5`.
2. **Missing artefact.** `gp_models.joblib` is not present — it is generated and
   git-ignored. Regenerate with
   `cd CII_EMU/sign_separated_CII/gp_emulator && python GP_emu.py`.

Both need fixing together; correcting only the path surfaces the missing bundle
as the next error.

---

## 7. Verified performance

All figures below recomputed from `cross_model_v2_best.h5` on the seed-42 test
split (1441 samples).

**Point estimates** (`results/point_metrics.csv`):

| k [Mpc⁻¹] | R² | RMSE | MAE | Bias | NRMSE | mean rel. err. |
|-----------|-----|------|-----|------|-------|----------------|
| 0.1360 | 0.99623 | 9.121 | 5.090 | −1.341 | 0.01313 | 0.189 |
| 0.2441 | 0.99515 | 15.513 | 7.871 | −2.555 | 0.01454 | 0.292 |
| 0.4371 | 0.99610 | 19.181 | 10.706 | +1.414 | 0.01301 | 0.227 |
| 0.7813 | 0.99519 | 21.590 | 10.302 | +2.129 | 0.01417 | 0.389 |
| 1.3959 | 0.99259 | 14.027 | 6.584 | −0.513 | 0.01277 | 0.367 |
| **ALL** | **0.99505** | 16.460 | 8.111 | −0.173 | 0.01023 | 0.292 |

**Fractional accuracy** (`abs_floor = 1.0`) and sign error:

| k [Mpc⁻¹] | Acc@5% | Acc@10% | n_valid/N | sign error |
|-----------|--------|---------|-----------|------------|
| 0.1360 | 74.6% | 85.6% | 1255/1441 | 12.1% |
| 0.2441 | 73.1% | 83.2% | 1240/1441 | 9.9% |
| 0.4371 | 66.2% | 81.0% | 1229/1441 | 12.6% |
| 0.7813 | 55.7% | 69.4% | 1211/1441 | 11.6% |
| 1.3959 | 41.2% | 56.6% | 1163/1441 | 15.3% |
| **Overall** | **62.5%** | **75.4%** | — | — |

The R²-vs-Acc@10% gap is the headline tension: R² ≈ 0.995 everywhere, but
fractional accuracy degrades from 85.6% to 56.6% as k rises. R² is dominated by
the high-amplitude samples the model fits well; Acc@10% is dominated by the
small-|Δ²| samples near zero crossings, which are exactly what MCMC leans on.
k-bin 4 is worst on both fractional accuracy and sign error, as §2.2 predicts.
**The ≥90% Acc@10% target in `MANUAL.md` §1 is not met at any k-bin.**

**Uncertainty** (MC Dropout, N=300): NLPD per bin
`[3.463, 3.921, 4.122, 4.314, 3.573]`, overall **3.879**.

**5-fold CV** (lightweight 4-block/48-unit models): CV-R² = 0.944 ± 0.030,
CV-RMSE = 53.03 ± 14.11, LOO-LPP ≈ −5.277. The gap between CV-RMSE (53.0) and
test RMSE (16.5) reflects the reduced CV architecture and 150-epoch budget, not
instability in the production model.

**Training-size stability** (test RMSE): 88.87 → 78.69 → 58.88 → 61.37 → 43.93
at 20/40/60/80/100% of training data. Still falling at 100% — more simulations
would still help.

**Sensitivity** `mean |∂Δ²_k/∂θ_j|` (`results/sensitivity.npy`), rows
`Mhmin, Nion, Rmfp`:

```
          k=0.136  k=0.244  k=0.437  k=0.781  k=1.396
Mhmin      148.85   171.67   169.23   134.31    85.15
Nion       134.40   202.14   251.16   210.51   129.86
Rmfp        80.30   133.59   250.15   229.54   130.90
```

**MCMC recovery** (`results/mcmc_summary.txt`):

| Case | Truth `(Mhmin, Nion, Rmfp)` | x_HI | Median | τ | ESS | in 68% | in 95% |
|------|------------------------------|------|--------|---|-----|--------|--------|
| 0 | (5.536, 181.05, 8.04) | 0.64 | (4.677, 168.95, 7.76) | 44.5/44.0/39.0 | 647/655/739 | 3/3 | 3/3 |
| 1 | (4.626, 200.00, 17.26) | 0.40 | (3.286, 178.74, 16.10) | 89.9/58.7/107.9 | 320/491/267 | 1/3 | 2/3 |
| 2 | (5.840, 20.00, 24.18) | 0.94 | (5.195, 16.86, 20.72) | 55.2/48.5/55.5 | 522/594/519 | 2/3 | 3/3 |
| 3 | (0.984, 152.63, 12.65) | 0.08 | (0.615, 194.27, 16.45) | 56.2/82.8/58.4 | 512/348/493 | 0/3 | 2/3 |
| 4 | (1.894, 20.00, 12.65) | 0.86 | (2.252, 21.41, 23.09) | 45.7/51.3/53.7 | 630/561/537 | 3/3 | 3/3 |

Aggregate: **9/15 parameters inside the 68% CI, 13/15 inside the 95% CI** against
nominal ~10/15 and ~14/15 — broadly honest, slightly under-covering, consistent
with emulator error being omitted from the likelihood (§5.8). The two weakest
cases are explained rather than mysterious: case 3 is a near-null detection
(§5.8), and case 1 sits at `Nion = 200`, the prior's upper edge, where the
posterior is truncated.

---

## 8. Reproducing the verification

Every figure in §2, §3.3, §4.4, §4.6 and §7 was regenerated from source:

```bash
conda activate cii_emu
cd emulator_v2

# Scalers, split, and MCMC truths reproduce exactly from seed 42
python - <<'PY'
import numpy as np, sys; sys.path.insert(0,'.')
from train_v2 import load_data, ArcSinhTransform, SEED, TEST_FRAC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
p, d, k, nb = load_data()
sc = StandardScaler(); pt = sc.fit_transform(p)
Xtr, Xte, ytr, yte = train_test_split(pt, d, test_size=TEST_FRAC, random_state=SEED)
assert np.allclose(np.std(ytr, axis=0), np.load('arcsinh_scale.npy'))
assert np.allclose(sc.mean_,  np.load('param_scaler_mean.npy'))
assert np.allclose(sc.scale_, np.load('param_scaler_std.npy'))
idx = np.round(np.linspace(0, len(Xte)-1, 5)).astype(int)      # [0,360,720,1080,1440]
pte = sc.inverse_transform(Xte)
for i, ix in enumerate(idx):
    assert np.allclose(pte[ix], np.load(f'results/mcmc_case{i}_truth.npy'))
print("split, scalers and MCMC truths all reproduce")
PY

# Parameter count
python -c "from tensorflow import keras; m=keras.models.load_model('cross_model_v2_best.h5'); print(m.count_params(), len(m.layers))"
# → 53829 46
```

The x_HI finding in §2.3:

```bash
python -c "
import numpy as np
d = np.loadtxt('../data/data_amp_total_silva')*10
x = np.loadtxt('../data/xhi_params')
z = (d == 0).all(axis=1)
print('all-zero rows:', z.sum(), '| x_HI range on them:', x[z,3].min(), x[z,3].max())
"
# → all-zero rows: 378 | x_HI range on them: 0.0 0.0
```

---

## 9. Discrepancies and hazards

Recorded so they are fixed once rather than rediscovered. Ordered by consequence.

| # | Where | Issue |
|---|-------|-------|
| 1 | `validate_and_mcmc.py:409-411` | Variance floor suppresses shot noise in **every** bin of every case (provably, since `min(nbins)=302 > 100`). `nbins` has no effect on any posterior; the effective likelihood is flat-weighted with σ = 0.1·max\|obs\|. §5.3 |
| 2 | `data/README.md:17` | Conflates the 378 exact-zero rows (x_HI = 0, fully ionised, physically zero) with near-zero sign-crossing samples. Different populations, different handling. §2.3 |
| 3 | `validate_and_mcmc.py:409` | All-zero observed spectra give `cov = 0 → inv_cov = inf → NaN`. 63 such rows sit in the test split; current `idx_grid` misses all of them. Latent, not yet fired. §5.8 |
| 4 | `README.md` vs `validate_and_mcmc.py:494` | ESS formulae differ by a factor of 2. Saved results follow the code (`/2τ`). §5.7 |
| 5 | `validate_and_mcmc.py:100` | Prior `mhmin` upper bound 5.99 exceeds the data maximum 5.84 — a 2.6% untrained extrapolation band. §5.1 |
| 6 | `MANUAL.md` §8 | States the arcsinh scale is fitted *before* the split; it is fitted after, on train targets only. §3.4 |
| 7 | `train_v2.py:386` | `StandardScaler` **is** fitted pre-split on all 7204 rows — mild input leakage, undocumented. §3.4 |
| 8 | `MANUAL.md` §7 | Parameter count ≈51,525; actual is 53,829 (BatchNorm under-counted). §4.4 |
| 9 | `README.md` | "465 epochs, early stopping at 385"; `history_v2.npy` says 485 / best 405. §4.6 |
| 10 | `MANUAL.md` §1 | The ≥90% Acc@10% goal is stated as the target but is unmet at every k-bin (85.6% best, 56.6% worst). §7 |
| 11 | `Cross_emu_v2.ipynb` cell 24 | Passes `2.95/0.0073 ≈ 404` to `make_predictor`, which expects physical units. Should be `[[2.95, 109.95, 20.71]]`. §5.9 |
| 12 | `compute_paper_values.py:149,150,191` | Paths point at `../../CII/`; directory is now `CII_EMU/`. §6.4 |
| 13 | `compute_paper_values.py` §5 | `gp_models.joblib` absent — regenerate via `GP_emu.py`. §6.4 |
| 14 | `Cross_emu_v2.ipynb` cells 18–19; `compute_paper_values.py` §6 | v1 comparison loads `../cross_model_silva.h5` and `../functions.py`, both deleted in commit `051705b`. Notebook cells raise; the script's block is caught by `try/except`. |
| 15 | `validate_and_mcmc.py:446` | `_log_prior` is dead code — never called. §5.4 |
| 16 | `validate_and_mcmc.py:851` | Comment claims cases are spread across parameter space; indices are into a shuffled array. §5.6 |
| 17 | `figures/architecture.pdf` | Drawn as post-activation `Dense → BN → ELU → Dropout`; the code is pre-activation. §4.2 |
| 18 | `compute_paper_values.py:416-421` | `figures/hpo_results.pdf` is built from hard-coded `val_mse_vals` with synthetic jitter added by `rng.normal(0, 0.02)` — it is an illustration, not a record of a real HyperBand search. Do not present it as measured data. |
