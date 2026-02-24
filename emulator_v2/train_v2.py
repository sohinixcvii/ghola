"""
Cross-power spectrum emulator — v2
===================================
Key changes from v1
-------------------
1. arcsinh output transform  (replaces sign-bit + amplitude/100 encoding)
   - Handles negative values and sign changes *continuously*
   - Compresses dynamic range (log-like for large |x|, linear near 0)
   - No threshold-at-0.5 discontinuity → smooth gradients everywhere
2. Direct 5-output regression  (no 10-neuron sign+amplitude trick)
3. Residual MLP with Batch Normalization
   - Better gradient flow through deep networks
   - Implicit regularisation, faster convergence
4. ReduceLROnPlateau callback  (compatible with legacy Adam on M-series Macs)
5. Per-k-bin fractional accuracy metrics at evaluation time

Usage
-----
    conda activate cii_emu
    cd emulator_v2
    python train_v2.py
"""

import os
import time
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import matplotlib
matplotlib.use("Agg")          # headless-safe
import matplotlib.pyplot as plt

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR  = "../data"
SAVE_DIR  = "."          # model + scalers saved here

# ── Hyper-parameters  ─────────────────────────────────────────────────────────
HP = dict(
    n_res_blocks = 6,
    n_units      = 64,
    dropout_rate = 0.05,
    lr           = 5e-4,
)
EPOCHS     = 2000
BATCH_SIZE = 64
TEST_FRAC  = 0.20
VAL_FRAC   = 0.15
PATIENCE   = 80          # EarlyStopping patience


# ══════════════════════════════════════════════════════════════════════════════
# 1.  Data loading & transforms
# ══════════════════════════════════════════════════════════════════════════════

def load_data(data_dir: str = DATA_DIR):
    """Load raw simulation data from parent data/ directory."""
    params = np.loadtxt(f"{data_dir}/params_silva")
    params[:, 0] *= 0.0073                              # unit conversion
    dpk    = np.loadtxt(f"{data_dir}/data_amp_total_silva") * 10.0   # undo /10
    k      = np.loadtxt(f"{data_dir}/k")
    nbins  = np.loadtxt(f"{data_dir}/nbins")
    return params, dpk, k, nbins


class ArcSinhTransform:
    """Per-k-bin arcsinh normalisation.

    y_t = arcsinh( y / sigma_k )

    where sigma_k = std(y[:, k]) is computed on the training set.

    Why arcsinh?
    ~~~~~~~~~~~~
    * Maps (-inf, +inf) → (-inf, +inf) continuously through zero.
    * For |y| >> sigma: behaves like sign(y)*log(2*|y|/sigma)  → log compression.
    * For |y| << sigma: approximately linear                    → preserves zero-crossings.
    * Gradient never blows up or vanishes (unlike log or 1/x).
    * MSE on transformed space ≈ fractional-error loss for large |y|
      and absolute-error loss near zero — exactly what we need.
    """

    def __init__(self):
        self.scale_: np.ndarray | None = None

    def fit(self, y: np.ndarray) -> "ArcSinhTransform":
        self.scale_ = np.std(y, axis=0)           # shape (n_kbins,)
        assert np.all(self.scale_ > 0), "Zero variance in at least one k-bin"
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        return np.arcsinh(y / self.scale_)

    def inverse_transform(self, y_t: np.ndarray) -> np.ndarray:
        return np.sinh(y_t) * self.scale_

    def fit_transform(self, y: np.ndarray) -> np.ndarray:
        return self.fit(y).transform(y)

    def save(self, path: str) -> None:
        np.save(path, self.scale_)

    @classmethod
    def load(cls, path: str) -> "ArcSinhTransform":
        obj = cls()
        obj.scale_ = np.load(path)
        return obj


# ══════════════════════════════════════════════════════════════════════════════
# 2.  Model architecture
# ══════════════════════════════════════════════════════════════════════════════

def _res_block(x, n_units: int, dropout_rate: float):
    """Pre-activation residual block: BN → Dense(elu) → BN → Dense → Add → elu."""
    residual = x
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Dense(n_units, activation="elu",
                            kernel_initializer="he_normal")(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Dense(n_units, kernel_initializer="he_normal")(x)
    if dropout_rate > 0.0:
        x = keras.layers.Dropout(dropout_rate)(x)
    x = keras.layers.Add()([x, residual])
    x = keras.layers.Activation("elu")(x)
    return x


def build_model(n_in: int = 3,
                n_out: int = 5,
                n_res_blocks: int = 6,
                n_units: int = 64,
                dropout_rate: float = 0.05,
                lr: float = 5e-4) -> keras.Model:
    """Build residual MLP emulator.

    Architecture
    ~~~~~~~~~~~~
    Input (3)
      → Dense(n_units, elu)        # project to working width
      → [ResBlock(n_units)] × N    # residual processing
      → BN → Dense(n_out, linear)  # output
    """
    inp = keras.Input(shape=(n_in,), name="params")
    x   = keras.layers.Dense(n_units, activation="elu",
                               kernel_initializer="he_normal",
                               name="input_proj")(inp)
    for i in range(n_res_blocks):
        x = _res_block(x, n_units, dropout_rate)

    x   = keras.layers.BatchNormalization()(x)
    out = keras.layers.Dense(n_out, activation="linear",
                              name="dpk_arcsinh")(x)

    model = keras.Model(inputs=inp, outputs=out, name="CrossEmu_v2")

    # Use legacy Adam — required for stable performance on Apple M-series
    opt = tf.keras.optimizers.legacy.Adam(learning_rate=lr)
    model.compile(
        optimizer=opt,
        loss="mse",
        metrics=[keras.metrics.RootMeanSquaredError(name="rmse")],
    )
    return model


# ══════════════════════════════════════════════════════════════════════════════
# 3.  Evaluation helpers
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_per_kbin(y_true:  np.ndarray,
                      y_pred:  np.ndarray,
                      k:       np.ndarray,
                      thresholds: tuple = (0.05, 0.10, 0.20),
                      abs_floor:  float  = 1.0) -> dict:
    """Print & return per-k-bin R², NRMSE, and fractional accuracy.

    Parameters
    ----------
    abs_floor : minimum |dpk| for a sample to count in the fractional-accuracy
                tally.  Points with |dpk_true| < abs_floor are near zero-crossings
                where fractional error is physically ill-defined; they are still
                included in R² / NRMSE but excluded from Acc@X%.
    """
    header = f"{'k [Mpc-1]':>12} {'R²':>8} {'NRMSE':>8}"
    for t in thresholds:
        header += f"  Acc@{int(t*100):02d}%"
    header += "   n_valid/N"
    print("\n" + header)
    print("-" * len(header))

    results = {}
    for i in range(y_true.shape[1]):
        yt = y_true[:, i]
        yp = y_pred[:, i]

        r2    = r2_score(yt, yp)
        nrmse = (np.sqrt(np.mean((yt - yp) ** 2))
                 / (yt.max() - yt.min() + 1e-30))

        valid   = np.abs(yt) > abs_floor
        n_valid = int(np.sum(valid))
        if n_valid > 0:
            frac_err = np.abs(yp[valid] - yt[valid]) / np.abs(yt[valid])
            accs = {t: float(np.mean(frac_err < t)) for t in thresholds}
        else:
            accs = {t: float("nan") for t in thresholds}

        row = f"  k={k[i]:.4f}   {r2:>8.4f} {nrmse:>8.4f}"
        for t in thresholds:
            row += f"  {100*accs[t]:>7.2f}%"
        row += f"   {n_valid}/{len(yt)}"
        print(row)

        results[i] = dict(k=k[i], r2=r2, nrmse=nrmse,
                          frac_acc=accs, n_valid=n_valid)

    # Overall
    r2_all    = r2_score(y_true, y_pred)
    nrmse_all = (np.sqrt(np.mean((y_true - y_pred) ** 2))
                 / (y_true.max() - y_true.min()))
    print(f"\n  Overall  R² = {r2_all:.4f}   NRMSE = {nrmse_all:.4f}")
    results["overall"] = dict(r2=r2_all, nrmse=nrmse_all)
    return results


# ══════════════════════════════════════════════════════════════════════════════
# 4.  Plots
# ══════════════════════════════════════════════════════════════════════════════

def plot_history(history_dict: dict,
                 save_path: str = "figures/history_v2.pdf") -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.size"]   = 13

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(history_dict["loss"],     label="Train",      c="magenta")
    ax1.plot(history_dict["val_loss"], label="Validation", c="cyan")
    ax1.set_title("Loss (MSE in arcsinh space)")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("MSE")
    ax1.legend(); ax1.grid(ls="dotted", lw=0.4)

    ax2.plot(history_dict["rmse"],     label="Train RMSE",      c="magenta")
    ax2.plot(history_dict["val_rmse"], label="Validation RMSE", c="cyan")
    ax2.set_title("RMSE (arcsinh space)")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("RMSE")
    ax2.legend(); ax2.grid(ls="dotted", lw=0.4)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    print(f"Saved: {save_path}")
    plt.close()


def plot_predictions(y_true: np.ndarray,
                     y_pred: np.ndarray,
                     k:      np.ndarray,
                     n_samples: int = 9,
                     save_path: str = "figures/predictions_v2.pdf") -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(y_true), n_samples)
    n_cols, n_rows = 3, (n_samples + 2) // 3

    fig, axes = plt.subplots(n_rows, n_cols,
                              figsize=(18, 5 * n_rows), squeeze=False)
    for c, i in enumerate(idx):
        ax = axes[c // n_cols][c % n_cols]
        ax.loglog(k, np.abs(y_true[i]), "k.-", lw=1.5, label="Simulation")
        ax.loglog(k, np.abs(y_pred[i]), "r--x", lw=1.5, label="Emulator v2")
        ax.set_xlabel(r"$k\;[\mathrm{Mpc}^{-1}]$")
        ax.set_ylabel(r"$|\Delta^2|$")
        ax.legend(fontsize=8); ax.grid(True, which="both", ls="dotted", lw=0.3)

    for ax in axes.ravel()[n_samples:]:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    print(f"Saved: {save_path}")
    plt.close()


def plot_fractional_errors(y_true: np.ndarray,
                           y_pred: np.ndarray,
                           k:      np.ndarray,
                           abs_floor: float = 1.0,
                           save_path: str = "figures/frac_errors_v2.pdf") -> None:
    """CDF of per-k-bin fractional errors (for non-zero samples)."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, axes = plt.subplots(1, 5, figsize=(22, 4), sharey=True)
    colours = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd"]

    for i in range(5):
        yt = y_true[:, i]; yp = y_pred[:, i]
        mask = np.abs(yt) > abs_floor
        fe   = np.abs(yp[mask] - yt[mask]) / np.abs(yt[mask])
        fe_sorted = np.sort(fe)
        cdf = np.arange(1, len(fe_sorted) + 1) / len(fe_sorted)

        axes[i].plot(fe_sorted, cdf, c=colours[i], lw=2)
        axes[i].axvline(0.10, ls="--", c="k",    lw=1, label="10 %")
        axes[i].axhline(0.90, ls=":",  c="gray", lw=1, label="90 % samples")
        axes[i].set_xlim(0, 1)
        axes[i].set_title(f"k = {k[i]:.3f}")
        axes[i].set_xlabel("Fractional error")
        axes[i].grid(ls="dotted", lw=0.4)
        axes[i].legend(fontsize=7)

    axes[0].set_ylabel("CDF")
    plt.suptitle("Cumulative distribution of fractional errors per k-bin\n"
                 f"(only |dpk| > {abs_floor} included)", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    print(f"Saved: {save_path}")
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# 5.  MCMC-compatible prediction function
# ══════════════════════════════════════════════════════════════════════════════

def make_predictor(model_path: str = "cross_model_v2_best.h5",
                   scale_path: str = "arcsinh_scale.npy",
                   param_mean_path: str = "param_scaler_mean.npy",
                   param_std_path:  str = "param_scaler_std.npy"):
    """Return a function  params → dpk  usable in MCMC likelihoods.

    Parameters are expected in physical units:
        params[0] = Mhmin  (10^10 M_sun/h, BEFORE *0.0073)
        params[1] = Nion
        params[2] = Rmfp   (Mpc)

    Returns
    -------
    predict(params_phys) → dpk  (shape (5,) or (N,5))
    """
    loaded_model  = keras.models.load_model(model_path)
    asn_scale     = np.load(scale_path)
    param_mean    = np.load(param_mean_path)
    param_std     = np.load(param_std_path)

    def predict(params_phys: np.ndarray) -> np.ndarray:
        params_phys = np.atleast_2d(params_phys).copy()
        params_phys[:, 0] *= 0.0073           # unit conversion
        params_std = (params_phys - param_mean) / param_std
        y_t = loaded_model.predict(params_std, verbose=0)
        return np.sinh(y_t) * asn_scale       # inverse arcsinh

    return predict


# ══════════════════════════════════════════════════════════════════════════════
# 6.  Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    t0 = time.time()

    # ── Load ──────────────────────────────────────────────────────────────────
    print("=" * 60)
    print("Cross-power spectrum emulator  v2")
    print("=" * 60)
    print("\n[1] Loading data …")
    params, dpk, k, nbins = load_data()
    print(f"    params : {params.shape}  |  dpk : {dpk.shape}")
    print(f"    k-bins : {k}")
    for i in range(5):
        print(f"    k-bin {i} (k={k[i]:.4f}):  "
              f"min={dpk[:,i].min():.1f}  max={dpk[:,i].max():.1f}  "
              f"std={dpk[:,i].std():.1f}  "
              f"zeros={int(np.sum(np.abs(dpk[:,i]) < 1.0))}")

    # ── Pre-processing ────────────────────────────────────────────────────────
    print("\n[2] Pre-processing …")

    # Input: standardise
    param_scaler = StandardScaler()
    params_t     = param_scaler.fit_transform(params)

    # Output: arcsinh  (fit only on training portion to avoid leakage)
    X_tr, X_te, y_tr_raw, y_te_raw = train_test_split(
        params_t, dpk, test_size=TEST_FRAC, random_state=SEED)

    asn_tf  = ArcSinhTransform().fit(y_tr_raw)
    y_tr    = asn_tf.transform(y_tr_raw)
    y_te    = asn_tf.transform(y_te_raw)

    print(f"    arcsinh scale per k-bin : {np.round(asn_tf.scale_, 2)}")
    print(f"    transformed y range     : [{y_tr.min():.2f}, {y_tr.max():.2f}]")
    print(f"    Train: {len(X_tr)}  |  Test: {len(X_te)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    print("\n[3] Building model …")
    model = build_model(**HP)
    model.summary()

    # ── Train ─────────────────────────────────────────────────────────────────
    print("\n[4] Training …")
    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=PATIENCE,
            restore_best_weights=True, verbose=1),
        keras.callbacks.ModelCheckpoint(
            f"{SAVE_DIR}/cross_model_v2_best.h5",
            monitor="val_loss", save_best_only=True, verbose=0),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=30,
            min_lr=1e-7, verbose=1),
    ]

    history = model.fit(
        X_tr, y_tr,
        validation_split=VAL_FRAC,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
        shuffle=True,
    )
    np.save(f"{SAVE_DIR}/history_v2.npy", history.history)
    model.save(f"{SAVE_DIR}/cross_model_v2.h5")

    # ── Save scalers ──────────────────────────────────────────────────────────
    asn_tf.save(f"{SAVE_DIR}/arcsinh_scale.npy")
    np.save(f"{SAVE_DIR}/param_scaler_mean.npy", param_scaler.mean_)
    np.save(f"{SAVE_DIR}/param_scaler_std.npy",  param_scaler.scale_)
    print("    Scalers saved.")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    print("\n[5] Evaluating on held-out test set …")
    y_pred_t = model.predict(X_te, verbose=0)
    y_pred   = asn_tf.inverse_transform(y_pred_t)

    results = evaluate_per_kbin(y_te_raw, y_pred, k)

    # ── Plots ─────────────────────────────────────────────────────────────────
    print("\n[6] Generating plots …")
    plot_history(history.history)
    plot_predictions(y_te_raw, y_pred, k)
    plot_fractional_errors(y_te_raw, y_pred, k)

    elapsed = time.strftime("%H:%M:%S", time.gmtime(time.time() - t0))
    print(f"\n[Done]  Total time: {elapsed}")
    return results


if __name__ == "__main__":
    main()
