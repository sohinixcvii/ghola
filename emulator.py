"""
Core of the [CII] x 21 cm cross-power spectrum emulator.

Everything the other scripts share lives here: the data loader, the fixed
train/test split, the arcsinh output transform, the network, and a loader for
the trained emulator.

Quick use
---------
>>> from emulator import Emulator
>>> emu = Emulator()                         # loads cross_model_v2_best.h5
>>> emu([[1.0, 100.0, 20.0]])                # (M_h,min, N_ion, R_mfp)
array([[...5 values of Delta^2_x(k)...]])

Parameters are in physical units:
    M_h,min  [1e10 M_sun/h]   prior 0.073 - 5.99
    N_ion                     prior 10 - 200
    R_mfp    [Mpc]            prior 1.12 - 40.32
The output is Delta^2_x(k) at the five k bins in data/k, in the units of the
training data (data_amp_total_silva x 10).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ── Paths ────────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent          # emulator_v2/
DATA_DIR = HERE.parent / "data"
MODEL_PATH = HERE / "cross_model_v2_best.h5"    # best-validation checkpoint
SCALE_PATH = HERE / "arcsinh_scale.npy"         # per-bin arcsinh scale sigma_i
PMEAN_PATH = HERE / "param_scaler_mean.npy"     # input standardisation
PSTD_PATH = HERE / "param_scaler_std.npy"
HISTORY_PATH = HERE / "history_v2.npy"          # Keras training history
RES_DIR = HERE / "results"
FIG_DIR = HERE / "figures"

# ── Data conventions ─────────────────────────────────────────────────────────
MHMIN_UNIT = 0.0073      # params_silva stores M_h,min as an integer; x this -> 1e10 M_sun/h
DPK_STORED_FACTOR = 10.0  # data_amp_total_silva stores Delta^2 / 10

# ── Split and training configuration (paper Sect. 2.2 and 3) ─────────────────
SEED = 42
TEST_FRAC = 0.20         # 1441 test simulations
VAL_FRAC = 0.15          # Keras validation_split: the LAST 15% of the training rows (865)
HP = dict(n_res_blocks=6, n_units=64, dropout_rate=0.05, lr=5e-4)
EPOCHS = 2000
BATCH_SIZE = 64
PATIENCE = 80            # EarlyStopping on val_loss
LR_SCHEDULE = dict(factor=0.5, patience=30, min_lr=1e-7)   # ReduceLROnPlateau

# ── Parameters and prior (paper tab:params) ─────────────────────────────────────
PARAM_KEYS = ["mhmin", "nion", "rmfp"]
PARAM_LABELS = [r"$M_{h,\mathrm{min}}$", r"$N_\mathrm{ion}$", r"$R_\mathrm{mfp}$"]
PRIOR = dict(mhmin=(0.073, 5.99), nion=(10.0, 200.0), rmfp=(1.12, 40.32))
PRIOR_LO = np.array([PRIOR[k][0] for k in PARAM_KEYS])
PRIOR_HI = np.array([PRIOR[k][1] for k in PARAM_KEYS])


# ══════════════════════════════════════════════════════════════════════════════
#  Data
# ══════════════════════════════════════════════════════════════════════════════

def load_data(data_dir: str | Path = DATA_DIR):
    """Load the 7204 simulations.

    Returns
    -------
    params : (7204, 3)  M_h,min [1e10 M_sun/h], N_ion, R_mfp [Mpc]
    dpk    : (7204, 5)  Delta^2_x(k), signed
    k      : (5,)       bin centres [Mpc^-1]
    nbins  : (5,)       number of Fourier modes per bin
    """
    data_dir = Path(data_dir)
    params = np.loadtxt(data_dir / "params_silva")
    params[:, 0] *= MHMIN_UNIT
    dpk = np.loadtxt(data_dir / "data_amp_total_silva") * DPK_STORED_FACTOR
    k = np.loadtxt(data_dir / "k")
    nbins = np.loadtxt(data_dir / "nbins")
    return params, dpk, k, nbins


class ArcSinhTransform:
    """Per-k-bin output transform, y_t = arcsinh(y / sigma_i) (paper eq:arcsinh).

    sigma_i is the standard deviation of bin i over the training rows.  The
    transform is linear near zero, so sign changes are smooth, and
    logarithmic for |y| >> sigma_i, which compresses the dynamic range.
    """

    def __init__(self):
        self.scale_: np.ndarray | None = None

    def fit(self, y: np.ndarray) -> "ArcSinhTransform":
        self.scale_ = np.std(y, axis=0)
        if not np.all(self.scale_ > 0):
            raise ValueError("zero variance in at least one k bin")
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        return np.arcsinh(y / self.scale_)

    def inverse_transform(self, y_t: np.ndarray) -> np.ndarray:
        return np.sinh(y_t) * self.scale_

    def fit_transform(self, y: np.ndarray) -> np.ndarray:
        return self.fit(y).transform(y)

    def save(self, path) -> None:
        np.save(path, self.scale_)

    @classmethod
    def load(cls, path) -> "ArcSinhTransform":
        obj = cls()
        obj.scale_ = np.load(path)
        return obj


@dataclass
class Split:
    """The fixed split used for every result in the paper.

    X_* are standardised parameters; y_* are Delta^2 in physical units.
    The input scaler is fitted on all 7204 parameter sets and the arcsinh
    scale on the training rows only, exactly as when the model was trained.
    """
    params: np.ndarray
    dpk: np.ndarray
    k: np.ndarray
    nbins: np.ndarray
    param_scaler: StandardScaler
    asn: ArcSinhTransform
    X_tr: np.ndarray
    X_te: np.ndarray
    y_tr: np.ndarray
    y_te: np.ndarray

    @property
    def theta_te(self) -> np.ndarray:
        """Test-set parameters in physical units."""
        return self.param_scaler.inverse_transform(self.X_te)


def make_split(data_dir: str | Path = DATA_DIR) -> Split:
    params, dpk, k, nbins = load_data(data_dir)
    param_scaler = StandardScaler()
    params_t = param_scaler.fit_transform(params)
    X_tr, X_te, y_tr, y_te = train_test_split(
        params_t, dpk, test_size=TEST_FRAC, random_state=SEED)
    asn = ArcSinhTransform().fit(y_tr)
    return Split(params, dpk, k, nbins, param_scaler, asn, X_tr, X_te, y_tr, y_te)


# ══════════════════════════════════════════════════════════════════════════════
#  Network (paper Sect. 3, Fig. 1)
# ══════════════════════════════════════════════════════════════════════════════

def _res_block(x, n_units: int, dropout_rate: float):
    """Pre-activation residual block:
    BN -> Dense(elu) -> BN -> Dense -> Dropout -> Add(skip) -> ELU."""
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


def build_model(n_in: int = 3, n_out: int = 5, n_res_blocks: int = 6,
                n_units: int = 64, dropout_rate: float = 0.05,
                lr: float = 5e-4) -> keras.Model:
    """Residual MLP, compiled with MSE loss in arcsinh space.

    Input(3) -> Dense(n_units, elu) -> n_res_blocks x ResBlock
             -> BN -> Dense(n_out, linear)
    """
    inp = keras.Input(shape=(n_in,), name="params")
    x = keras.layers.Dense(n_units, activation="elu",
                           kernel_initializer="he_normal", name="input_proj")(inp)
    for _ in range(n_res_blocks):
        x = _res_block(x, n_units, dropout_rate)
    x = keras.layers.BatchNormalization()(x)
    out = keras.layers.Dense(n_out, activation="linear", name="dpk_arcsinh")(x)
    model = keras.Model(inputs=inp, outputs=out, name="CrossEmu_v2")
    # The legacy Adam optimiser is the one that runs reliably on Apple-silicon
    # TensorFlow 2.13; it is also what the published model was trained with.
    model.compile(optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=lr),
                  loss="mse",
                  metrics=[keras.metrics.RootMeanSquaredError(name="rmse")])
    return model


def load_model(path: str | Path = MODEL_PATH) -> keras.Model:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found; run train_v2.py first")
    return keras.models.load_model(path)


def predict(model, X_scaled: np.ndarray, asn: ArcSinhTransform) -> np.ndarray:
    """Deterministic prediction (dropout off) for standardised inputs."""
    return asn.inverse_transform(model.predict(X_scaled, verbose=0, batch_size=4096))


# ══════════════════════════════════════════════════════════════════════════════
#  User-facing emulator
# ══════════════════════════════════════════════════════════════════════════════

class Emulator:
    """The trained emulator as a function theta (physical units) -> Delta^2_x(k).

    Loads the network and the two saved scalers.  Calls are compiled with
    tf.function, so evaluating many parameter sets at once (as in an
    ensemble MCMC) costs about as much as evaluating one.
    """

    def __init__(self, model_path=MODEL_PATH, scale_path=SCALE_PATH,
                 mean_path=PMEAN_PATH, std_path=PSTD_PATH):
        self.model = load_model(model_path)
        self.scale = np.load(scale_path)
        self.mean = np.load(mean_path)
        self.std = np.load(std_path)
        self.k = np.loadtxt(DATA_DIR / "k") if (DATA_DIR / "k").exists() else None
        self._f = tf.function(lambda x: self.model(x, training=False),
                              input_signature=[tf.TensorSpec([None, 3], tf.float32)])

    def __call__(self, theta) -> np.ndarray:
        theta = np.atleast_2d(np.asarray(theta, float))
        x = tf.constant((theta - self.mean) / self.std, dtype=tf.float32)
        return np.sinh(self._f(x).numpy()) * self.scale
