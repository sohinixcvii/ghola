"""
Train the cross-power spectrum emulator (paper Sect. 3).

    conda activate cii_emu
    python train_v2.py

Writes, next to this file:
    cross_model_v2_best.h5     network weights at the lowest validation loss
    arcsinh_scale.npy          per-bin output scale sigma_i (training rows)
    param_scaler_mean.npy      input standardisation (all 7204 parameter sets)
    param_scaler_std.npy
    history_v2.npy             Keras history (loss, val_loss, rmse, val_rmse, lr)

The configuration (split, network, optimiser, callbacks) is in emulator.py.
Training is seeded, but TensorFlow on CPU is not bit-for-bit deterministic, so
a retrained model differs slightly from the published one (test RMSE scatter
about +-2 between seeds; paper App. B).  Every result in the paper uses the
shipped cross_model_v2_best.h5.
"""

import time

import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import r2_score

from emulator import (                                       # noqa: F401  (re-exported)
    HERE, SEED, TEST_FRAC, VAL_FRAC, HP, EPOCHS, BATCH_SIZE, PATIENCE,
    LR_SCHEDULE, MODEL_PATH, SCALE_PATH, PMEAN_PATH, PSTD_PATH, HISTORY_PATH,
    ArcSinhTransform, build_model, load_data, make_split, predict,
)


def main():
    t0 = time.time()
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    s = make_split()
    print(f"params {s.params.shape}, Delta^2 {s.dpk.shape}, k = {s.k}")
    print(f"train {len(s.X_tr)} (of which {int(round(VAL_FRAC * len(s.X_tr)))} "
          f"validation), test {len(s.X_te)}")
    print(f"arcsinh scale per bin: {np.round(s.asn.scale_, 2)}")

    model = build_model(**HP)
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ModelCheckpoint(str(MODEL_PATH), monitor="val_loss",
                                        save_best_only=True, verbose=0),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", verbose=1,
                                          **LR_SCHEDULE),
    ]
    history = model.fit(s.X_tr, s.asn.transform(s.y_tr),
                        validation_split=VAL_FRAC, epochs=EPOCHS,
                        batch_size=BATCH_SIZE, callbacks=callbacks,
                        verbose=2, shuffle=True)

    np.save(HISTORY_PATH, history.history)
    s.asn.save(SCALE_PATH)
    np.save(PMEAN_PATH, s.param_scaler.mean_)
    np.save(PSTD_PATH, s.param_scaler.scale_)

    y_pred = predict(model, s.X_te, s.asn)
    print("\nTest set:")
    for i, ki in enumerate(s.k):
        rmse = np.sqrt(np.mean((y_pred[:, i] - s.y_te[:, i]) ** 2))
        print(f"  k = {ki:.3f}  R2 = {r2_score(s.y_te[:, i], y_pred[:, i]):.4f}"
              f"  RMSE = {rmse:.2f}")
    print(f"  all      R2 = {r2_score(s.y_te, y_pred):.4f}"
          f"  RMSE = {np.sqrt(np.mean((y_pred - s.y_te) ** 2)):.2f}")
    print(f"\nDone in {time.strftime('%H:%M:%S', time.gmtime(time.time() - t0))}."
          " Next: python validation.py")


if __name__ == "__main__":
    main()
