"""
v1 versus v2 emulator on the same test points (paper App. A, Table A1).

    conda activate cii_emu
    python ablation_v1.py

v1 is the first-generation emulator: a plain dense MLP whose 10 outputs are
5 sign bits and 5 amplitudes, |Delta^2| / 1000.  Its files are in
v1_baseline/:
    v1_model.h5        the trained v1 network
    v1_test_params     the (standardised) parameters of v1's own test set
v1 was trained on a different, unseeded split, so part of the v2 test set
was in v1's training set.  The paper's comparison therefore uses only the
test points that are in BOTH test sets (301 simulations); the full v2 test
set is reported too.

Writes results/ablation_v1.json and results/tables/ablation_v1_rows.tex.
"""

import json

import numpy as np
from sklearn.metrics import r2_score
from tensorflow import keras

from emulator import HERE, RES_DIR, load_model, make_split, predict

V1_DIR = HERE / "v1_baseline"


def v1_predict(model, X):
    """Decode the v1 outputs: sign bit < 0.5 means negative; amplitude x 1000."""
    raw = model.predict(X, verbose=0)
    sign = np.where(raw[:, :5] < 0.5, -1.0, 1.0)
    return sign * 1000.0 * np.abs(raw[:, 5:])


def metrics(yt, yp):
    """R^2, NRMSE and sign-error rates for |y| > 1 and > 5, per bin and overall."""
    out = {}
    for name, floor in (("abs_gt_1", 1.0), ("abs_gt_5", 5.0)):
        bins = []
        for i in range(5):
            m = np.abs(yt[:, i]) > floor
            bins.append(float(np.mean(np.sign(yt[m, i]) != np.sign(yp[m, i])) * 100))
        m = np.abs(yt) > floor
        out[name] = dict(bins=bins,
                         overall=float(np.mean(np.sign(yt[m]) != np.sign(yp[m])) * 100))
    rmse = np.sqrt(np.mean((yt - yp) ** 2, 0))
    nrmse = rmse / np.ptp(yt, axis=0)
    out.update(r2=[float(r2_score(yt[:, i], yp[:, i])) for i in range(5)],
               r2_overall=float(r2_score(yt, yp)),
               nrmse=nrmse.tolist(), nrmse_overall=float(nrmse.mean()),
               n=len(yt))
    return out


def table_rows(k, m1, m2):
    L = []
    for i in range(5):
        L.append(f"        $k={k[i]:.3f}$ & ${m1['r2'][i]:.4f}$ & {m1['nrmse'][i]:.4f} & "
                 f"{m1['abs_gt_1']['bins'][i]:.1f} & {m1['abs_gt_5']['bins'][i]:.1f} & "
                 f"{m2['r2'][i]:.4f} & {m2['nrmse'][i]:.4f} & "
                 f"{m2['abs_gt_1']['bins'][i]:.1f} & {m2['abs_gt_5']['bins'][i]:.1f} \\\\")
    L.append(r"        \midrule")
    L.append(f"        Overall & ${m1['r2_overall']:.4f}$ & {m1['nrmse_overall']:.4f} & "
             f"{m1['abs_gt_1']['overall']:.1f} & {m1['abs_gt_5']['overall']:.1f} & "
             f"{m2['r2_overall']:.4f} & {m2['nrmse_overall']:.4f} & "
             f"{m2['abs_gt_1']['overall']:.1f} & {m2['abs_gt_5']['overall']:.1f} \\\\")
    return "\n".join(L)


def main():
    s = make_split()
    y2 = predict(load_model(), s.X_te, s.asn)
    # v1 used the same input standardisation (StandardScaler on all 7204 sets)
    y1 = v1_predict(keras.models.load_model(V1_DIR / "v1_model.h5", compile=False), s.X_te)

    key = lambda a: [tuple(np.round(r, 6)) for r in a]
    v1_test = set(key(np.loadtxt(V1_DIR / "v1_test_params")))
    both = np.array([t in v1_test for t in key(s.X_te)])

    res = dict(n_v2_test=len(s.X_te), n_in_both_test_sets=int(both.sum()),
               n_exact_zero_truth=int(np.sum(s.y_te == 0)),
               both_test_sets=dict(v1=metrics(s.y_te[both], y1[both]),
                                   v2=metrics(s.y_te[both], y2[both])),
               full_v2_test_set=dict(v1=metrics(s.y_te, y1), v2=metrics(s.y_te, y2)))
    (RES_DIR / "ablation_v1.json").write_text(json.dumps(res, indent=1))
    (RES_DIR / "tables").mkdir(parents=True, exist_ok=True)
    b, f = res["both_test_sets"], res["full_v2_test_set"]
    (RES_DIR / "tables" / "ablation_v1_rows.tex").write_text(
        f"% Table A1: the {res['n_in_both_test_sets']} points in both the v1 and v2 test sets\n"
        + table_rows(s.k, b["v1"], b["v2"])
        + "\n\n% Full v2 test set (v1 saw part of it in training)\n"
        + table_rows(s.k, f["v1"], f["v2"]) + "\n")
    print(f"{res['n_in_both_test_sets']} test points shared by v1 and v2")
    for lab, m in (("v1", b["v1"]), ("v2", b["v2"])):
        print(f"  {lab}: R2 = {m['r2_overall']:.4f}  NRMSE = {m['nrmse_overall']:.4f}  "
              f"sign error >1: {m['abs_gt_1']['overall']:.1f}%  >5: {m['abs_gt_5']['overall']:.1f}%")
    print(f"wrote {RES_DIR}/ablation_v1.json and tables/ablation_v1_rows.tex")


if __name__ == "__main__":
    main()
