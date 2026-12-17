"""
Retraining experiments with the final configuration (paper Sect. 4.3 and App. B).

  * grid  : every N_res in {4,6,8,10} x N_u in {32,64,96,128}, 3 seeds each,
            trained on the training rows and scored on the test set (App. B,
            tab:hp_grid, fig:hp_grid);
  * cv    : 5-fold cross-validation over all 7204 simulations, 3 seeds per
            fold (tab:cv);
  * lc    : learning curve, 20-100% of the training rows, 3 seeds (fig:stability).

78 trainings in total, about 2 min each on one CPU core pair.

    conda activate cii_emu
    python network_grid.py run 0 4        # worker 0 of 4 (start 4 of these)
    python network_grid.py run 1 4
    ...
    python network_grid.py aggregate      # summary.json + table rows

Each training writes results/network_grid/runs/<job>.json and is skipped if
that file exists, so the run can be stopped and resumed.  Every setting not
varied here (dropout, optimiser, learning-rate schedule, early stopping,
batch size, validation split) is the one in emulator.py.
"""

import json
import random
import sys
import time

import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold

from emulator import (BATCH_SIZE, EPOCHS, HP, LR_SCHEDULE, PATIENCE, RES_DIR,
                      SEED, VAL_FRAC, ArcSinhTransform, build_model, make_split)

OUT = RES_DIR / "network_grid"
RUNS = OUT / "runs"
TAB = RES_DIR / "tables"

SEEDS = [0, 1, 2]
NRES = [4, 6, 8, 10]
NU = [32, 64, 96, 128]
FRACS = [0.2, 0.4, 0.6, 0.8, 1.0]
N_FOLDS = 5
ADOPTED = (HP["n_res_blocks"], HP["n_units"])


# ══════════════════════════════════════════════════════════════════════════════
#  Training
# ══════════════════════════════════════════════════════════════════════════════

class BestWeights(keras.callbacks.Callback):
    """Keep the weights of the lowest-val_loss epoch and restore them at the end
    (equivalent to the ModelCheckpoint file used for the published model)."""

    def on_train_begin(self, logs=None):
        self.best, self.w, self.epoch = np.inf, None, -1

    def on_epoch_end(self, epoch, logs=None):
        v = logs.get("val_loss")
        if v is not None and v < self.best:
            self.best, self.w, self.epoch = v, self.model.get_weights(), epoch + 1

    def on_train_end(self, logs=None):
        if self.w is not None:
            self.model.set_weights(self.w)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def train_eval(X_fit, y_fit, X_eval, y_eval, seed, n_res=None, n_units=None):
    """Train with the final configuration; return metrics on (X_eval, y_eval)."""
    n_res = HP["n_res_blocks"] if n_res is None else n_res
    n_units = HP["n_units"] if n_units is None else n_units
    set_seed(seed)
    asn = ArcSinhTransform().fit(y_fit)
    model = build_model(n_res_blocks=n_res, n_units=n_units,
                        dropout_rate=HP["dropout_rate"], lr=HP["lr"])
    best = BestWeights()
    cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE),
           keras.callbacks.ReduceLROnPlateau(monitor="val_loss", **LR_SCHEDULE),
           best]
    t0 = time.time()
    h = model.fit(X_fit, asn.transform(y_fit), validation_split=VAL_FRAC,
                  epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=cbs,
                  verbose=0, shuffle=True)
    yp = asn.inverse_transform(model.predict(X_eval, verbose=0, batch_size=4096))
    return dict(seed=seed, n_res=n_res, n_units=n_units,
                n_params=int(model.count_params()),
                epochs_run=len(h.history["loss"]), best_epoch=best.epoch,
                best_val_mse_arcsinh=float(best.best),
                r2=float(r2_score(y_eval, yp)),
                r2_bins=[float(r2_score(y_eval[:, i], yp[:, i])) for i in range(5)],
                rmse=float(np.sqrt(mean_squared_error(y_eval, yp))),
                rmse_bins=np.sqrt(np.mean((y_eval - yp) ** 2, 0)).tolist(),
                seconds=time.time() - t0)


def jobs():
    """All 78 jobs, cheap ones first: (kind, arg, seed)."""
    J = []
    for s in SEEDS:
        J += [("cv", f, s) for f in range(N_FOLDS)]
        J += [("lc", fr, s) for fr in FRACS]
    for s in SEEDS:
        J += [("grid", (nr, nu), s) for nr in NRES for nu in NU]
    return J


def job_id(job):
    kind, a, s = job
    if kind == "grid":
        return f"grid_r{a[0]}_u{a[1]}_s{s}"
    if kind == "cv":
        return f"cv_f{a}_s{s}"
    return f"lc_{int(round(a * 100)):03d}_s{s}"


def run(worker=0, n_workers=1):
    """Run every n_workers-th job, starting at `worker`."""
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    RUNS.mkdir(parents=True, exist_ok=True)
    s = make_split()
    P, Y = np.vstack([s.X_tr, s.X_te]), np.vstack([s.y_tr, s.y_te])
    folds = list(KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(P))
    for i, job in enumerate(jobs()):
        if i % n_workers != worker:
            continue
        jid = job_id(job)
        path = RUNS / f"{jid}.json"
        if path.exists():
            continue
        kind, a, seed = job
        if kind == "grid":
            r = train_eval(s.X_tr, s.y_tr, s.X_te, s.y_te, seed, n_res=a[0], n_units=a[1])
        elif kind == "cv":
            tr, va = folds[a]
            r = train_eval(P[tr], Y[tr], P[va], Y[va], seed)
            r.update(fold=a, n_train=len(tr), n_eval=len(va))
        else:
            n = int(round(len(s.X_tr) * a))
            # nested subsets within a seed: the 20% subset is inside the 40% one, ...
            idx = np.random.default_rng(1000 + seed).permutation(len(s.X_tr))[:n]
            r = train_eval(s.X_tr[idx], s.y_tr[idx], s.X_te, s.y_te, seed)
            r.update(frac=a, n_train=n)
        r["job"] = jid
        path.write_text(json.dumps(r, indent=1))
        print(f"{jid}  R2={r['r2']:.4f}  RMSE={r['rmse']:.2f}  "
              f"epochs={r['epochs_run']}  {r['seconds']:.0f} s", flush=True)


# ══════════════════════════════════════════════════════════════════════════════
#  Aggregation
# ══════════════════════════════════════════════════════════════════════════════

def _std(x):
    return float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")


def load_runs():
    return [json.loads(p.read_text()) for p in sorted(RUNS.glob("*.json"))]


def aggregate(R=None):
    """Grid, CV and learning-curve summaries (mean and sample std over seeds)."""
    R = load_runs() if R is None else R
    grid = [r for r in R if r["job"].startswith("grid")]
    cv = [r for r in R if r["job"].startswith("cv")]
    lc = [r for r in R if r["job"].startswith("lc")]
    S = {"n_results": len(R)}

    G = {}
    for nr in NRES:
        for nu in NU:
            rr = [r for r in grid if r["n_res"] == nr and r["n_units"] == nu]
            if not rr:
                continue
            f = lambda key: np.array([r[key] for r in rr])
            G[f"{nr}x{nu}"] = dict(
                n_res=nr, n_units=nu, n=len(rr), n_params=rr[0]["n_params"],
                val_mean=float(f("best_val_mse_arcsinh").mean()),
                val_std=_std(f("best_val_mse_arcsinh")),
                r2_mean=float(f("r2").mean()), r2_std=_std(f("r2")),
                rmse_mean=float(f("rmse").mean()), rmse_std=_std(f("rmse")),
                epochs_mean=float(f("epochs_run").mean()),
                seconds_mean=float(f("seconds").mean()))
    S["grid"] = G

    if cv:
        folds = sorted({r["fold"] for r in cv})
        per = {f: [r for r in cv if r["fold"] == f] for f in folds}
        fr2 = np.array([np.mean([r["r2"] for r in per[f]]) for f in folds])
        frm = np.array([np.mean([r["rmse"] for r in per[f]]) for f in folds])
        S["cv"] = dict(
            n_runs=len(cv),
            r2_mean=float(np.mean([r["r2"] for r in cv])),
            rmse_mean=float(np.mean([r["rmse"] for r in cv])),
            r2_std_across_folds=_std(fr2), rmse_std_across_folds=_std(frm),
            rmse_std_within_fold=float(np.mean([_std([r["rmse"] for r in per[f]])
                                                for f in folds])))

    if lc:
        fracs = sorted({r["frac"] for r in lc})
        L = {}
        for fr in fracs:
            rr = [r for r in lc if r["frac"] == fr]
            L[str(fr)] = dict(n_train=rr[0]["n_train"],
                              rmse=[r["rmse"] for r in rr],
                              rmse_mean=float(np.mean([r["rmse"] for r in rr])),
                              rmse_std=_std([r["rmse"] for r in rr]),
                              r2_mean=float(np.mean([r["r2"] for r in rr])))
        S["learning_curve"] = L
        S["learning_curve_seeds"] = {
            str(s): [(r["n_train"], r["rmse"])
                     for r in sorted([r for r in lc if r["seed"] == s], key=lambda r: r["frac"])]
            for s in sorted({r["seed"] for r in lc})}
    return S


def table_grid(G):
    lines = []
    for key, g in G.items():
        star = r"$^\star$" if (g["n_res"], g["n_units"]) == ADOPTED else ""
        lines.append(
            (f"        {g['n_res']} & {g['n_units']}{star} & {g['n_params']:,} & "
             f"${1e3 * g['val_mean']:.2f}\\pm{1e3 * g['val_std']:.2f}$ & "
             f"${g['r2_mean']:.4f}\\pm{g['r2_std']:.4f}$ & "
             f"${g['rmse_mean']:.1f}\\pm{g['rmse_std']:.1f}$ & "
             f"{g['epochs_mean']:.0f} \\\\").replace(",", "{,}"))
    return "\n".join(lines) + "\n"


def main_aggregate():
    S = aggregate()
    OUT.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(S, indent=1))
    if S["grid"]:
        (TAB / "network_grid_rows.tex").write_text(table_grid(S["grid"]))
    if "cv" in S:          # first two rows of tab:cv; the NLPD row is in validation.json
        c = S["cv"]
        (TAB / "cv_rows.tex").write_text(
            f"        5-fold CV-$\\Rsq$   & {c['r2_mean']:.4f} & {c['r2_std_across_folds']:.4f} \\\\\n"
            f"        5-fold CV-RMSE     & {c['rmse_mean']:.1f}   & {c['rmse_std_across_folds']:.1f} \\\\\n")
    print(f"{S['n_results']} runs")
    if "cv" in S:
        c = S["cv"]
        print(f"CV: R2 = {c['r2_mean']:.4f} +- {c['r2_std_across_folds']:.4f}, "
              f"RMSE = {c['rmse_mean']:.1f} +- {c['rmse_std_across_folds']:.1f} "
              f"(seed scatter within a fold {c['rmse_std_within_fold']:.1f})")
    for fr, l in S.get("learning_curve", {}).items():
        print(f"LC {float(fr):.0%}: N = {l['n_train']}, "
              f"RMSE = {l['rmse_mean']:.1f} +- {l['rmse_std']:.1f}")
    print(f"wrote {OUT}/summary.json and {TAB}/network_grid_rows.tex")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "run":
        w, nw = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) >= 4 else (0, 1)
        run(w, nw)
    elif len(sys.argv) >= 2 and sys.argv[1] == "aggregate":
        main_aggregate()
    else:
        sys.exit(__doc__)
