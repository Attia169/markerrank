#!/usr/bin/env python3
"""
ablate_baselines.py -- step 4. Why did the SVM improve by +0.604 and the MLP by
+0.432, when every method whose code was released reproduces within 0.04?

Varies one factor at a time around a reference configuration, everything else held
fixed, and reports Pearson, Spearman and RMSE for each. CPU only.

    # 1. look before you leap: prints the detected columns and the plan, runs nothing
    python ablate_baselines.py --features <feature_table.csv> --dry-run

    # 2. a fast pass, small subsamples, under an hour
    python ablate_baselines.py --features <feature_table.csv> --quick

    # 3. the real thing
    python ablate_baselines.py --features <feature_table.csv>

The split is built the same way your train_svm.py builds it: train_test_split to
hold out 20%, then again to hold out 10% of the remainder for validation, same seed.
Scaling is fitted on the training partition only. Per-pair test predictions are
written for every configuration, because every interval in the paper is recomputed
from them.

Writes only inside its own run folder under ~/cdr_paper/runs/. Nothing else is
touched.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE / "lib", HERE.parent / "scripts" / "lib"):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from features import load as load_features          # noqa: E402

try:
    from runlog import start_run, finish_run, log
except ImportError:                                   # still usable without it
    def start_run(name, config=None, root=None):
        class R:
            id, dir = "R000", Path(".")
        print("[runlog not found - writing to the current folder]")
        return R()

    def finish_run(*a, **k):
        pass

    def log(run, m):
        print(m, flush=True)


# ---------------------------------------------------------------- the factors
# Attia's published configuration, read out of
# MSY_Share/Table2/SVM/hyperparameters.yaml on 5 Oct 2026:
#   kernel linear (LinearSVR on the FULL training set), C 1.0, epsilon 0.1,
#   tol 0.001, max_iter 10000, test 0.20, val 0.10, seed 42
REFERENCE = dict(model="linsvr", scale=True, use_drug=True, use_cell=True,
                 n_cell=None, n_train=None, tuned=False)
RBF_MAX_TRAIN = 20000          # her rbf_max_train, used only when kernel is rbf

FACTORS = {
    "scaling": [dict(scale=True), dict(scale=False)],
    "features": [dict(use_drug=True, use_cell=True),
                 dict(use_drug=True, use_cell=False),
                 dict(use_drug=False, use_cell=True)],
    "cell PCA components": [dict(n_cell=None), dict(n_cell=50), dict(n_cell=25)],
    "training rows": [dict(n_train=5000), dict(n_train=20000),
                      dict(n_train=50000), dict(n_train=None)],
    "hyperparameters": [dict(tuned=False), dict(tuned=True)],
}


def build_model(cfg, unscaled_cap=1000):
    from sklearn.svm import SVR, LinearSVR
    from sklearn.neural_network import MLPRegressor

    m, tuned = cfg["model"], cfg["tuned"]
    if m == "linsvr":
        # untuned = exactly the yaml; tuned = a harder fit.
        # Unscaled data makes the solver crawl, so its budget is capped and the
        # row is reported as "did not converge in N iterations", which is the
        # answer to that factor rather than a failure of the experiment.
        it = 10000 if not tuned else 50000
        if not cfg["scale"]:
            it = min(it, unscaled_cap)
        return LinearSVR(C=1.0 if not tuned else 10.0, epsilon=0.1,
                         tol=1e-3, max_iter=it, random_state=0)
    if m == "rbfsvr":
        return SVR(kernel="rbf", C=1.0 if not tuned else 10.0,
                   gamma="scale", epsilon=0.1)
    if m == "mlp":
        h = (128, 64) if not tuned else (512, 256, 64)
        return MLPRegressor(hidden_layer_sizes=h, max_iter=60 if not tuned else 200,
                            early_stopping=True, n_iter_no_change=8,
                            learning_rate_init=1e-3, random_state=0)
    raise SystemExit(f"unknown model {m}")


def metrics(y, p):
    from scipy.stats import pearsonr, spearmanr
    y, p = np.asarray(y, float), np.asarray(p, float)
    return dict(pcc=float(pearsonr(y, p)[0]),
                scc=float(spearmanr(y, p)[0]),
                rmse=float(np.sqrt(np.mean((y - p) ** 2))))


def run_one(cfg, df, lay, seed, run, tag, unscaled_cap=1000):
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    idx = np.arange(len(df))
    tr_val, te = train_test_split(idx, test_size=0.2, random_state=seed)
    tr, _va = train_test_split(tr_val, test_size=0.1, random_state=seed)

    if cfg["n_train"] and cfg["n_train"] < len(tr):
        rng = np.random.default_rng(seed)
        tr = rng.choice(tr, size=cfg["n_train"], replace=False)

    X = lay.matrix(df, cfg["use_drug"], cfg["use_cell"], cfg["n_cell"])
    y = df[lay.target].to_numpy(dtype=np.float64)
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]

    if cfg["scale"]:
        sc = StandardScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)

    t0 = time.time()
    model = build_model(cfg, unscaled_cap)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(Xtr, ytr)
        converged = not any(issubclass(w.category, ConvergenceWarning)
                            for w in caught)
    pred = model.predict(Xte)
    mins = (time.time() - t0) / 60.0

    m = metrics(yte, pred)
    outd = run.dir / "predictions"
    outd.mkdir(exist_ok=True)
    out = pd.DataFrame({c: df.iloc[te][c].values for c in lay.ids})
    out["y_true"] = yte
    out["y_pred"] = pred
    out.to_csv(outd / f"{tag}.csv", index=False)

    return dict(tag=tag, n_train=len(tr), n_test=len(te),
                n_features=X.shape[1], minutes=round(mins, 2),
                converged=converged, **m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True,
                    help="the feature table your SVM/MLP already read")
    ap.add_argument("--target", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--models", default="linsvr,rbfsvr,mlp",
                    help="comma separated: linsvr, rbfsvr, mlp")
    ap.add_argument("--quick", action="store_true",
                    help="cap training rows at 5,000 everywhere")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the detected columns and the plan, run nothing")
    ap.add_argument("--root", default="~/cdr_paper")
    ap.add_argument("--unscaled-max-iter", type=int, default=1000,
                    help="iteration cap for LinearSVR on unscaled data")
    ap.add_argument("--resume", nargs="+", default=None,
                    help="one or more metrics.csv files from earlier runs; "
                         "every configuration finished in any of them is "
                         "skipped")
    a = ap.parse_args()

    df, lay = load_features(a.features, a.target)
    models = [m.strip() for m in a.models.split(",") if m.strip()]

    plan = []
    for model in models:
        base = dict(REFERENCE, model=model)
        if model == "rbfsvr":
            base["n_train"] = RBF_MAX_TRAIN        # as her yaml does
        if a.quick:
            base["n_train"] = 5000
        plan.append((f"{model}:reference", dict(base)))
        for fname, variants in FACTORS.items():
            for v in variants:
                cfg = dict(base, **v)
                if cfg == base:
                    continue
                if a.quick and cfg["n_train"] not in (None, 5000):
                    continue
                if a.quick and cfg["n_train"] is None:
                    cfg["n_train"] = 5000
                if cfg["model"] == "rbfsvr" and (cfg["n_train"] is None
                                                 or cfg["n_train"] > RBF_MAX_TRAIN):
                    continue        # an RBF SVR on the full set would not finish
                bits = "-".join(f"{k}{v[k]}" for k in v)
                plan.append((f"{model}:{fname.split()[0]}:{bits}", cfg))

    done = set()
    for path in (a.resume or []):
        try:
            prev = pd.read_csv(path)
            got = set(prev.loc[prev["pcc"].notna(), "tag"].astype(str))
            done |= got
            print(f"resuming: {len(got)} finished in {path}")
        except Exception as e:
            print(f"could not read {path}: {e}")
    if done:
        print(f"skipping {len(done)} configuration(s) already done\n")

    seen, uniq = set(), []
    for tag, cfg in plan:
        if tag in done:
            continue
        key = (cfg["model"], tuple(sorted(cfg.items(), key=lambda kv: kv[0])))
        if key in seen:
            continue
        seen.add(key)
        uniq.append((tag, cfg))

    print(f"\n{len(uniq)} configurations, one factor changed at a time")
    for tag, cfg in uniq:
        print(f"  {tag:<46} rows={cfg['n_train'] or 'all'}  "
              f"drug={cfg['use_drug']} cell={cfg['use_cell']} "
              f"pc={cfg['n_cell'] or 'all'} scale={cfg['scale']} "
              f"tuned={cfg['tuned']}")

    if a.dry_run:
        print("\n--dry-run: nothing was fitted and nothing was written.")
        print("If the column detection above looks right, drop --dry-run.")
        return

    run = start_run("baseline-ablation",
                    config=dict(features=a.features, seed=a.seed,
                                models=models, quick=a.quick,
                                n_configs=len(uniq)),
                    root=a.root)
    log(run, f"{len(uniq)} configurations on {len(df):,} pairs")
    log(run, f"drug features {len(lay.drug)}, cell features {len(lay.cell)}")

    rows = []
    for i, (tag, cfg) in enumerate(uniq, 1):
        log(run, f"[{i}/{len(uniq)}] {tag}")
        try:
            r = run_one(cfg, df, lay, a.seed, run, tag)
            r.update({k: cfg[k] for k in
                      ("model", "scale", "use_drug", "use_cell", "n_cell",
                       "tuned")})
            rows.append(r)
            log(run, f"        PCC {r['pcc']:.4f}  SCC {r['scc']:.4f}  "
                     f"RMSE {r['rmse']:.4f}   ({r['minutes']} min)")
        except Exception as e:                              # a failure is a result
            log(run, f"        FAILED: {type(e).__name__}: {e}")
            rows.append(dict(tag=tag, pcc=np.nan, scc=np.nan, rmse=np.nan,
                             error=f"{type(e).__name__}: {e}",
                             **{k: cfg[k] for k in ("model", "scale", "use_drug",
                                                    "use_cell", "n_cell", "tuned")}))
        pd.DataFrame(rows).to_csv(run.dir / "metrics.csv", index=False)

    tab = pd.DataFrame(rows).sort_values("pcc", ascending=False)
    (run.dir / "summary.txt").write_text(tab.to_string(index=False) + "\n")
    print("\n" + tab[["tag", "n_train", "pcc", "scc", "rmse"]].to_string(index=False))

    # the values printed in the parent paper, Table I
    pub = {"SVM": 0.27, "MLP": 0.50}
    note = []
    for k, v in pub.items():
        near = tab[(tab["pcc"] - v).abs() < 0.03]
        if len(near):
            note.append(f"{k}: {len(near)} configuration(s) within 0.03 of the "
                        f"published {v}")
    (run.dir / "near_published.txt").write_text(
        ("\n".join(note) if note else
         "No configuration lands within 0.03 of a published value. That is the "
         "finding: the published figure cannot be recovered from what was "
         "released.") + "\n")
    for n in note:
        log(run, n)

    finish_run(run, "ok", f"{len(uniq)} configurations")
    print(f"\nEverything is in {run.dir}")


if __name__ == "__main__":
    main()
