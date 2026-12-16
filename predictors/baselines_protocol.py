#!/usr/bin/env python3
"""
baselines_protocol.py -- SVM and MLP under any protocol, same code path.

The 28-configuration ablation ran these estimators under the published pair split
only. To place SVM and MLP in the cell-blind recovery table they have to be scored
on held-out CELL LINES, and the comparison between the two protocols is only clean
if nothing else changes. So this runs the SAME reference settings through the SAME
code, with the split as the only difference.

    python baselines_protocol.py --features <svm_training_matrix.csv> \\
        --protocol lco --out ~/cdr_paper --dry-run

Estimator settings are copied from the reference configurations of
ablate_baselines.py and are NOT tuned:

    linsvr   LinearSVR(C=1.0, epsilon=0.1, tol=1e-3, max_iter=10000)
    rbfsvr   SVR(kernel="rbf", C=1.0, gamma="scale", epsilon=0.1)
    mlp      MLPRegressor((128, 64), max_iter=60, early_stopping=True,
                          n_iter_no_change=8, learning_rate_init=1e-3)

Features are standardised on the training rows only. All drug and all cell columns
are used, which is the reference configuration.

One concession, declared: an RBF SVR does not finish on 80,000 training rows, so its
training set is subsampled to --rbf-max-train rows drawn with the run seed. The test
set is never subsampled, and the subsample size is recorded in every output. The
other two estimators train on everything.

Self-check: running this with --protocol lpo should reproduce the reference row of
the ablation run (R008). If it does not, the two are not comparable and the LCO
numbers should not be used until that is understood.

Predictions are written as predictions/<model>_test.csv with the identifier columns
plus y_true and y_pred, the format compare_runs.py and the panel read.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE / "lib", HERE.parent / "scripts" / "lib"):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from features import load as load_features                  # noqa: E402
from splits import make_split, describe, load_tissue_map     # noqa: E402

try:
    from runlog import start_run, finish_run, log
except ImportError:
    def start_run(name, config=None, root=None):
        class R:
            id, dir = "R000", Path(".")
        print("[runlog not found - writing to the current folder]")
        return R()

    def finish_run(*a, **k):
        pass

    def log(run, m):
        print(m, flush=True)


def build(name):
    from sklearn.svm import SVR, LinearSVR
    from sklearn.neural_network import MLPRegressor

    if name == "linsvr":
        return LinearSVR(C=1.0, epsilon=0.1, tol=1e-3, max_iter=10000,
                         random_state=0)
    if name == "rbfsvr":
        return SVR(kernel="rbf", C=1.0, gamma="scale", epsilon=0.1)
    if name == "mlp":
        return MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=60,
                            early_stopping=True, n_iter_no_change=8,
                            learning_rate_init=1e-3, random_state=0)
    raise SystemExit(f"unknown model {name!r}")


def metrics(y, p):
    from scipy.stats import pearsonr, spearmanr
    y, p = np.asarray(y, float), np.asarray(p, float)
    return dict(pcc=round(float(pearsonr(y, p)[0]), 5),
                scc=round(float(spearmanr(y, p)[0]), 5),
                rmse=round(float(np.sqrt(np.mean((y - p) ** 2))), 5))


def run_matched_folds(a, df, lay, cell_col, drug_col, X_):
    """score these estimators on exactly the folds another model was scored on.

    The point is row identity. DeepFusionCDR's cell-blind predictions exist on the
    phaseA design -- four folds over its own cohort -- so a fresh split of a larger
    table would put the models on different cells and the comparison would be worth
    nothing. This reads that design back out and reuses it.

    The training guard matches cdrlite_recovery.py exactly: a cell line held out in
    the fold being scored is removed from training even when another fold's rows
    contain it, because the phaseA folds are four independent draws rather than a
    partition.
    """
    import re
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.preprocessing import StandardScaler

    norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())

    F = pd.read_csv(X_(a.folds_from))
    need = {"fold", "sid", "dn"}
    missing = need - set(F.columns)
    if missing:
        raise SystemExit(
            f"{a.folds_from} is missing {sorted(missing)}. Use the predictions file "
            f"written by cdrlite_recovery.py (cdrlite_phaseA_predictions.csv.gz), "
            f"which carries fold, sid and dn.")
    F["sid"] = F.sid.astype(str)
    F["dn"] = F.dn.astype(str)
    folds = [int(f) for f in sorted(F.fold.unique())]

    name_col = next(c for c in df.columns if c.lower() == "drug_name")
    df = df.copy()
    df["_sid"] = df[cell_col].astype(str)
    df["_dn"] = df[name_col].map(norm)

    key_df = set(zip(df._sid, df._dn))
    F["_ok"] = [t in key_df for t in zip(F.sid, F.dn)]
    print(f"\nfold source {a.folds_from}")
    print(f"  {len(F):,} scored rows, folds {folds}, "
          f"{F.sid.nunique():,} cells, {F.dn.nunique():,} drugs")
    print(f"  {int(F._ok.sum()):,} of them exist in this feature table "
          f"({int((~F._ok).sum()):,} dropped)")
    F = F[F._ok].reset_index(drop=True)
    if F.empty:
        raise SystemExit("no scored row survives the join; check the identifiers")

    # A (cell, drug name) key can match several rows, because one drug name can carry
    # two drug ids with their own measurements. This used to keep whichever came last,
    # which put these models on 3,086 different measurements from the ones the fold
    # file recorded. The row is now chosen by its RESPONSE: among the candidates, the
    # one whose target equals the value the fold file recorded, verified per row.
    pos = {}
    for i, k in enumerate(zip(df._sid, df._dn)):
        pos.setdefault(k, []).append(i)
    ndup = sum(1 for v in pos.values() if len(v) > 1)
    if ndup:
        print(f"  {ndup:,} (cell, drug name) keys carry more than one measurement; "
              f"the one the fold file recorded is the one scored")
    if "y" not in F.columns:
        raise SystemExit(
            "the fold file has no y column, so row identity cannot be verified. Use "
            "cdrlite_phaseA_predictions.csv.gz, which carries it.")

    X = lay.matrix(df, True, True)
    y = df[lay.target].to_numpy(dtype=np.float64)
    sid_all = df._sid.to_numpy()
    print(f"feature matrix {X.shape[0]:,} x {X.shape[1]:,}")

    def choose(k, y_recorded):
        c = pos[k]
        if len(c) == 1:
            return c[0], abs(y[c[0]] - y_recorded)
        d = [abs(y[i] - y_recorded) for i in c]
        j = int(np.argmin(d))
        return c[j], d[j]

    models = [m.strip() for m in a.models.split(",") if m.strip()]
    plan = []
    for f in folds:
        sub = F[F.fold == f]
        picked = [choose(k, yy) for k, yy in
                  zip(zip(sub.sid, sub.dn), sub.y.to_numpy(float))]
        ok = np.array([p[1] <= 1e-6 for p in picked])
        te_all = np.array([p[0] for p in picked], dtype=np.int64)
        worst_all = max((p[1] for p in picked), default=0.0)
        bad = int((~ok).sum())
        if bad and not getattr(a, "drop_unmatched", False):
            raise SystemExit(
                f"fold {f}: {bad:,} rows have no measurement matching the one the "
                f"fold file recorded (largest gap {worst_all:.2e}). The two files do "
                f"not describe the same measurements; stopping rather than putting "
                f"models on different rows.\n"
                f"Pass --drop-unmatched to score the rows that DO match and have the "
                f"count reported, which is what the cell-blind table already does.")
        te = te_all[ok]
        worst = max((p[1] for p, k in zip(picked, ok) if k), default=0.0)
        if bad:
            print(f"  fold {f}: {bad:,} of {len(picked):,} scored rows dropped -- the "
                  f"fold file's response matches no measurement for that key "
                  f"(largest gap among them {worst_all:.2e})")
        if len(set(te)) != len(te):
            raise SystemExit(f"fold {f}: the same row was chosen twice; stopping")
        amb = sum(1 for k in zip(sub.sid, sub.dn) if len(pos[k]) > 1)
        te_cells = set(sub.sid.unique())
        tr = np.where(~np.isin(sid_all, list(te_cells)))[0]
        plan.append((f, tr, te, len(te_cells)))
        print(f"  fold {f}: train {len(tr):,}  test {len(te):,}  "
              f"held-out cells {len(te_cells):,}  "
              f"(cells in both: {len(te_cells & set(sid_all[tr]))})")
        print(f"           {amb:,} scored rows had more than one candidate "
              f"measurement; all resolved by response, largest gap {worst:.2e}")

    if a.dry_run:
        print("\n--dry-run: folds matched, nothing fitted, nothing written.")
        return

    run = start_run("baselines-matched-folds", config=vars(a), root=a.out)
    (run.dir / "predictions").mkdir(exist_ok=True)
    (run.dir / "split.txt").write_text(
        f"folds reused from {a.folds_from}\n"
        + "\n".join(f"fold {f}: train {len(tr):,} rows, test {len(te):,} rows, "
                    f"{nc} held-out cell lines" for f, tr, te, nc in plan)
        + "\nA cell line held out in the fold being scored is excluded from "
          "training even if another fold contains it.\n")

    rng = np.random.default_rng(a.seed)
    if a.train_cap:
        capped = []
        for f, tr, te, nc in plan:
            if len(tr) > a.train_cap:
                tr = rng.choice(tr, size=a.train_cap, replace=False)
            capped.append((f, tr, te, nc))
        plan = capped
        print(f"\ntraining rows capped at {a.train_cap:,} per fold, drawn with "
              f"seed {a.seed}. The test set is untouched.")

    rows, preds = [], {m: [] for m in models}
    for name in models:
        for f, tr, te, nc in plan:
            tr_m, sub = tr, None
            if name == "rbfsvr" and len(tr) > a.rbf_max_train:
                tr_m = rng.choice(tr, size=a.rbf_max_train, replace=False)
                sub = a.rbf_max_train
            sc = StandardScaler().fit(X[tr_m])
            t0 = time.time()
            model = build(name)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(sc.transform(X[tr_m]), y[tr_m])
                conv = not any(issubclass(w.category, ConvergenceWarning)
                               for w in caught)
            p = model.predict(sc.transform(X[te]))
            mins = (time.time() - t0) / 60.0
            m = metrics(y[te], p)
            o = pd.DataFrame({c: df.iloc[te][c].values for c in lay.ids})
            o["fold"], o["y_true"], o["y_pred"] = f, y[te], p
            preds[name].append(o)
            rows.append(dict(model=name, fold=f, n_train=len(tr_m),
                             train_cap=a.train_cap, subsampled_to=sub,
                             n_test=len(te), held_out_cells=nc,
                             minutes=round(mins, 2), converged=conv, **m))
            log(run, f"{name:<8} fold {f:<3} PCC {m['pcc']:.4f}  "
                     f"RMSE {m['rmse']:.4f}   {mins:.1f} min"
                     + ("" if conv else "   DID NOT CONVERGE"))
        pd.concat(preds[name], ignore_index=True).to_csv(
            run.dir / "predictions" / f"{name}_matched_folds.csv", index=False)

    T = pd.DataFrame(rows)
    T.to_csv(run.dir / "metrics.csv", index=False)
    agg = T.groupby("model")[["pcc", "scc", "rmse"]].mean().round(5)
    text = ("Scored on the folds of " + str(a.folds_from) + "\n"
            "Same held-out cell lines as DeepFusionCDR and CDR-Lite, so the "
            "panel can compare them row for row.\n"
            "Reference settings, untuned. Standardised on training rows only.\n\n"
            + T.to_string(index=False) + "\n\nmean over folds\n"
            + agg.to_string() + "\n")
    (run.dir / "summary.txt").write_text(text)
    print("\n" + text)
    finish_run(run, "ok", f"{len(models)} models x {len(plan)} folds")
    print(f"Everything is in {run.dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--target", default=None)
    ap.add_argument("--protocol", default="lco",
                    choices=["lpo", "lco", "ldo", "lto"])
    ap.add_argument("--folds-from", default=None,
                    help="a predictions file carrying fold, sid and dn columns "
                         "(the one written by cdrlite_recovery.py). Its exact "
                         "fold-to-cell-line assignment is reused, so these models "
                         "are scored on the SAME held-out cells as DeepFusionCDR "
                         "and CDR-Lite instead of a fresh split of a different "
                         "cohort. Overrides --protocol.")
    ap.add_argument("--tissue-map", default=None)
    ap.add_argument("--models", default="linsvr,rbfsvr,mlp")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rbf-max-train", type=int, default=20000,
                    help="training rows for the RBF SVR only; it does not finish "
                         "on the full set")
    ap.add_argument("--train-cap", type=int, default=None,
                    help="cap EVERY model's training rows at this many, drawn with "
                         "the run seed. Used to match the training volume another "
                         "model had, so that a difference cannot be explained by "
                         "one side simply seeing more data.")
    ap.add_argument("--drop-unmatched", action="store_true",
                    help="with --folds-from: score only the rows whose response "
                         "matches the one the fold file recorded, dropping the rest "
                         "and reporting the count. Without this the run stops on the "
                         "first unmatched row.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default="~/cdr_paper")
    a = ap.parse_args()

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.preprocessing import StandardScaler

    X_ = os.path.expanduser
    df, lay = load_features(X_(a.features), a.target)
    cell_col = next(c for c in df.columns if c.lower() == "sanger_id")
    drug_col = next(c for c in df.columns if c.lower() == "drug_id")

    if a.folds_from:
        run_matched_folds(a, df, lay, cell_col, drug_col, X_)
        return

    tis = None
    if a.protocol == "lto":
        if not a.tissue_map:
            raise SystemExit("--protocol lto needs --tissue-map")
        tis = load_tissue_map(X_(a.tissue_map), df, cell_col)
        keep = tis.notna().to_numpy()
        if not keep.all():
            print(f"dropping {int((~keep).sum()):,} rows with no tissue label")
            df = df[keep].reset_index(drop=True)
            tis = tis[keep].reset_index(drop=True)

    tr, va, te = make_split(df, a.protocol, a.seed, cell_col, drug_col, tis)
    split_text = describe(df, a.protocol, tr, va, te, cell_col, drug_col, tis)
    print()
    print(split_text)

    X = lay.matrix(df, True, True)
    y = df[lay.target].to_numpy(dtype=np.float64)
    print(f"\nfeature matrix {X.shape[0]:,} x {X.shape[1]:,}   "
          f"train {len(tr):,}  test {len(te):,}")
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    print(f"models: {models}")
    print(f"RBF SVR will train on at most {a.rbf_max_train:,} rows "
          f"({'subsampled' if len(tr) > a.rbf_max_train else 'no subsampling needed'})")

    if a.dry_run:
        print("\n--dry-run: split and matrix checked. Nothing fitted, nothing "
              "written.")
        return

    run = start_run(f"baselines-{a.protocol}", config=vars(a), root=a.out)
    (run.dir / "split.txt").write_text(split_text + "\n")
    (run.dir / "predictions").mkdir(exist_ok=True)

    rng = np.random.default_rng(a.seed)
    rows = []
    for name in models:
        tr_m = tr
        sub = None
        if name == "rbfsvr" and len(tr) > a.rbf_max_train:
            tr_m = rng.choice(tr, size=a.rbf_max_train, replace=False)
            sub = a.rbf_max_train
        sc = StandardScaler().fit(X[tr_m])
        Xtr, Xte = sc.transform(X[tr_m]), sc.transform(X[te])

        t0 = time.time()
        model = build(name)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(Xtr, y[tr_m])
            converged = not any(issubclass(w.category, ConvergenceWarning)
                                for w in caught)
        pred = model.predict(Xte)
        mins = (time.time() - t0) / 60.0

        m = metrics(y[te], pred)
        out = pd.DataFrame({c: df.iloc[te][c].values for c in lay.ids})
        out["y_true"] = y[te]
        out["y_pred"] = pred
        out.to_csv(run.dir / "predictions" / f"{name}_test.csv", index=False)
        rows.append(dict(model=name, protocol=a.protocol.upper(),
                         n_train=len(tr_m), subsampled_to=sub, n_test=len(te),
                         n_features=X.shape[1], minutes=round(mins, 2),
                         converged=converged, **m))
        log(run, f"{name:<8} PCC {m['pcc']:.4f}  SCC {m['scc']:.4f}  "
                 f"RMSE {m['rmse']:.4f}   {mins:.1f} min"
                 + ("" if converged else "   DID NOT CONVERGE"))

    T = pd.DataFrame(rows)
    T.to_csv(run.dir / "metrics.csv", index=False)
    text = (f"protocol {a.protocol.upper()}, split seed {a.seed}\n"
            f"{len(df):,} rows, {X.shape[1]:,} features, test {len(te):,}\n"
            "Reference settings copied from ablate_baselines.py, untuned.\n"
            "Features standardised on training rows only.\n"
            + (f"RBF SVR trained on a {a.rbf_max_train:,}-row subsample of the "
               f"training set, drawn with seed {a.seed}; the test set is whole.\n"
               if any(r["subsampled_to"] for r in rows) else "")
            + "\n" + T.to_string(index=False) + "\n")
    (run.dir / "summary.txt").write_text(text)
    print("\n" + text)
    if a.protocol == "lpo":
        print("Self-check: these should match the reference row of the ablation "
              "run (R008). If they do not, stop and find out why before using the "
              "cell-blind numbers.")
    finish_run(run, "ok", f"{a.protocol.upper()} {len(models)} models")
    print(f"Everything is in {run.dir}")


if __name__ == "__main__":
    main()
