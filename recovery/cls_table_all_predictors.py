#!/usr/bin/env python3
"""
cls_table_all_predictors.py -- score every cell-blind predictor as a classifier.

Table 2 covers CDR-Lite only, because only CDR-Lite was trained as a classifier. But
every predictor in Table 1 already produces a continuous prediction on the same held-out
rows, and your own label file already defines, per fold, which pairs are sensitive. So
the classification question can be asked of all thirteen without training anything.

Labels come from cls_labels_gdsc2.csv: label_final_lco_NN for fold NN, where the q07
cutoff was computed from that drug's TRAINING cell lines only, so the labels do not leak
the test set. 1 = sensitive.

ORIENTATION. Sensitive means a LOW LN_IC50, so a predictor that predicts a low value is
predicting sensitivity. The score fed to AUROC is therefore MINUS the prediction. Getting
this backwards puts every AUROC below 0.5, which is why the script prints the convention
and includes the oracle check below.

THE ORACLE ROW. Scoring with minus the MEASURED response is the best any predictor could
do if it knew the response exactly. It is not 1.0, because the label threshold differs
per drug while the score is pooled across drugs. That gap measures how much of the pooled
classification task is drug identity rather than within-drug discrimination, and it is
the ceiling for this table. If the oracle comes out below 0.5 the orientation is wrong
and the script stops.

    python cls_table_all_predictors.py \\
      --folds  ~/cdr_paper/runs/R022_2026-10-06_cdrlite-biomarker/cdrlite_phaseA_predictions.csv.gz \\
      --preds  ~/cdr_paper/runs/R035_2026-10-08_baselines-matched-folds/predictions \\
      --preds  ~/cdr_paper/runs/R038_2026-10-08_deeptta-matched-folds/predictions \\
      --labels ~/my_first_project/experiments/cls_gdsc/results/labels_gdsc2/cls_labels_gdsc2.csv

Add --boot 2000 --against DeepFusionCDR --with TissueMean,deeptta for paired intervals on
those specific comparisons. Left off by default because a full 13-predictor bootstrap is
slow and the pattern is usually plain without it.

Read-only on its inputs. Writes one report into a numbered run folder.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = 1

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE / "lib", HERE.parent / "scripts" / "lib"):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))
try:
    from runlog import start_run, finish_run, log
except ImportError:
    print("WARNING: runlog not importable; writing to the current directory with no "
          "run id.")

    def start_run(name, config=None, root=None):
        class R:
            id, dir = "R000", Path(".")
        return R()

    def finish_run(*a, **k):
        pass

    def log(run, m):
        print(m, flush=True)

X = os.path.expanduser
KEY = ["fold", "sid", "dn"]
NOT_PREDICTORS = {"fold", "drug", "cell", "y", "sid", "dn"}
FOLDS = {7: "07", 13: "13", 21: "21", 99: "99"}

norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())


def auroc(y, s):
    """Mann-Whitney U, ties averaged. y is 0/1, s is the score."""
    y = np.asarray(y)
    n1 = int(y.sum())
    n0 = y.size - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(s).rank(method="average").to_numpy()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def aupr(y, s):
    """Average precision for the positive class, computed from the ranking."""
    y = np.asarray(y)
    n1 = int(y.sum())
    if n1 == 0:
        return np.nan
    o = np.argsort(-np.asarray(s, dtype=float), kind="mergesort")
    hit = y[o].astype(float)
    tp = np.cumsum(hit)
    prec = tp / np.arange(1, hit.size + 1)
    return float((prec * hit).sum() / n1)


def load_fold_source(path):
    W = pd.read_csv(X(path))
    for c in KEY + ["y"]:
        if c not in W.columns:
            raise SystemExit(f"{path} has no {c!r} column; columns are "
                             f"{list(W.columns)}")
    W["sid"] = W.sid.astype(str)
    W["dn"] = W.dn.map(norm)
    models = [c for c in W.columns
              if c not in NOT_PREDICTORS
              and not re.search(r"_seed\d+$", str(c))]
    W = W[KEY + ["y"] + models].copy()
    if W.duplicated(KEY).any():
        raise SystemExit(f"{path} has repeated (fold, sid, dn) keys; stopping")
    print(f"fold source  {len(W):,} rows, folds "
          f"{[int(x) for x in sorted(W.fold.unique())]}, "
          f"{W.sid.nunique():,} cells, {W.dn.nunique():,} drugs")
    print(f"             {len(models)} predictor columns: {models}")
    return W, models


def attach(W, folder, tol):
    added = []
    files = sorted(Path(X(folder)).glob("*_matched_folds.csv"))
    if not files:
        print(f"  WARNING: no *_matched_folds.csv in {folder}")
    for f in files:
        name = f.name.replace("_matched_folds.csv", "")
        d = pd.read_csv(f)
        need = ("fold", "sanger_id", "drug_name", "y_true", "y_pred")
        for c in need:
            if c not in d.columns:
                raise SystemExit(f"{f} has no {c!r} column; columns are "
                                 f"{list(d.columns)}")
        d = d[list(need)].copy()
        d["sid"] = d.sanger_id.astype(str)
        d["dn"] = d.drug_name.map(norm)
        d = d[["fold", "sid", "dn", "y_true", "y_pred"]]
        if d.duplicated(KEY).any():
            raise SystemExit(f"{f} has repeated (fold, sid, dn) keys; stopping")
        if name in W.columns:
            raise SystemExit(f"{f} would overwrite column {name!r}; rename one")
        m = W[KEY + ["y"]].merge(d, on=KEY, how="inner")
        gap = np.abs(m.y.to_numpy(float) - m.y_true.to_numpy(float))
        bad = int((gap > tol).sum())
        print(f"  {name:<12}{len(d):>9,} rows, {len(m):>9,} matched, "
              f"y disagreements {bad:,}")
        if bad:
            raise SystemExit(f"{f} disagrees with the fold file on y_true for {bad:,} "
                             f"rows; fix the input rather than scoring it")
        W = W.merge(d[KEY + ["y_pred"]].rename(columns={"y_pred": name}),
                    on=KEY, how="left")
        added.append(name)
    return W, added


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", required=True)
    ap.add_argument("--preds", action="append", default=[])
    ap.add_argument("--labels", required=True)
    ap.add_argument("--label-kind", default="final",
                    choices=["final", "q07", "author", "maxconc"],
                    help="which label column family to use (default final)")
    ap.add_argument("--boot", type=int, default=0)
    ap.add_argument("--against", default="DeepFusionCDR")
    ap.add_argument("--with", dest="with_", default="")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--out", default="~/cdr_paper")
    a = ap.parse_args()

    print(f"cls_table_all_predictors v{VERSION}")
    print("score = MINUS the prediction, because 1 = sensitive = low LN_IC50\n")

    W, models = load_fold_source(a.folds)
    added = []
    for folder in a.preds:
        print(f"\nattaching {folder}")
        W, got = attach(W, folder, a.tol)
        added += got
    preds = models + added
    before = len(W)
    W = W.dropna(subset=preds).reset_index(drop=True)
    print(f"\ncomplete rows across all {len(preds)} predictors: {len(W):,} of {before:,}")

    L = pd.read_csv(X(a.labels))
    L["sid"] = L.sanger_id.astype(str)
    L["dn"] = L.drug_name.map(norm)
    print(f"\nlabel file   {len(L):,} rows, {L.sid.nunique():,} cells, "
          f"{L.dn.nunique():,} drugs")

    rows = []
    for fold, tag in FOLDS.items():
        G = W[W.fold == fold]
        if G.empty:
            continue
        lab = f"label_{a.label_kind}_lco_{tag}" if a.label_kind != "author" \
            else "label_author"
        test = f"lco_test_{tag}"
        for c in (lab, test):
            if c not in L.columns:
                raise SystemExit(f"the label file has no {c!r} column")
        Ls = L[[("sid"), "dn", lab, test]].rename(
            columns={lab: "label", test: "is_test"})
        M = G.merge(Ls, on=["sid", "dn"], how="left")
        miss = int(M.label.isna().sum())
        not_test = int((M.is_test.fillna(0) != 1).sum())
        M = M[(M.label.notna()) & (M.is_test == 1)]
        y = M.label.to_numpy(float).astype(int)
        print(f"\nfold {fold:>2}  {len(G):,} prediction rows  "
              f"{miss:,} without a label  {not_test:,} not marked as fold-{tag} test  "
              f"-> {len(M):,} scored, {int(y.sum()):,} sensitive "
              f"({y.mean():.1%})")
        if len(M) == 0:
            raise SystemExit(f"fold {fold} kept no rows; check the label columns and "
                             f"that these really are the same LCO folds")

        oracle = auroc(y, -M.y.to_numpy(float))
        if not np.isfinite(oracle):
            raise SystemExit("the oracle AUROC is undefined; one class is absent")
        if oracle < 0.5:
            raise SystemExit(f"the oracle AUROC is {oracle:.4f}, below chance. The score "
                             f"orientation is wrong: 1 = sensitive should mean a LOW "
                             f"LN_IC50. Stopping rather than reporting a flipped table.")
        rows.append({"fold": fold, "predictor": "ORACLE (measured)",
                     "n": len(M), "pos": int(y.sum()), "no_skill": float(y.mean()),
                     "auroc": oracle, "aupr_sens": aupr(y, -M.y.to_numpy(float))})
        for name in preds:
            s = -M[name].to_numpy(float)
            rows.append({"fold": fold, "predictor": name, "n": len(M),
                         "pos": int(y.sum()), "no_skill": float(y.mean()),
                         "auroc": auroc(y, s), "aupr_sens": aupr(y, s)})

    T = pd.DataFrame(rows)
    M = (T.groupby("predictor")
         .agg(folds=("fold", "size"), no_skill=("no_skill", "mean"),
              auroc=("auroc", "mean"), aupr_sens=("aupr_sens", "mean"))
         .sort_values("auroc", ascending=False))
    M["lift"] = M.aupr_sens / M.no_skill

    print("\n" + "=" * 78)
    print("CLASSIFICATION FROM THE REGRESSION PREDICTIONS, mean over four LCO folds")
    print("=" * 78)
    print(f"{'predictor':<20}{'AUROC':>9}{'AUPR-sens':>12}{'no-skill':>10}{'lift':>8}")
    for name, r in M.iterrows():
        print(f"{name:<20}{r.auroc:>9.4f}{r.aupr_sens:>12.4f}"
              f"{r.no_skill:>10.4f}{r.lift:>8.2f}")

    print("\nper fold, AUROC")
    print(T.pivot(index="predictor", columns="fold", values="auroc")
          .reindex(M.index).round(4).to_string())

    if a.boot and a.against in M.index:
        want = [s.strip() for s in a.with_.split(",") if s.strip()]
        want = [w for w in want if w in M.index]
        if want:
            print("\n" + "=" * 78)
            print(f"PAIRED DIFFERENCES IN AUROC AGAINST {a.against}")
            print("=" * 78)
            for fold, tag in FOLDS.items():
                G = W[W.fold == fold]
                if G.empty:
                    continue
                lab, test = f"label_{a.label_kind}_lco_{tag}", f"lco_test_{tag}"
                Ls = L[["sid", "dn", lab, test]].rename(
                    columns={lab: "label", test: "is_test"})
                Mf = G.merge(Ls, on=["sid", "dn"], how="left")
                Mf = Mf[(Mf.label.notna()) & (Mf.is_test == 1)]
                y = Mf.label.to_numpy(float).astype(int)
                base = -Mf[a.against].to_numpy(float)
                cells = Mf.sid.to_numpy()
                uniq = np.unique(cells)
                idx = {c: np.where(cells == c)[0] for c in uniq}
                rng = np.random.default_rng(a.seed + fold)
                picks = [np.concatenate([idx[c] for c in
                                         rng.choice(uniq, uniq.size, replace=True)])
                         for _ in range(a.boot)]
                for name in want:
                    s = -Mf[name].to_numpy(float)
                    point = auroc(y, s) - auroc(y, base)
                    d = np.array([auroc(y[p], s[p]) - auroc(y[p], base[p])
                                  for p in picks])
                    lo, hi = np.nanpercentile(d, [2.5, 97.5])
                    verdict = "resolved" if (lo > 0 or hi < 0) else "ns"
                    print(f"fold {fold:>2}  {name:>18} - {a.against:<16}"
                          f"{point:+.4f} [{lo:+.4f},{hi:+.4f}]  {verdict}")

    run = start_run("cls-table-all-predictors", config=vars(a), root=a.out)
    T.to_csv(run.dir / "by_fold.csv", index=False)
    M.to_csv(run.dir / "mean_over_folds.csv")
    with open(run.dir / "summary.txt", "w") as fh:
        fh.write(f"Classification scored from the cell-blind regression predictions.\n")
        fh.write(f"cls_table_all_predictors v{VERSION}\n\n")
        fh.write(f"Labels: {a.labels}, column family label_{a.label_kind}_lco_NN, "
                 f"1 = sensitive, q07 cutoff from training cell lines only.\n")
        fh.write("Score = minus the prediction, since sensitive means low LN_IC50.\n")
        fh.write("ORACLE = minus the measured response: the ceiling for this table.\n\n")
        fh.write(M.to_string() + "\n")
    log(run, f"{len(preds)} predictors scored as classifiers")
    finish_run(run, "ok", f"{len(preds)} predictors, 4 LCO folds")
    print(f"\nEverything is in {run.dir}")


if __name__ == "__main__":
    main()
