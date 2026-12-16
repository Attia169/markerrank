#!/usr/bin/env python3
"""
CTRPv2 classification on the cell-blind held-out rows.

Labelling rule, fixed 14 October 2026 (FOUR-DECISIONS-LOCKED-2026-10-14,
Decision 2) and not altered here:

    per-drug q07. The lowest 7 per cent of a drug's cell lines are
    labelled sensitive, computed per fold from TRAINING cell lines only.

Scoring follows Table II exactly: every predictor is scored by negating
its regression prediction, because a sensitive pair carries a low
response; the measured response is passed through the same cut to give an
oracle; the no-skill rate and the lift are printed beside every
precision-recall figure. Nothing is trained here.

Inputs, all read, none written:
    ~/ctrp_work/02_built/ctrp_response_long.csv
    ~/ctrp_work/02_built/cellblind_folds.json
    ~/ctrp_work/04_runs/R-CTRP-learners_2026-10-12_1133/predictions/

Output goes to a new dated run folder under ~/cdr_paper/runs/ and
overwrites nothing.
"""

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

# ----------------------------------------------------------------- paths
import os
HOME = Path(os.environ.get("MARKERRANK_HOME", str(Path.home())))
RESP = HOME / "ctrp_work" / "02_built" / "ctrp_response_long.csv"
FOLDS = HOME / "ctrp_work" / "02_built" / "cellblind_folds.json"
PREDS = HOME / "ctrp_work" / "04_runs" / "R-CTRP-learners_2026-10-12_1133" / "predictions"
OUTDIR = HOME / "cdr_paper" / "runs" / f"R-CTRP-cls_{date.today().isoformat()}"

# ------------------------------------------------------------- settings
Q = 0.07             # the fixed per-drug cut
MIN_TRAIN_CELLS = 20  # a compound needs this many training cells to carry a cut
SEED = 12345
RATIOS = [None, 1, 5, 10]   # None is the full set, then 1:1, 1:5, 1:10

PREDICTORS = ["GlobalMean", "DrugMean", "TissueMean", "Additive",
              "ridge", "elasticnet", "linsvr", "mlp", "rbfsvr", "rf", "gb"]


def main():
    for p in (RESP, FOLDS, PREDS):
        if not p.exists():
            sys.exit(f"missing input: {p}")

    resp = pd.read_csv(RESP, usecols=["ModelID", "CompoundID", "log2_ic50"])
    folds = json.loads(FOLDS.read_text())["folds"]
    print(f"response table {len(resp):,} rows, {len(folds)} folds")

    records = []
    dropped_report = []

    for name in sorted(folds):
        fold_file = PREDS / f"{name}_predictions.csv.gz"
        if not fold_file.exists():
            print(f"  {name}: no prediction file, skipped")
            continue

        test_cells = set(folds[name]["test_cells"])
        train = resp[~resp["ModelID"].isin(test_cells)]

        counts = train.groupby("CompoundID")["log2_ic50"].size()
        keep = set(counts[counts >= MIN_TRAIN_CELLS].index)
        cut = train[train["CompoundID"].isin(keep)].groupby(
            "CompoundID")["log2_ic50"].quantile(Q)

        pred = pd.read_csv(fold_file)
        before = len(pred)
        pred = pred[pred["CompoundID"].isin(keep)].copy()
        dropped_report.append((name, before, len(pred),
                               len(counts) - len(keep)))

        pred["cut"] = pred["CompoundID"].map(cut)
        pred["y"] = (pred["log2_ic50"] <= pred["cut"]).astype(int)

        n_pos = int(pred["y"].sum())
        print(f"  {name}: {len(pred):,} test rows, {n_pos:,} sensitive "
              f"({n_pos / max(len(pred), 1):.4f})")
        if n_pos < 10:
            print(f"  {name}: too few positives, skipped")
            continue

        rng = np.random.default_rng(SEED + int(name.replace("fold", "")))

        for ratio in RATIOS:
            if ratio is None:
                sub = pred
                label = "all"
            else:
                pos = pred.index[pred["y"] == 1]
                neg = pred.index[pred["y"] == 0]
                want = min(ratio * len(pos), len(neg))
                take = rng.choice(neg, size=want, replace=False)
                sub = pred.loc[list(pos) + list(take)]
                label = f"1to{ratio}"

            y = sub["y"].to_numpy()
            no_skill = y.mean()

            # the oracle: the measured response through the same cut
            rows = [("Oracle, measured response", -sub["log2_ic50"].to_numpy())]
            for col in PREDICTORS:
                if col in sub.columns:
                    rows.append((col, -sub[col].to_numpy()))

            for who, score in rows:
                if np.unique(y).size < 2:
                    continue
                auroc = roc_auc_score(y, score)
                aupr = average_precision_score(y, score)
                records.append(dict(fold=name, ratio=label, predictor=who,
                                    n_rows=len(y), n_sensitive=int(y.sum()),
                                    no_skill=no_skill, auroc=auroc,
                                    aupr=aupr, lift=aupr / no_skill))

    if not records:
        sys.exit("nothing scored")

    df = pd.DataFrame.from_records(records)
    OUTDIR.mkdir(parents=True, exist_ok=False)
    df.to_csv(OUTDIR / "metrics_by_fold.csv", index=False)

    summary = (df.groupby(["ratio", "predictor"])
                 .agg(auroc=("auroc", "mean"), auroc_sd=("auroc", "std"),
                      aupr=("aupr", "mean"), aupr_sd=("aupr", "std"),
                      lift=("lift", "mean"), no_skill=("no_skill", "mean"),
                      folds=("fold", "nunique"))
                 .reset_index()
                 .sort_values(["ratio", "auroc"], ascending=[True, False]))
    summary.to_csv(OUTDIR / "summary.csv", index=False)

    with open(OUTDIR / "summary.txt", "w") as fh:
        fh.write("CTRPv2 classification, cell-blind held-out rows\n")
        fh.write(f"labelling rule: per-drug q{int(Q * 100):02d}, "
                 "training cell lines only, fixed 14 October 2026\n")
        fh.write(f"minimum training cells per compound: {MIN_TRAIN_CELLS}\n")
        fh.write(f"negative subsampling seed: {SEED} plus fold number\n")
        fh.write("scores are negated regression predictions; "
                 "nothing is trained here\n\n")
        for name, before, after, dropped in dropped_report:
            fh.write(f"{name}: {before:,} test rows, {after:,} kept, "
                     f"{dropped} compounds dropped for too few training cells\n")
        fh.write("\n")
        fh.write(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        fh.write("\n")

    print()
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print()
    print("written to", OUTDIR)


if __name__ == "__main__":
    main()
