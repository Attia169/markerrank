#!/usr/bin/env python3
"""
r6_lto_classification.py
========================

R6: the tissue-disjoint classification arm. The eighth cell of the grid of two
tasks by four protocols, and the only one still empty.

This is a scoring job, not a training run. The tissue-disjoint predictions
already exist, one file per fold. The method is the one Table IV uses: negate
the prediction, because a sensitive pair carries a low LN_IC50, and threshold
the measured response at each compound's own seventh percentile.

One methodological difference from Table IV, and it is declared in the paper
rather than buried here. For the cell-line-disjoint arm the labels came ready
made from the released label file, so no cut of ours entered it. The released
file has no tissue-disjoint column, so for this arm the cut is ours: per
compound, computed from the training cell lines of each fold, which is the same
rule applied the same way.

Two safeguards, both because of defects already on record in this project.

  * The header of these prediction files is known to be swapped in this
    pipeline family, with 'cell_line' holding the drug index. The script
    decides which column is which by comparing distinct counts against the
    fold file, and prints what it decided. It never trusts the names.
  * The measured response in the prediction file is checked against the fold
    file row by row. Any disagreement stops the run, because a silent join
    error would produce plausible numbers from the wrong pairs.

Reads only. Writes one CSV and one summary under dated names, and overwrites
nothing.

Usage
-----
    python3 r6_lto_classification.py \
        --folds <lto_frozen_folds.csv> \
        --pred-dir <.../13_lto> \
        --out-dir <somewhere new>

    --q 0.07        the per-compound quantile, as in the GDSC2 arm
    --min-pos 3     a compound needs this many positives in a fold to be scored
    --tol 1e-6      tolerance on the response agreement check
"""

import argparse
import glob
import os
import re
import sys
from datetime import date

import numpy as np
import pandas as pd

try:
    from sklearn.metrics import roc_auc_score, average_precision_score
except Exception as e:                                   # pragma: no cover
    sys.exit(f"scikit-learn is needed for the two areas: {e}")


def read_any(path):
    if path.lower().endswith((".tsv", ".tsv.gz", ".txt")):
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)


def pick(cols, *names):
    for n in names:
        if n in cols:
            return n
    return None


def decide_axes(pred, n_drugs_expected, n_cells_expected, a, b):
    """Return (drug_col, cell_col) by distinct count, not by name."""
    da, db = pred[a].nunique(), pred[b].nunique()
    # the drug axis is the one whose distinct count sits closer to the
    # number of compounds in the fold source
    pick_a_as_drug = abs(da - n_drugs_expected) + abs(db - n_cells_expected)
    pick_b_as_drug = abs(db - n_drugs_expected) + abs(da - n_cells_expected)
    if pick_a_as_drug <= pick_b_as_drug:
        return a, b, da, db, (a != "drug")
    return b, a, db, da, (b != "drug")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", required=True)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--q", type=float, default=0.07)
    ap.add_argument("--min-pos", type=int, default=3)
    ap.add_argument("--tol", type=float, default=1e-6)
    a = ap.parse_args()

    stamp = date.today().isoformat()
    out_csv = os.path.join(a.out_dir, f"r6_lto_classification_{stamp}.csv")
    out_txt = os.path.join(a.out_dir, f"r6_lto_classification_{stamp}.txt")
    for p in (out_csv, out_txt):
        if os.path.exists(p):
            print(f"\n  {p} exists. Nothing written. Use a different "
                  f"--out-dir.\n")
            sys.exit(3)

    F = read_any(a.folds)
    fcol = pick(F.columns, "fold", "FOLD")
    ycol = pick(F.columns, "y", "y_true", "actual", "ln_ic50")
    dcol = pick(F.columns, "drug", "drug_id", "DRUG_ID")
    ccol = pick(F.columns, "cell", "cell_line", "sid")
    for nm, c in (("fold", fcol), ("y", ycol), ("drug", dcol), ("cell", ccol)):
        if c is None:
            print(f"\n  no {nm} column in {a.folds}")
            print(f"  columns: {list(F.columns)}\n")
            sys.exit(2)

    folds = sorted(F[fcol].unique())
    print(f"[folds] {a.folds}")
    print(f"        {len(F):,} rows, folds {list(folds)}, "
          f"{F[dcol].nunique()} drugs, {F[ccol].nunique()} cells")

    files = sorted(p for p in glob.glob(
        os.path.join(a.pred_dir, "*", "test_predictions.csv"))
        if "_check" not in p)
    if not files:
        print(f"\n  no */test_predictions.csv under {a.pred_dir}\n")
        sys.exit(2)
    print(f"[pred ] {len(files)} prediction files")

    rows, skipped = [], []
    for path in files:
        seed = os.path.basename(os.path.dirname(path))
        m = re.search(r"(\d+)$", seed)
        if not m:
            print(f"  {seed}: cannot read a fold number from the folder name")
            sys.exit(2)
        f = int(m.group(1))
        if f not in set(int(x) for x in folds):
            print(f"  {seed}: fold {f} is not in the fold file")
            sys.exit(2)

        P = read_any(path)
        pa = pick(P.columns, "cell_line")
        pb = pick(P.columns, "drug")
        py = pick(P.columns, "actual_IC50", "actual", "y")
        pp = pick(P.columns, "predicted_IC50", "predicted", "pred")
        if None in (pa, pb, py, pp):
            print(f"\n  {path}: expected cell_line, drug, actual_IC50, "
                  f"predicted_IC50; found {list(P.columns)}\n")
            sys.exit(2)

        te = F[F[fcol].astype(int) == f]
        pd_col, pc_col, nd, nc, swapped = decide_axes(
            P, te[dcol].nunique(), te[ccol].nunique(), pa, pb)
        print(f"  {seed}: fold {f}, {len(P):,} rows, drug axis is "
              f"'{pd_col}' ({nd} distinct), cell axis '{pc_col}' "
              f"({nc} distinct)"
              + ("   [header swapped, as recorded]" if swapped else ""))

        # join to the fold source and verify the response agrees
        P2 = P.rename(columns={pd_col: "_d", pc_col: "_c",
                               py: "_y", pp: "_p"})[["_d", "_c", "_y", "_p"]]
        key = te[[dcol, ccol, ycol]].rename(
            columns={dcol: "_d", ccol: "_c", ycol: "_yf"})
        J = P2.merge(key, on=["_d", "_c"], how="inner")
        if len(J) == 0:
            print(f"\n  {seed}: nothing joined. The index spaces differ.\n")
            sys.exit(4)
        bad = int((np.abs(J["_y"] - J["_yf"]) > a.tol).sum())
        print(f"         {len(J):,} of {len(P):,} rows matched, "
              f"response disagreements {bad}")
        if bad:
            print(f"\n  {seed}: the measured response disagrees on {bad} rows. "
                  f"Stopping rather than scoring a wrong join.\n")
            sys.exit(4)

        # per-compound cut from THIS fold's training rows only
        tr = F[F[fcol].astype(int) != f]
        thr = tr.groupby(dcol)[ycol].quantile(a.q)

        J["_thr"] = J["_d"].map(thr)
        n_nothr = int(J["_thr"].isna().sum())
        J = J.dropna(subset=["_thr"])
        J["_lab"] = (J["_y"] <= J["_thr"]).astype(int)
        J["_score"] = -J["_p"].to_numpy(float)

        npos = int(J["_lab"].sum())
        if npos < a.min_pos or npos == len(J):
            skipped.append((seed, f, npos, len(J)))
            print(f"         skipped: {npos} positives of {len(J)}")
            continue

        auroc = roc_auc_score(J["_lab"], J["_score"])
        aupr = average_precision_score(J["_lab"], J["_score"])
        noskill = npos / len(J)
        rows.append({"fold": f, "seed_folder": seed, "rows": len(J),
                     "positives": npos, "no_skill": noskill,
                     "AUROC": auroc, "AUPR_sensitive": aupr,
                     "lift": aupr / noskill if noskill else np.nan,
                     "compounds_without_threshold_rows": n_nothr})

    if not rows:
        print("\n  no fold could be scored. Nothing written.\n")
        sys.exit(4)

    R = pd.DataFrame(rows).sort_values("fold")
    L = [f"R6, tissue-disjoint classification, {stamp}",
         f"folds file : {os.path.abspath(a.folds)}",
         f"predictions: {os.path.abspath(a.pred_dir)}",
         f"cut        : per-compound quantile {a.q}, from each fold's "
         f"training cell lines only",
         f"score      : the negated prediction, since sensitive means a low "
         f"LN_IC50", "",
         "per fold", "--------"]
    for _, r in R.iterrows():
        L.append(f"  fold {int(r['fold']):>3}  rows {int(r['rows']):>7,}  "
                 f"positives {int(r['positives']):>6,}  "
                 f"no-skill {r['no_skill']:.4f}  "
                 f"AUROC {r['AUROC']:.4f}  "
                 f"AUPR {r['AUPR_sensitive']:.4f}  "
                 f"lift {r['lift']:.3f}")
    L += ["", "mean over folds", "---------------",
          f"  AUROC {R['AUROC'].mean():.4f}   "
          f"AUPR {R['AUPR_sensitive'].mean():.4f}   "
          f"no-skill {R['no_skill'].mean():.4f}   "
          f"lift {R['lift'].mean():.3f}",
          f"  range AUROC {R['AUROC'].min():.4f} to {R['AUROC'].max():.4f}"]
    if skipped:
        L += ["", "folds skipped for too few positives:"]
        for seed, f, npos, n in skipped:
            L.append(f"  {seed} (fold {f}): {npos} positives of {n}")
    L += ["",
          "Note for the paper: the cut in this arm is ours, not the released "
          "one. The claim that no threshold of ours enters the classification "
          "task holds of Table IV and of the trained ladder, and must not be "
          "stated of this arm."]

    text = "\n".join(L) + "\n"
    R.to_csv(out_csv, index=False)
    with open(out_txt, "w") as fh:
        fh.write(text)
    print()
    print(text)
    print(f"[wrote]  {out_csv}")
    print(f"[wrote]  {out_txt}")


if __name__ == "__main__":
    main()
