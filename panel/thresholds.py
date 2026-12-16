#!/usr/bin/env python3
"""
threshold_sensitivity.py
========================

Section 5 of the locked methodology requires the classification table to be
repeated under four definitions of the sensitive boundary, with the paper
reporting whether the RANKING of predictors is stable across them. Table IV
carries the first of the four, the released thresholds. This script adds the
two that need no new data:

  * per-drug median        the lowest half of a compound's cell lines
  * waterfall              the elbow of the sorted response curve

and, as a bridge to Table IV, the q07 rule that reproduces the released
convention most closely (mean kappa 0.62 on the 54 compounds whose thresholds
were recovered).

Every cut is computed PER FOLD FROM TRAINING CELL LINES ONLY, so no threshold
sees the test partition. Scores are the negated prediction, since a sensitive
pair carries a low LN_IC50. The reported quantity is not any single AUROC: it
is whether the ordering of predictors survives the change of cut.

THE WATERFALL DEFINITION USED HERE, stated so it can be checked against
`calibrate_thresholds.py`, which measured this rule earlier in the project:
sort a compound's training responses ascending, draw the chord from the first
point to the last, and take the cut at the response value whose vertical
distance below that chord is greatest. If the project's own implementation
differs, replace `waterfall_cut` and rerun; nothing else in this script
depends on it.

It reads only, writes two dated files, and overwrites nothing. It imports the
row loaders from `ceiling_table.py`, so the rows are identical to the ones
Table III and Table IV are scored on, by construction rather than by
coincidence. Run it from the directory holding `ceiling_table.py`.

Usage
-----
    python3 threshold_sensitivity.py \
        --folds <cdrlite_phaseA_predictions.csv.gz> \
        --preds <R035 predictions dir> --preds <R038 predictions dir> \
        --out-dir <somewhere new>
"""

import argparse
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

try:
    from ceiling_table import load_fold_source, attach
except Exception as e:                                    # pragma: no cover
    sys.exit(f"cannot import from ceiling_table.py: {e}\n"
             f"run this from the same directory as ceiling_table.py")

try:
    from sklearn.metrics import roc_auc_score, average_precision_score
except Exception as e:                                    # pragma: no cover
    sys.exit(f"scikit-learn is needed for the two areas: {e}")


def quantile_cut(y, q):
    return float(np.quantile(y, q))


def waterfall_cut(y):
    """The elbow of the sorted response curve. See the note in the docstring."""
    s = np.sort(np.asarray(y, dtype=float))
    n = len(s)
    if n < 3:
        return float(s[0]) if n else np.nan
    x = np.arange(n, dtype=float)
    # chord from first to last point of the sorted curve
    slope = (s[-1] - s[0]) / (x[-1] - x[0])
    chord = s[0] + slope * x
    gap = chord - s            # positive where the curve dips below the chord
    k = int(np.argmax(gap))
    if gap[k] <= 0:
        return float(np.median(s))      # no dip: degenerate, fall back
    return float(s[k])


RULES = {
    "q07": lambda y: quantile_cut(y, 0.07),
    "median": lambda y: quantile_cut(y, 0.50),
    "waterfall": waterfall_cut,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", required=True)
    ap.add_argument("--preds", action="append", default=[])
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--min-pos", type=int, default=20)
    ap.add_argument("--tol", type=float, default=1e-6)
    a = ap.parse_args()

    stamp = date.today().isoformat()
    out_csv = os.path.join(a.out_dir, f"threshold_sensitivity_{stamp}.csv")
    out_txt = os.path.join(a.out_dir, f"threshold_sensitivity_{stamp}.txt")
    for p in (out_csv, out_txt):
        if os.path.exists(p):
            print(f"\n  {p} exists. Nothing written. Use a different "
                  f"--out-dir.\n")
            sys.exit(3)

    W, preds = load_fold_source(a.folds)
    for folder in a.preds:
        W, got = attach(W, folder, a.tol)
        preds = preds + got
    print(f"[rows ] {len(W):,} rows, {len(preds)} predictors")
    print(f"[preds] {', '.join(preds)}")

    # the loader keys rows on (fold, sid, dn); dn is the compound
    fcol = "fold" if "fold" in W.columns else None
    dcol = "dn" if "dn" in W.columns else None
    ycol = "y" if "y" in W.columns else None
    if None in (fcol, dcol, ycol):
        print(f"\n  expected fold, drug and y columns; found "
              f"{list(W.columns)[:12]}\n")
        sys.exit(2)

    rows = []
    for rule_name, rule in RULES.items():
        for f, te in W.groupby(fcol):
            tr = W[W[fcol] != f]
            cuts = tr.groupby(dcol)[ycol].apply(lambda v: rule(v.to_numpy()))
            thr = te[dcol].map(cuts)
            keep = thr.notna()
            y = te.loc[keep, ycol].to_numpy(float)
            lab = (y <= thr[keep].to_numpy(float)).astype(int)
            npos = int(lab.sum())
            if npos < a.min_pos or npos == len(lab):
                print(f"  {rule_name} fold {f}: {npos} positives, skipped")
                continue
            noskill = npos / len(lab)
            for p in preds:
                score = -te.loc[keep, p].to_numpy(float)
                ok = np.isfinite(score)
                if ok.sum() < len(score):
                    pass
                try:
                    auroc = roc_auc_score(lab[ok], score[ok])
                    aupr = average_precision_score(lab[ok], score[ok])
                except Exception:
                    continue
                rows.append({"rule": rule_name, "fold": f, "predictor": p,
                             "rows": int(ok.sum()), "positives": npos,
                             "no_skill": noskill, "AUROC": auroc,
                             "AUPR_sensitive": aupr,
                             "lift": aupr / noskill if noskill else np.nan})

    if not rows:
        print("\n  nothing scored. Nothing written.\n")
        sys.exit(4)

    R = pd.DataFrame(rows)
    R.to_csv(out_csv, index=False)

    # mean over folds, per rule and predictor
    M = (R.groupby(["rule", "predictor"])[["AUROC", "AUPR_sensitive", "lift"]]
         .mean().reset_index())
    piv = M.pivot(index="predictor", columns="rule", values="AUROC")
    order = {r: piv[r].rank(ascending=False) for r in piv.columns}
    RK = pd.DataFrame(order)

    L = [f"threshold sensitivity, {stamp}",
         f"folds : {os.path.abspath(a.folds)}",
         "cuts  : computed per fold from training cell lines only",
         "score : the negated prediction",
         "claim : whether the ranking of predictors survives the cut", "",
         "mean AUROC over folds", "---------------------",
         piv.round(4).to_string(), "",
         "rank under each rule (1 is best)", "--------------------------------",
         RK.round(1).to_string(), ""]

    # the comparison that carries the paper
    if {"TissueMean", "DeepFusionCDR"} <= set(piv.index):
        L.append("the comparison that carries the paper")
        L.append("-------------------------------------")
        for r in piv.columns:
            tm, dfc = piv.loc["TissueMean", r], piv.loc["DeepFusionCDR", r]
            verdict = "TissueMean above" if tm > dfc else "DeepFusionCDR above"
            L.append(f"  {r:<10} TissueMean {tm:.4f}  "
                     f"DeepFusionCDR {dfc:.4f}  -> {verdict}")
        L.append("")

    # stability: Spearman between rank vectors
    L.append("rank agreement between rules (Spearman)")
    L.append("---------------------------------------")
    cols = list(piv.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            rho = piv[cols[i]].rank().corr(piv[cols[j]].rank(),
                                           method="spearman")
            L.append(f"  {cols[i]} against {cols[j]}: {rho:.3f}")
    L.append("")
    L.append("Read this as a stability statement, not as a set of new "
             "headline numbers. The released-threshold arm is Table IV; these "
             "are the alternative cuts the methodology fixed in advance.")

    text = "\n".join(L) + "\n"
    with open(out_txt, "w") as fh:
        fh.write(text)
    print()
    print(text)
    print(f"[wrote]  {out_csv}")
    print(f"[wrote]  {out_txt}")


if __name__ == "__main__":
    main()
