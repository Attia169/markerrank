#!/usr/bin/env python3
"""
pairsplit_overlap.py -- can a pair-split table be built at all?

Each model under the published random pair split drew its own test set. DeepTTA used
test_size 0.2 with seed 42 on its table; GraphCDR masked a dense cell x drug matrix; the
baselines and CDR-Lite split their own tables. A row-matched comparison needs the SAME
measurements, so the question is how much those test sets overlap.

Two independent 20% holdouts share about 4% of pairs, and four share about 0.2%. If that
is what we have, a pair-split table is not worth building and the honest move is to say
so. If the splits coincide because they share a seed and a row order, the intersection is
nearly the whole test set and the table is straightforward.

    python pairsplit_overlap.py \\
      --pred DeepTTA=~/MSY_Share/Table1/GDSC2/DeepTTA/results/run_20260928_200136/predictions_test.csv \\
      --pred GraphCDR=~/cdr_paper/runs/R039_2026-10-08_graphcdr-exclude-collisions/predictions/GraphCDR_pairsplit_clean.csv

Give --pred once per model, as name=path. Column names are detected; the key is always
(drug_id, sanger_id).

It also checks that the two files agree on the RESPONSE for the pairs they share, which
is the same row-identity check the cell-blind table makes. Shared pairs that disagree are
reported separately, because they are not the same measurement.

Read-only. Writes nothing.
"""

from __future__ import annotations

import argparse
import itertools
import os

import numpy as np
import pandas as pd

X = os.path.expanduser
TRUTH = ("y_true", "ln_ic50", "y", "actual_ic50", "observed", "true")
PRED = ("y_pred", "ln_ic50_pred", "pred", "prediction", "predicted_ic50")


def pick(cols, hints, exclude=()):
    low = {str(c).strip().lower(): c for c in cols}
    for h in hints:
        if h in low and low[h] not in exclude:
            return low[h]
    for h in hints:
        for lc, c in low.items():
            if h in lc and c not in exclude:
                return c
    return None


def load(name, path):
    d = pd.read_csv(X(path))
    dcol = pick(d.columns, ("drug_id",))
    ccol = pick(d.columns, ("sanger_id", "model_id", "cosmic_id"))
    tcol = pick(d.columns, TRUTH)
    pcol = pick(d.columns, PRED, exclude=(tcol,))
    missing = [n for n, c in (("drug_id", dcol), ("cell", ccol),
                              ("response", tcol), ("prediction", pcol)) if not c]
    if missing:
        raise SystemExit(f"{name}: could not find {missing} in {list(d.columns)}")
    out = pd.DataFrame({
        "drug_id": d[dcol].astype(str),
        "sanger_id": d[ccol].astype(str),
        "y_true": d[tcol].astype(float),
        "y_pred": d[pcol].astype(float)})
    dup = int(out.duplicated(["drug_id", "sanger_id"]).sum())
    print(f"{name:<12}{len(out):>9,} rows   {out.drug_id.nunique():>4} drugs   "
          f"{out.sanger_id.nunique():>4} cells   duplicate keys {dup}"
          f"   response {tcol!r} prediction {pcol!r}")
    if dup:
        print(f"             WARNING: {dup:,} repeated (drug_id, sanger_id) keys; a "
              f"join on this file would multiply rows")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", action="append", required=True,
                    help="name=path, given once per model")
    ap.add_argument("--tol", type=float, default=1e-6)
    a = ap.parse_args()

    tables = {}
    print("files")
    print("-" * 100)
    for spec in a.pred:
        if "=" not in spec:
            raise SystemExit(f"--pred needs name=path, got {spec!r}")
        name, path = spec.split("=", 1)
        tables[name] = load(name, path)

    keys = {n: set(zip(d.drug_id, d.sanger_id)) for n, d in tables.items()}
    names = list(tables)

    print("\npairwise overlap of test sets")
    print("-" * 100)
    print(f"{'pair':<28}{'shared':>10}{'of smaller':>12}"
          f"{'response disagrees':>22}{'largest gap':>14}")
    for x, y in itertools.combinations(names, 2):
        shared = keys[x] & keys[y]
        frac = len(shared) / max(1, min(len(keys[x]), len(keys[y])))
        if shared:
            A = tables[x].set_index(["drug_id", "sanger_id"]).y_true
            B = tables[y].set_index(["drug_id", "sanger_id"]).y_true
            idx = pd.MultiIndex.from_tuples(sorted(shared))
            d = (A.reindex(idx) - B.reindex(idx)).abs()
            bad, gap = int((d > a.tol).sum()), float(d.max())
        else:
            bad, gap = 0, float("nan")
        print(f"{x + ' / ' + y:<28}{len(shared):>10,}{frac:>11.1%}"
              f"{bad:>22,}{gap:>14.2e}")

    inter = set.intersection(*keys.values()) if keys else set()
    print(f"\nintersection of all {len(names)} test sets: {len(inter):,} pairs")
    if inter:
        cells = len({c for _, c in inter})
        drugs = len({d for d, _ in inter})
        print(f"  {drugs:,} drugs, {cells:,} cell lines")

    print("\nreading the result")
    print("-" * 100)
    if len(inter) >= 5000:
        print("  Enough shared rows for a row-matched pair-split table. Build it on the")
        print("  intersection and state the row count in the caption.")
    elif len(inter) >= 1000:
        print("  Thin but usable. Intervals will be noticeably wider than the")
        print("  cell-blind table's, and that has to be said rather than hidden.")
    else:
        print("  Too few shared rows for a row-matched comparison. The models were not")
        print("  tested on the same measurements, and the honest report is each model")
        print("  against its own published value, with no cross-model claim. Do not")
        print("  build a table that implies otherwise.")


if __name__ == "__main__":
    main()
