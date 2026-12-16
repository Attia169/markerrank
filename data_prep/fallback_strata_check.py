#!/usr/bin/env python3
"""
fallback_strata_check.py
========================

One question, answered from one file.

`main_recovery.py` decides whether two held-out cells share a
tissue by comparing a rounded TissueMean value:

    strata = np.round(g["TissueMean"].to_numpy(float), 6)

TissueMean is a per-drug, within-tissue mean, and where a tissue carries too
few training cells it falls back to that drug's mean instead. Every cell that
falls back therefore carries the SAME value inside a (drug, fold) group, even
when those cells come from several different tissues. The panel script cannot
tell them apart, so it treats them as one tissue.

This script measures how much of the panel's within-tissue pairing rests on
that bucket. It needs no tissue annotation: a fallback cell is exactly one
whose TissueMean equals its DrugMean, and both columns are in the prediction
file.

What it reports, per (drug, fold) and in total:

  * cells in the group, and how many are fallback cells
  * same-stratum cell pairs, which is what the panel calls within-tissue
  * how many of those pairs come from the fallback bucket
  * the share, which is the number that would have to be declared

It reads only, validates before writing, and overwrites nothing.

Usage
-----
    python3 fallback_strata_check.py --pred <prediction file> --out-dir <dir>

    --decimals 6    match the panel script's rounding
    --show 15       how many worst groups to print
"""

import argparse
import os
import sys
from datetime import date

import numpy as np
import pandas as pd


def read_any(path):
    low = path.lower()
    if low.endswith((".tsv", ".tsv.gz", ".txt", ".txt.gz")):
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)


def need(df, names, what, path):
    for n in names:
        if n in df.columns:
            return n
    print(f"\n  could not find the {what} column in {path}")
    print(f"  columns present: {list(df.columns)}")
    print(f"  tried: {names}\n")
    sys.exit(2)


def pairs(n):
    return n * (n - 1) // 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--decimals", type=int, default=6)
    ap.add_argument("--show", type=int, default=15)
    a = ap.parse_args()

    stamp = date.today().isoformat()
    out_csv = os.path.join(a.out_dir, f"fallback_per_group_{stamp}.csv")
    out_txt = os.path.join(a.out_dir, f"fallback_summary_{stamp}.txt")
    for p in (out_csv, out_txt):
        if os.path.exists(p):
            print(f"\n  {p} already exists. Nothing written.")
            print("  Pass a different --out-dir.\n")
            sys.exit(3)

    df = read_any(a.pred)
    fcol = need(df, ["fold", "FOLD"], "fold", a.pred)
    dcol = need(df, ["drug", "DRUG_ID", "drug_id"], "drug", a.pred)
    ccol = need(df, ["sid", "SANGER_MODEL_ID", "cell"], "cell", a.pred)
    tm = need(df, ["TissueMean"], "TissueMean", a.pred)
    dm = need(df, ["DrugMean"], "DrugMean", a.pred)

    print(f"[pred] {a.pred}")
    print(f"       rows {len(df):,}, fold '{fcol}', drug '{dcol}', "
          f"cell '{ccol}'")

    w = df[[fcol, dcol, ccol, tm, dm]].dropna(subset=[tm, dm]).copy()
    if w.empty:
        print("\n  No row carries both TissueMean and DrugMean. Nothing "
              "written.\n")
        sys.exit(4)

    w["_s"] = np.round(w[tm].to_numpy(float), a.decimals)
    w["_d"] = np.round(w[dm].to_numpy(float), a.decimals)
    w["_fb"] = w["_s"] == w["_d"]

    rows = []
    for (drug, fold), g in w.groupby([dcol, fcol], sort=True):
        g = g.drop_duplicates(subset=[ccol])
        n_cells = len(g)
        n_fb = int(g["_fb"].sum())
        same = 0
        for _, gs in g.groupby("_s"):
            same += pairs(len(gs))
        fb_pairs = pairs(n_fb)
        rows.append({"drug": drug, "fold": fold, "n_cells": n_cells,
                     "n_fallback_cells": n_fb,
                     "n_distinct_strata": g["_s"].nunique(),
                     "same_stratum_pairs": same,
                     "fallback_pairs": fb_pairs,
                     "fallback_share": (fb_pairs / same) if same else 0.0})

    per = pd.DataFrame(rows)
    if per.empty:
        print("\n  No (drug, fold) group could be formed. Nothing written.\n")
        sys.exit(4)

    tot_same = int(per["same_stratum_pairs"].sum())
    tot_fb = int(per["fallback_pairs"].sum())
    share = (tot_fb / tot_same) if tot_same else 0.0
    groups_with_fb = int((per["n_fallback_cells"] >= 2).sum())

    L = [f"fallback_strata_check, {stamp}",
         f"pred: {os.path.abspath(a.pred)}",
         f"rounding: {a.decimals} decimals, matching the panel script",
         f"a fallback cell is one whose TissueMean equals its DrugMean", "",
         f"(drug, fold) groups                      : {len(per)}",
         f"groups with two or more fallback cells   : {groups_with_fb}",
         f"same-stratum cell pairs in all           : {tot_same:,}",
         f"of those, pairs inside the fallback bucket: {tot_fb:,}",
         f"share of within-tissue pairing affected  : {share:.2%}",
         f"median fallback cells per group          : "
         f"{per['n_fallback_cells'].median():.0f}",
         f"largest fallback bucket in any group     : "
         f"{int(per['n_fallback_cells'].max())}", ""]

    if tot_fb == 0:
        L.append("RESULT: no cell falls back to the drug mean, so no stratum "
                 "mixes tissues by that route. The within-tissue pairing is "
                 "exact.")
    else:
        L.append("RESULT: part of what the panel calls within-tissue pairing "
                 "comes from cells whose tissue was too thin to have its own "
                 "mean. Those cells share one value and the panel reads them "
                 "as one tissue. The share above is what has to be declared, "
                 "or removed by stratifying on a tissue label instead of on "
                 "the predictor value.")
        L.append("")
        L.append(f"worst groups by fallback share (showing up to {a.show}):")
        for _, r in (per.sort_values(["fallback_pairs", "fallback_share"],
                                     ascending=False)
                     .head(a.show).iterrows()):
            L.append(f"  drug {r['drug']} fold {r['fold']}: "
                     f"{int(r['n_fallback_cells'])} of "
                     f"{int(r['n_cells'])} cells fall back, "
                     f"{int(r['fallback_pairs'])} of "
                     f"{int(r['same_stratum_pairs'])} same-stratum pairs "
                     f"({r['fallback_share']:.0%})")

    text = "\n".join(L) + "\n"
    per.to_csv(out_csv, index=False)
    with open(out_txt, "w") as f:
        f.write(text)
    print()
    print(text)
    print(f"[wrote]  {out_csv}")
    print(f"[wrote]  {out_txt}")


if __name__ == "__main__":
    main()
