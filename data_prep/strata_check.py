#!/usr/bin/env python3
"""
strata_check.py   v2
====================

Verifies the one assumption the panel makes and never prints.

`main_recovery.py` forms its within-tissue strata as

    strata = np.round(g["TissueMean"].to_numpy(float), 6)

so a stratum is a rounded predictor value, not a tissue label. That is exact
only if, inside one compound AND one fold, every tissue carries a distinct
TissueMean value. Two tissues sharing a value to six decimals would be pooled
silently, and the phrase "within tissue" in the paper would be slightly wrong.

v2 fixes a defect in v1. TissueMean is fitted per fold, from that fold's
training cells, so one tissue holds a different value in each fold. v1 grouped
by compound alone, mixed the folds, and reported spurious splits and
collisions. The grouping unit here is (compound, fold), matching the script
being checked.

It reads only. It validates before it writes. Output is two files under names
carrying today's date, and it overwrites nothing.

Usage
-----
    python3 strata_check.py --pred <prediction file> --tissue <annotation file>

Both may be .csv, .tsv or .csv.gz. The cell column is chosen by which candidate
actually joins, not by name order. If a column cannot be resolved the script
prints what it found and stops without guessing.

    --drug-col / --cell-col / --tm-col / --fold-col   override on --pred
    --tcell-col / --tissue-col                        override on --tissue
    --decimals 6        match the panel script's rounding
    --show 15           how many example collisions to print
    --out-dir .         where the two outputs land
"""

import argparse
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

DRUG_CANDIDATES = ["DRUG_ID", "drug_id", "DRUG_NAME", "drug_name", "drug",
                   "DRUG", "compound", "COMPOUND", "cpd", "cpd_name"]
FOLD_CANDIDATES = ["fold", "FOLD", "Fold", "fold_id", "split", "seed"]
CELL_CANDIDATES = ["sid", "SANGER_MODEL_ID", "sanger_model_id", "model_id",
                   "SIDM", "CELL_LINE_NAME", "cell_line_name", "COSMIC_ID",
                   "cosmic_id", "cell_line", "CELL_LINE", "ccl_name",
                   "DepMap_ID", "cell", "CELL"]
TM_CANDIDATES = ["TissueMean", "tissuemean", "tissue_mean", "TISSUEMEAN",
                 "pred_TissueMean", "TissueMean_pred"]
TISSUE_CANDIDATES = ["tissue", "TISSUE", "Tissue", "tissue_descriptor",
                     "cancer_type", "CANCER_TYPE", "cancer_type_detail",
                     "TCGA_DESC", "tcga_code", "GDSC_Tissue_descriptor_1",
                     "lineage", "primary_disease", "tissue_of_origin"]


def read_any(path):
    low = path.lower()
    if low.endswith((".tsv", ".tsv.gz", ".txt", ".txt.gz")):
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)


def pick(df, override, candidates, flag, what, path):
    if override:
        if override not in df.columns:
            print(f"\n  column '{override}' is not in {path}")
            print(f"  columns present: {list(df.columns)}\n")
            sys.exit(2)
        return override
    for c in candidates:
        if c in df.columns:
            return c
    print(f"\n  could not find the {what} column in {path}")
    print(f"  columns present: {list(df.columns)}")
    print(f"  tried: {candidates}")
    print(f"  rerun naming it explicitly with {flag} <name>\n")
    sys.exit(2)


def best_join(pred, ann, pred_override, ann_override, pred_path, ann_path):
    """Choose the (pred column, annotation column) pair that actually joins.

    Returns (pred_col, ann_col, match_rate, table of all rates tried).
    """
    pcands = ([pred_override] if pred_override
              else [c for c in CELL_CANDIDATES if c in pred.columns])
    acands = ([ann_override] if ann_override
              else [c for c in CELL_CANDIDATES if c in ann.columns])
    if not pcands:
        print(f"\n  no candidate cell column in {pred_path}")
        print(f"  columns present: {list(pred.columns)}\n")
        sys.exit(2)
    if not acands:
        print(f"\n  no candidate cell column in {ann_path}")
        print(f"  columns present: {list(ann.columns)}\n")
        sys.exit(2)

    tried, best = [], None
    for pc in pcands:
        pk = set(pred[pc].astype(str).str.strip().unique())
        for ac in acands:
            ak = set(ann[ac].astype(str).str.strip().dropna().unique())
            rate = len(pk & ak) / max(len(pk), 1)
            tried.append((pc, ac, rate))
            if best is None or rate > best[2]:
                best = (pc, ac, rate)
    return best[0], best[1], best[2], tried


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--tissue", required=True)
    ap.add_argument("--drug-col", default=None)
    ap.add_argument("--cell-col", default=None)
    ap.add_argument("--tm-col", default=None)
    ap.add_argument("--fold-col", default=None)
    ap.add_argument("--tcell-col", default=None)
    ap.add_argument("--tissue-col", default=None)
    ap.add_argument("--decimals", type=int, default=6)
    ap.add_argument("--show", type=int, default=15)
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args()

    stamp = date.today().isoformat()
    out_csv = os.path.join(a.out_dir, f"strata_check_per_group_{stamp}.csv")
    out_txt = os.path.join(a.out_dir, f"strata_check_summary_{stamp}.txt")
    for p in (out_csv, out_txt):
        if os.path.exists(p):
            print(f"\n  {p} already exists. Nothing written.")
            print("  Move it aside or pass a different --out-dir.\n")
            sys.exit(3)

    pred = read_any(a.pred)
    ann = read_any(a.tissue)

    dcol = pick(pred, a.drug_col, DRUG_CANDIDATES, "--drug-col", "drug", a.pred)
    fcol = pick(pred, a.fold_col, FOLD_CANDIDATES, "--fold-col", "fold", a.pred)
    tmcol = pick(pred, a.tm_col, TM_CANDIDATES, "--tm-col", "predictor", a.pred)
    tcol = pick(ann, a.tissue_col, TISSUE_CANDIDATES, "--tissue-col",
                "tissue", a.tissue)

    ccol, acol, rate, tried = best_join(
        pred, ann, a.cell_col, a.tcell_col, a.pred, a.tissue)

    print(f"[pred]   {a.pred}")
    print(f"         rows {len(pred):,}, drug '{dcol}', fold '{fcol}', "
          f"cell '{ccol}', predictor '{tmcol}'")
    print(f"[tissue] {a.tissue}")
    print(f"         rows {len(ann):,}, cell '{acol}', tissue '{tcol}'")
    print(f"[join]   identifier match rate {rate:.1%}")
    if rate < 0.5:
        print("\n  Fewer than half the prediction rows find a tissue label, so "
              "this check would be meaningless. Nothing written.")
        print("  Match rates tried:")
        for pc, ac, r in sorted(tried, key=lambda t: -t[2])[:10]:
            print(f"    pred '{pc}' against annotation '{ac}': {r:.1%}")
        sys.exit(4)

    pred = pred[[dcol, fcol, ccol, tmcol]].dropna(subset=[tmcol]).copy()
    ann = (ann[[acol, tcol]].dropna()
           .drop_duplicates(subset=[acol]).copy())
    pred["_key"] = pred[ccol].astype(str).str.strip()
    ann["_key"] = ann[acol].astype(str).str.strip()
    merged = pred.merge(ann[["_key", tcol]], on="_key", how="left")

    miss = merged[tcol].isna()
    n_miss, cells_miss = int(miss.sum()), merged.loc[miss, "_key"].nunique()
    if n_miss:
        print(f"[join]   {n_miss:,} rows over {cells_miss} cell lines carry no "
              f"tissue label and are excluded")
    work = merged[~miss].copy()
    if work.empty:
        print("\n  No row carries a tissue label. Nothing written.\n")
        sys.exit(4)

    work["_stratum"] = np.round(work[tmcol].to_numpy(float), a.decimals)

    rows, collisions, splits = [], [], []
    for (drug, fold), g in work.groupby([dcol, fcol], sort=True):
        n_strata = g["_stratum"].nunique()
        n_tissues = g[tcol].nunique()
        bad = 0
        for s, gs in g.groupby("_stratum"):
            tis = sorted(gs[tcol].unique())
            if len(tis) > 1:
                bad += 1
                collisions.append({"drug": drug, "fold": fold,
                                   "stratum_value": s,
                                   "n_tissues_pooled": len(tis),
                                   "tissues": " | ".join(map(str, tis)),
                                   "n_cells": len(gs)})
        spl = 0
        for t, gt in g.groupby(tcol):
            if gt["_stratum"].nunique() > 1:
                spl += 1
                splits.append({"drug": drug, "fold": fold, "tissue": t,
                               "n_values": gt["_stratum"].nunique(),
                               "n_cells": len(gt)})
        rows.append({"drug": drug, "fold": fold, "n_cells": len(g),
                     "n_distinct_strata": n_strata,
                     "n_distinct_tissues": n_tissues,
                     "strata_minus_tissues": n_strata - n_tissues,
                     "strata_pooling_2plus_tissues": bad,
                     "tissues_split_across_strata": spl,
                     "clean": bool(bad == 0 and spl == 0)})

    per_group = pd.DataFrame(rows)
    if per_group.empty or "clean" not in per_group.columns:
        print("\n  No (compound, fold) group could be formed. Nothing "
              "written.\n")
        sys.exit(4)

    coll = pd.DataFrame(collisions)
    spl_df = pd.DataFrame(splits)

    n_groups = len(per_group)
    n_clean = int(per_group["clean"].sum())
    n_coll = int((per_group["strata_pooling_2plus_tissues"] > 0).sum())
    n_spl = int((per_group["tissues_split_across_strata"] > 0).sum())

    L = [f"strata_check v2, {stamp}",
         f"pred   : {os.path.abspath(a.pred)}",
         f"tissue : {os.path.abspath(a.tissue)}",
         f"grouping: ({dcol}, {fcol}), matching the panel script",
         f"rounding: {a.decimals} decimals", "",
         f"(compound, fold) groups checked          : {n_groups}",
         f"groups where one stratum is one tissue   : {n_clean}",
         f"groups pooling two or more tissues       : {n_coll}",
         f"groups with one tissue over two values   : {n_spl}",
         f"rows excluded for no tissue label        : {n_miss}", ""]
    if n_coll == 0 and n_spl == 0:
        L.append("RESULT: inside every compound and fold, each stratum is "
                 "exactly one tissue and each tissue is one stratum. The "
                 "within-tissue claim is exact as written.")
    else:
        L.append("RESULT: at least one group's strata do not correspond one "
                 "to one with tissues. Counts above, full detail in the CSV, "
                 "worst cases below.")
        if len(coll):
            L.append("")
            L.append(f"strata pooling more than one tissue "
                     f"({len(coll)} in all, showing up to {a.show}):")
            for _, r in (coll.sort_values(["n_tissues_pooled", "n_cells"],
                                          ascending=False)
                         .head(a.show).iterrows()):
                L.append(f"  drug {r['drug']} fold {r['fold']} "
                         f"value {r['stratum_value']}: "
                         f"{r['n_tissues_pooled']} tissues, {r['n_cells']} "
                         f"cells: {r['tissues']}")
        if len(spl_df):
            L.append("")
            L.append(f"one tissue over more than one stratum value "
                     f"({len(spl_df)} in all, showing up to {a.show}):")
            for _, r in (spl_df.sort_values("n_values", ascending=False)
                         .head(a.show).iterrows()):
                L.append(f"  drug {r['drug']} fold {r['fold']} "
                         f"tissue {r['tissue']}: {r['n_values']} values over "
                         f"{r['n_cells']} cells")

    text = "\n".join(L) + "\n"
    per_group.to_csv(out_csv, index=False)
    if len(coll):
        coll.to_csv(os.path.join(a.out_dir,
                                 f"strata_check_collisions_{stamp}.csv"),
                    index=False)
    if len(spl_df):
        spl_df.to_csv(os.path.join(a.out_dir,
                                   f"strata_check_splits_{stamp}.csv"),
                      index=False)
    with open(out_txt, "w") as f:
        f.write(text)

    print()
    print(text)
    print(f"[wrote]  {out_csv}")
    print(f"[wrote]  {out_txt}")


if __name__ == "__main__":
    main()
