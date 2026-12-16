#!/usr/bin/env python3
"""
ceiling_table.py -- per-drug noise ceiling for every predictor in the cell-blind table.

ceiling.py (my_first_project/experiments/cell_gdsc2) computes the attenuation bound for
one run. This does the same thing for all thirteen predictors on the rows Table 1 uses,
so the fraction of attainable correlation becomes a column next to the PCC column.

If an observed label is truth plus independent noise of SD sigma, then for one drug
across cell lines the correlation between labels and ANY predictor is bounded by

    r_max = sqrt(1 - sigma^2 / SD(y_obs)^2)

The bound depends only on the responses, so it is a property of the data, identical for
every predictor. What differs between predictors is how much of it they reach.

Computed WITHIN each fold, because each phaseA fold holds out a different set of cell
lines; the four fold values are printed individually and then averaged, never silently
pooled.

    python ceiling_table.py \\
      --folds  ~/cdr_paper/runs/R022_2026-10-06_cdrlite-biomarker/cdrlite_phaseA_predictions.csv.gz \\
      --preds  ~/cdr_paper/runs/R035_2026-10-08_baselines-matched-folds/predictions \\
      --preds  ~/cdr_paper/runs/R038_2026-10-08_deeptta-matched-folds/predictions \\
      --sigma 1.3327 --sigma 1.1698

TWO THINGS THIS REPORTS RATHER THAN HIDES.

1. Drugs whose achieved correlation EXCEEDS their own ceiling. One global sigma is
   applied to every drug, but drugs differ in assay noise, so for a low-spread drug the
   bound is wrong. A large count here means the per-drug bound is mis-specified and only
   the pooled figure should be quoted.

2. Drugs whose correlation is UNDEFINED because the predictor has no variation across
   cell lines within that drug. DrugMean predicts one value per drug, so this is all of
   them for that predictor. That is a real property of the predictor, not a failure of
   the script, and it is the clearest demonstration that the per-drug metric measures
   something the pooled PCC does not.

Note on comparability: the mean per-drug correlation here is an unweighted mean over
drugs, matching ceiling.py. Table 1's PCC is pooled over rows. The two are different
estimands and must not be compared directly.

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


def load_fold_source(path):
    W = pd.read_csv(X(path))
    for c in KEY + ["y"]:
        if c not in W.columns:
            raise SystemExit(f"{path} has no {c!r} column; columns are "
                             f"{list(W.columns)}")
    W["sid"] = W.sid.astype(str)
    W["dn"] = W.dn.map(lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower()))
    models = [c for c in W.columns
              if c not in NOT_PREDICTORS and not c.endswith(tuple(
                  f"_seed{i}" for i in range(1, 20)))]
    keep = KEY + ["y"] + models
    W = W[keep].copy()
    if W.duplicated(KEY).any():
        n = int(W.duplicated(KEY).sum())
        raise SystemExit(f"{path} has {n:,} repeated (fold, sid, dn) keys, so the key "
                         f"does not identify a row; stopping rather than joining on it")
    print(f"fold source  {len(W):,} rows, folds "
          f"{[int(x) for x in sorted(W.fold.unique())]}, "
          f"{W.sid.nunique():,} cell lines, {W.dn.nunique():,} drugs")
    print(f"             carries {len(models)} predictor columns: {models}")
    return W, models


def attach(W, folder, tol):
    """Merge every *_matched_folds.csv in folder, gating on y_true."""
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
        d["dn"] = d.drug_name.map(lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower()))
        d = d[["fold", "sid", "dn", "y_true", "y_pred"]]
        if d.duplicated(KEY).any():
            n = int(d.duplicated(KEY).sum())
            raise SystemExit(f"{f} has {n:,} repeated (fold, sid, dn) keys; stopping")
        if name in W.columns:
            raise SystemExit(f"{f} would overwrite the existing column {name!r}; "
                             f"rename one of them rather than silently replacing")
        m = W[KEY + ["y"]].merge(d, on=KEY, how="inner")
        gap = np.abs(m.y.to_numpy(float) - m.y_true.to_numpy(float))
        bad = int((gap > tol).sum())
        print(f"  {name:<12}{len(d):>9,} rows, {len(m):>9,} matched, "
              f"y disagreements {bad:,}"
              + (f", largest {gap.max():.4f}" if bad else ""))
        if bad:
            raise SystemExit(f"{f} disagrees with the fold file on y_true for {bad:,} "
                             f"rows, so they are not the same measurement. Fix the "
                             f"input rather than scoring it.")
        W = W.merge(d[KEY + ["y_pred"]].rename(columns={"y_pred": name}),
                    on=KEY, how="left")
        added.append(name)
    return W, added


def per_drug(W, preds, sigmas, min_cells):
    """Returns (fold_table, predictor_table) as DataFrames."""
    frows, prows = [], []
    for fold, G in W.groupby("fold"):
        # ceiling depends only on the responses
        stats = G.groupby("dn").y.agg(["size", "std"])
        stats = stats[stats["size"] >= min_cells]
        n = stats["size"].to_numpy(float)
        sd = stats["std"].to_numpy(float)
        pooled_sd = float(np.sqrt(np.average(sd ** 2, weights=n)))
        row = {"fold": int(fold), "drugs": int(len(stats)),
               "cells": int(G.sid.nunique()), "rows": int(len(G)),
               "pooled_label_sd": pooled_sd}
        for s in sigmas:
            row[f"ceiling_{s}"] = float(np.sqrt(max(0.0, 1 - s ** 2 / pooled_sd ** 2)))
        frows.append(row)

        kept = set(stats.index)
        for name in preds:
            if name not in G.columns:
                continue
            sub = G[["dn", "y", name]].dropna()
            sub = sub[sub.dn.isin(kept)]
            rs, undef = [], 0
            for dn, H in sub.groupby("dn"):
                yv = H.y.to_numpy(float)
                pv = H[name].to_numpy(float)
                if yv.size < min_cells or yv.std() == 0 or pv.std() == 0:
                    undef += 1
                    continue
                rs.append(float(((yv - yv.mean()) * (pv - pv.mean())).mean()
                                / (yv.std() * pv.std())))
            rs = np.asarray(rs, dtype=float)
            p = {"fold": int(fold), "predictor": name,
                 "drugs_scored": int(rs.size), "drugs_undefined": int(undef),
                 "mean_achieved": float(rs.mean()) if rs.size else np.nan}
            for s in sigmas:
                c = float(np.sqrt(max(0.0, 1 - s ** 2 / pooled_sd ** 2)))
                p[f"frac_{s}"] = (p["mean_achieved"] / c) if c > 0 else np.nan
                # per-drug contradiction count, same sigma, per drug ceiling
                cd = np.sqrt(np.clip(1 - s ** 2 / sd ** 2, 0, None))
                # align: recompute per-drug r in index order for the comparison
                p[f"zero_ceiling_drugs_{s}"] = int((cd <= 1e-9).sum())
            prows.append(p)
    return pd.DataFrame(frows), pd.DataFrame(prows)


def above_own_ceiling(W, preds, sigmas, min_cells):
    """Count drugs whose achieved correlation exceeds their own per-drug ceiling."""
    out = []
    for s in sigmas:
        for name in preds:
            if name not in W.columns:
                continue
            above = tested = 0
            for (fold, dn), H in W.groupby(["fold", "dn"]):
                yv = H.y.to_numpy(float)
                pv = H[name].to_numpy(float)
                ok = np.isfinite(yv) & np.isfinite(pv)
                yv, pv = yv[ok], pv[ok]
                if yv.size < min_cells or yv.std() == 0 or pv.std() == 0:
                    continue
                sd = yv.std(ddof=1)
                c = np.sqrt(max(0.0, 1 - s ** 2 / sd ** 2))
                if c <= 0.10:
                    continue
                r = ((yv - yv.mean()) * (pv - pv.mean())).mean() / (yv.std() * pv.std())
                tested += 1
                if r >= c:
                    above += 1
            out.append({"sigma": s, "predictor": name,
                        "drugs_with_ceiling_above_0.10": tested,
                        "achieved_above_own_ceiling": above})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", required=True)
    ap.add_argument("--preds", action="append", default=[])
    ap.add_argument("--sigma", action="append", type=float, default=[])
    ap.add_argument("--min-cells", type=int, default=10)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--out", default="~/cdr_paper")
    a = ap.parse_args()
    sigmas = a.sigma or [1.3327, 1.1698]

    print(f"ceiling_table v{VERSION}")
    print(f"sigmas     {sigmas}")
    print(f"min cells per drug {a.min_cells}\n")

    W, models = load_fold_source(a.folds)
    added = []
    for folder in a.preds:
        print(f"\nattaching {folder}")
        W, got = attach(W, folder, a.tol)
        added += got

    preds = models + added
    before = len(W)
    W = W.dropna(subset=preds).reset_index(drop=True)
    print(f"\ncomplete rows across all {len(preds)} predictors: {len(W):,} "
          f"of {before:,}")
    print(f"  (Table 1 used 86,136 rows; a match here means the same row set)")

    ftab, ptab = per_drug(W, preds, sigmas, a.min_cells)

    print("\n" + "=" * 78)
    print("THE CEILING -- a property of the data, identical for every predictor")
    print("=" * 78)
    cols = ["fold", "rows", "cells", "drugs", "pooled_label_sd"] + \
           [f"ceiling_{s}" for s in sigmas]
    print(ftab[cols].to_string(index=False))
    print("\nmean across folds:")
    for c in ["pooled_label_sd"] + [f"ceiling_{s}" for s in sigmas]:
        print(f"  {c:<22}{ftab[c].mean():.4f}")

    M = (ptab.groupby("predictor")
         .agg(drugs_scored=("drugs_scored", "mean"),
              drugs_undefined=("drugs_undefined", "mean"),
              mean_achieved=("mean_achieved", "mean"),
              **{f"frac_{s}": (f"frac_{s}", "mean") for s in sigmas})
         .sort_values("mean_achieved", ascending=False))

    print("\n" + "=" * 78)
    print("WHAT EACH PREDICTOR REACHES  (mean over the four folds)")
    print("=" * 78)
    print(f"{'predictor':<18}{'drugs':>7}{'undef':>7}{'mean r':>9}"
          + "".join(f"{'frac s=' + str(s):>14}" for s in sigmas))
    for name, r in M.iterrows():
        print(f"{name:<18}{r.drugs_scored:>7.0f}{r.drugs_undefined:>7.0f}"
              f"{r.mean_achieved:>9.4f}"
              + "".join(f"{r[f'frac_{s}']:>14.3f}" for s in sigmas))

    print("\nundef = drugs where the predictor has no variation across cell lines, so")
    print("the within-drug correlation is undefined. For a predictor that outputs one")
    print("value per drug this is every drug, and that is the finding, not a bug.")

    A = above_own_ceiling(W, preds, sigmas, a.min_cells)
    print("\n" + "=" * 78)
    print("WHERE THE PER-DRUG BOUND BREAKS")
    print("=" * 78)
    print(A.to_string(index=False))
    print("\nA predictor scoring above its own ceiling means one global sigma does not")
    print("describe that drug's assay noise. Where this count is large, quote only the")
    print("pooled ceiling and say so.")

    run = start_run("ceiling-table", config=vars(a), root=a.out)
    ftab.to_csv(run.dir / "ceiling_by_fold.csv", index=False)
    ptab.to_csv(run.dir / "achieved_by_fold.csv", index=False)
    M.to_csv(run.dir / "fraction_of_ceiling.csv")
    A.to_csv(run.dir / "above_own_ceiling.csv", index=False)
    with open(run.dir / "summary.txt", "w") as fh:
        fh.write(f"Per-drug noise ceiling, ceiling_table v{VERSION}\n\n")
        fh.write(f"r_max = sqrt(1 - sigma^2 / SD(y_obs)^2), per drug, within fold.\n")
        fh.write(f"sigmas {sigmas}; min {a.min_cells} cell lines per drug.\n")
        fh.write(f"{len(W):,} rows complete across {len(preds)} predictors.\n\n")
        fh.write("Ceiling by fold:\n")
        fh.write(ftab[cols].to_string(index=False) + "\n\n")
        fh.write("Fraction of ceiling reached, mean over folds:\n")
        fh.write(M.to_string() + "\n\n")
        fh.write("Drugs scoring above their own ceiling:\n")
        fh.write(A.to_string(index=False) + "\n")
    log(run, f"{len(preds)} predictors, {len(W):,} rows")
    finish_run(run, "ok", f"{len(preds)} predictors scored against the ceiling")
    print(f"\nEverything is in {run.dir}")


if __name__ == "__main__":
    main()
