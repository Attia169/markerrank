#!/usr/bin/env python3
"""
lto_leak_check.py -- is the LTO run actually tissue-blind on this feature table?

The frozen LTO splits hold out nine cancer types per fold and list the cell lines of
those types -- but only from the 550-cell GDSC2 working set they were built on. The
baselines are trained on the unified feature table, which carries 717 cell lines. The
167 cell lines the split never saw are placed in training by default.

If any of them belongs to one of that fold's held-out cancer types, the model trains on
the held-out tissue and the run is not tissue-blind. baselines_protocol.py's "cells in
both: 0" does not catch this: it compares cell identity, not tissue.

This checks it, using the same tissue source the split files themselves name
(GDSC2_fitted_dose_response.csv, columns SANGER_MODEL_ID and CANCER_TYPE), so the
definition of tissue matches the one the splits were built with.

    python lto_leak_check.py

Exits non-zero if any fold has a violation, and lists the offending cell lines with
their tissues and how many feature-table rows they contribute.

Read-only. Writes nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

VERSION = 1
X = os.path.expanduser

DEF_SPLITS = "~/my_first_project/paper/splits/lto_seed*.json"
DEF_FEAT = "~/MSY_Share/Table1/GDSC2/data/svm_training_matrix.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default=DEF_SPLITS)
    ap.add_argument("--features", default=DEF_FEAT)
    ap.add_argument("--cellmap", default=None,
                    help="defaults to the map the split files name")
    ap.add_argument("--resp", default=None,
                    help="defaults to the response file the split files name, used "
                         "for its SANGER_MODEL_ID and CANCER_TYPE columns")
    a = ap.parse_args()

    print(f"lto_leak_check v{VERSION}\n")

    files = sorted(Path(X(a.splits)).parent.glob(Path(a.splits).name))
    if not files:
        raise SystemExit(f"no split files matched {a.splits}")
    specs = [(f, json.loads(f.read_text())) for f in files]
    for f, s in specs:
        if s.get("protocol") != "LTO":
            raise SystemExit(f"{f} is not an LTO split")

    cellmap = a.cellmap or {s["sources"]["cellmap"] for _, s in specs}.pop()
    resp = a.resp or {s["sources"]["resp"] for _, s in specs}.pop()
    print(f"cell map   {cellmap}")
    print(f"tissues    {resp}  (named by the split files)")

    CM = pd.read_csv(X(cellmap))
    cc = next(c for c in CM.columns if "cell_index" in c.lower())
    sc = next(c for c in CM.columns
              if "sanger" in c.lower() or "model_id" in c.lower())
    idx2sid = dict(zip(CM[cc].astype(int), CM[sc].astype(str)))

    T = pd.read_csv(X(resp), usecols=lambda c: c.upper() in
                    ("SANGER_MODEL_ID", "CANCER_TYPE"), low_memory=False)
    T.columns = [c.upper() for c in T.columns]
    for c in ("SANGER_MODEL_ID", "CANCER_TYPE"):
        if c not in T.columns:
            raise SystemExit(f"{resp} has no {c} column")
    T = T.drop_duplicates("SANGER_MODEL_ID")
    sid2tis = dict(zip(T.SANGER_MODEL_ID.astype(str), T.CANCER_TYPE.astype(str)))
    print(f"           {len(sid2tis):,} cell lines carry a cancer type")

    F = pd.read_csv(X(a.features), usecols=["sanger_id"])
    F["sanger_id"] = F.sanger_id.astype(str)
    counts = F.sanger_id.value_counts()
    cells = set(counts.index)
    print(f"\nfeature table  {len(F):,} rows, {len(cells):,} cell lines")
    untyped = sorted(c for c in cells if c not in sid2tis)
    print(f"               {len(untyped):,} of them have no cancer type in the "
          f"tissue source")
    if untyped:
        print(f"               first few: {untyped[:8]}")
        print("               these cannot be cleared either way and must be "
              "reported as such")

    bad_any = False
    print("\nper fold")
    print("-" * 96)
    for f, s in specs:
        fold = int(s["seed"])
        tis = set(s["test_tissues"])
        held = {idx2sid[int(c)] for c in s["test_cells"] if int(c) in idx2sid}
        train_cells = cells - held
        viol = sorted(c for c in train_cells
                      if sid2tis.get(c) in tis)
        rows = int(counts.reindex(viol).fillna(0).sum())
        print(f"fold {fold:>2}  held-out tissues {len(tis)}  held-out cells "
              f"{len(held):>4}  training cells {len(train_cells):>4}")
        print(f"         training cells belonging to a held-out tissue: "
              f"{len(viol):>4}   ({rows:,} feature-table rows)")
        if viol:
            bad_any = True
            show = [(c, sid2tis.get(c)) for c in viol[:10]]
            for c, t in show:
                print(f"           {c}  {t}")
            if len(viol) > 10:
                print(f"           ... and {len(viol) - 10} more")
        untyped_train = [c for c in train_cells if c not in sid2tis]
        if untyped_train:
            print(f"         training cells with no cancer type: "
                  f"{len(untyped_train):>4} (cannot be cleared)")

    print("-" * 96)
    if bad_any:
        print("\nVERDICT: the run is NOT tissue-blind on this feature table. Cells of")
        print("the held-out cancer types sit in training, so the held-out tissue was")
        print("seen. The fix is to extend each fold's held-out set to EVERY cell line")
        print("of its nine cancer types that appears in the feature table, rebuild the")
        print("fold file, and rerun. Do not report R062 as an LTO result.")
        sys.exit(1)
    print("\nVERDICT: no training cell line belongs to a held-out cancer type. The run")
    print("is tissue-blind on this feature table. Any cell lines without a cancer type")
    print("are listed above and should be named in the methods.")


if __name__ == "__main__":
    main()
