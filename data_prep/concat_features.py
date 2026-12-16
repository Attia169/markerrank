#!/usr/bin/env python3
"""
make_concat_cell_features.py -- build the cell feature file for the concat-build run.

main_regression_cellblind.py reads its cell features at line 226 as

    celllinefeature = np.array(pd.read_csv(root_path + "GDSC_" + str(count) + ".csv",
                                           header=None, sep="\\t"))
    mlp_dim = celllinefeature.shape[1]

so the features are positional: ROW i MUST BE CELL INDEX i, there is no header, the
separator is a tab, and the width sets mlp_dim automatically. Every GDSC_*.csv on this
machine is 256 columns, a contrastive embedding. The fused raw omics exists but is
comma-separated and carries an identifier, so it cannot be dropped in as-is.

This converts it. The whole risk of the concat-build run is that row i stops being cell
index i, which would train and score a model on scrambled cell lines and produce
numbers that look entirely plausible. So the script verifies the alignment and refuses
to write if it cannot.

    python make_concat_cell_features.py --dry-run
    python make_concat_cell_features.py

WHAT IT CHECKS BEFORE WRITING

  * the reference GDSC_*.csv is headerless, tab-separated, and its row count is taken
    as the number of cell indices the model expects
  * the fusion file's identifier column is found, not assumed, and reported
  * every identifier maps to a cell index through the index map
  * every cell index from 0 to n-1 is present exactly once; missing or duplicated
    indices stop the script and are listed
  * after writing, the file is read back the way the model reads it, and its shape is
    compared against what was intended

~/my_first_project is read-only, so everything is written under --out-dir, and the other
files the model loads from root_path are symlinked beside the new feature file so
--root_path can be pointed at it directly.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = 1
X = os.path.expanduser

DEF_FUSION = ("~/my_first_project/Cellline_feature_mining/fea_rebuilt/"
              "GDSC_Omics_Fusion_plain.csv")
DEF_REF = "~/my_first_project/IC50_prediction/mydata/GDSC/GDSC_3000.csv"
DEF_MAP = "~/my_first_project/IC50_prediction/results/cellline_index_map.csv"


def peek(path, n=2):
    with open(X(path), "r") as fh:
        return [fh.readline().rstrip("\n") for _ in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fusion", default=DEF_FUSION)
    ap.add_argument("--reference", default=DEF_REF,
                    help="an existing GDSC_*.csv, read only to learn the expected "
                         "number of cell indices and confirm the format")
    ap.add_argument("--cellmap", default=DEF_MAP)
    ap.add_argument("--out-dir", default="~/cdr_paper/concat_build/mydata/GDSC")
    ap.add_argument("--link-from", default=None,
                    help="directory whose other files are symlinked beside the new "
                         "feature file; defaults to the reference file's directory")
    ap.add_argument("--float32", action="store_true",
                    help="read the fusion table as float32 to halve peak memory")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    print(f"make_concat_cell_features v{VERSION}\n")

    # 1. the reference, which defines the index space
    ref = pd.read_csv(X(a.reference), header=None, sep="\t", nrows=5)
    nref = sum(1 for _ in open(X(a.reference)))
    print(f"reference  {a.reference}")
    print(f"           {nref:,} rows x {ref.shape[1]} cols, headerless, tab-separated")
    if ref.shape[1] < 2:
        raise SystemExit("the reference parsed as one column, so it is not "
                         "tab-separated. Point --reference at a real GDSC_*.csv.")
    print(f"           -> the model expects cell indices 0 .. {nref - 1}")

    # 2. the cell index map
    CM = pd.read_csv(X(a.cellmap))
    cc = next((c for c in CM.columns if "cell_index" in c.lower()), None)
    sc = next((c for c in CM.columns
               if "sanger" in c.lower() or "model_id" in c.lower()), None)
    if not cc or not sc:
        raise SystemExit(f"{a.cellmap}: need a cell_index column and a sanger id "
                         f"column; found {list(CM.columns)}")
    CM = CM[[cc, sc]].rename(columns={cc: "cell_index", sc: "cid"})
    CM["cell_index"] = CM.cell_index.astype(int)
    CM["cid"] = CM.cid.astype(str)
    print(f"\ncell map   {a.cellmap}")
    print(f"           {len(CM):,} rows, indices "
          f"{CM.cell_index.min()} .. {CM.cell_index.max()}")
    if CM.cell_index.duplicated().any():
        raise SystemExit("the cell map assigns one index to several identifiers")

    # 3. look at the fusion file rather than assuming its shape
    head = peek(a.fusion)
    f0 = head[0].split(",")
    f1 = head[1].split(",") if len(head) > 1 and head[1] else []
    print(f"\nfusion     {a.fusion}")
    print(f"           first line  : {len(f0):,} comma-separated fields")
    print(f"           starts with : {f0[:4]}")
    if f1:
        print(f"           second line : {len(f1):,} fields, starts with {f1[:4]}")

    def numeric(tok):
        try:
            float(tok)
            return True
        except ValueError:
            return False

    header_row = not all(numeric(t) for t in f0[1:5] if t != "")
    id_first = bool(f1) and not numeric(f1[0])
    print(f"           header row detected: {header_row}")
    print(f"           first column is an identifier: {id_first}")
    if not id_first:
        raise SystemExit(
            "the first column of the fusion file does not look like an identifier, so "
            "there is nothing to align rows by. Tell me what its first column holds "
            "and I will adjust this script rather than guess.")

    print("\nreading the fusion table (this is the slow step)")
    kw = dict(header=0 if header_row else None, low_memory=False)
    if a.float32:
        kw["dtype"] = {0: str}
    F = pd.read_csv(X(a.fusion), **kw)
    idcol = F.columns[0]
    F = F.rename(columns={idcol: "cid"})
    F["cid"] = F.cid.astype(str)
    print(f"           {len(F):,} rows x {F.shape[1] - 1} feature columns "
          f"(identifier column {idcol!r})")
    if F.cid.duplicated().any():
        n = int(F.cid.duplicated().sum())
        raise SystemExit(f"{n:,} repeated identifiers in the fusion table; stopping "
                         f"rather than picking one arbitrarily")

    # 4. the alignment check, which is the whole point
    J = F[["cid"]].merge(CM, on="cid", how="left")
    unmapped = J.cell_index.isna().sum()
    print(f"\nalignment")
    print(f"           identifiers not in the cell map : {int(unmapped):,}")
    if unmapped:
        bad = J.loc[J.cell_index.isna(), "cid"].head(8).tolist()
        print(f"           first few: {bad}")
    F = F.loc[J.cell_index.notna().to_numpy()].copy()
    F["cell_index"] = J.loc[J.cell_index.notna(), "cell_index"].astype(int).to_numpy()

    have = set(F.cell_index)
    want = set(range(nref))
    missing = sorted(want - have)
    extra = sorted(have - want)
    print(f"           cell indices the model expects  : {len(want):,}")
    print(f"           cell indices the fusion provides: {len(have):,}")
    print(f"           missing : {len(missing):,}"
          + (f"  first few {missing[:8]}" if missing else ""))
    print(f"           extra   : {len(extra):,}"
          + (f"  first few {extra[:8]}" if extra else ""))
    if missing:
        raise SystemExit(
            f"{len(missing):,} of the {nref:,} cell indices the model expects have no "
            f"row in the fusion table. Writing a shorter file would silently shift "
            f"every row after the first gap, which is exactly the failure this script "
            f"exists to prevent. Nothing written.")

    F = F[F.cell_index.isin(want)].sort_values("cell_index").reset_index(drop=True)
    if not (F.cell_index.to_numpy() == np.arange(nref)).all():
        raise SystemExit("after sorting, row i is not cell index i; stopping")
    print(f"           row i is cell index i for all {nref:,} rows: yes")

    feats = F.drop(columns=["cid", "cell_index"])
    nz = feats.isna().sum().sum()
    print(f"\nfeatures   {feats.shape[0]:,} rows x {feats.shape[1]:,} cols, "
          f"{int(nz):,} missing values")
    if nz:
        raise SystemExit("the feature block has missing values; the model's MLP will "
                         "produce NaNs. Decide how to fill them before writing.")

    if a.dry_run:
        print("\n--dry-run: nothing written. Everything above checked out, so the "
              "write is safe.")
        return

    outdir = Path(X(a.out_dir))
    outdir.mkdir(parents=True, exist_ok=True)
    count = feats.shape[1]
    p = outdir / f"GDSC_{count}.csv"
    feats.to_csv(p, sep="\t", header=False, index=False)
    print(f"\nwritten    {p}")

    # 5. read it back the way the model reads it
    back = np.array(pd.read_csv(p, header=None, sep="\t"))
    print(f"read back  shape {back.shape}, mlp_dim would be {back.shape[1]:,}")
    if back.shape != (nref, count):
        raise SystemExit(f"the file reads back as {back.shape}, not "
                         f"({nref}, {count}). Do not use it.")

    link_from = Path(X(a.link_from)) if a.link_from else Path(X(a.reference)).parent
    linked = 0
    for src in sorted(link_from.iterdir()):
        if src.is_dir() or src.name.endswith("Zone.Identifier"):
            continue
        dst = outdir / src.name
        if dst.exists() or dst.is_symlink():
            continue
        dst.symlink_to(src)
        linked += 1
    print(f"symlinked  {linked} other files from {link_from} beside it, so "
          f"--root_path can point here")

    print("\nTo run the concat build cell-blind:")
    print(f"  python main_regression_cellblind.py \\")
    print(f"    --root_path {outdir}/ \\")
    print(f"    --count {count}")
    print("\nmlp_dim comes from the file, so nothing else changes. Check the first")
    print("lines of its output: it should report a cell feature width of "
          f"{count:,}, not 256. If it says 256 it is reading the wrong file.")


if __name__ == "__main__":
    main()
