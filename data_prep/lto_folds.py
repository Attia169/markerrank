#!/usr/bin/env python3
"""
lto_folds_from_frozen_splits.py -- turn the frozen LTO splits into a fold file.

DeepFusionCDR already has a tissue-blind result (my_first_project/paper/runs/13_lto,
four folds, PCC 0.8577 against DrugMean 0.8391). It used frozen splits in
my_first_project/paper/splits/lto_seed{07,13,21,99}.json, because tissue sizes are too
unequal for an inline draw to give comparable test sets.

The other predictors have no LTO result. Running them with a fresh LTO draw would score
them on different held-out tissues, so no row-wise comparison against DeepFusionCDR
would be possible. This writes a fold file in the shape baselines_protocol.py's
--folds-from expects (fold, sid, dn), carrying the frozen assignment exactly, so the
baselines and CDR-Lite can be scored on the SAME held-out tissues.

    python lto_folds_from_frozen_splits.py
    python lto_folds_from_frozen_splits.py --dry-run

WHAT IT VERIFIES, AND REFUSES TO WRITE WITHOUT

Each split file states n_test_cells and n_test_pairs. The response table it was built
from has n_working_pairs rows. Those three numbers are checked per fold against what the
mapping actually produces, and any mismatch stops the script. The cell index map is the
one the split file names in its own `sources` block, so there is no chance of using the
superseded map that the label README warns is misaligned for 216 cell lines.

It also checks the partition property the splits claim -- each eligible cancer type held
out in exactly one fold -- by confirming no cell line appears in two folds.

Read-only on its inputs. Writes one fold file into a numbered run folder.
"""

from __future__ import annotations

import argparse
import json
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
norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())

DEF_SPLITS = "~/my_first_project/paper/splits/lto_seed*.json"
DEF_RESP = ("~/my_first_project/experiments/cls_gdsc/results/labels_gdsc2/"
            "cls_labels_gdsc2.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default=DEF_SPLITS,
                    help="glob for the frozen LTO split JSONs")
    ap.add_argument("--resp", default=DEF_RESP,
                    help="response table with drug_index, cell_index, drug_name, "
                         "sanger_id and LN_IC50")
    ap.add_argument("--cellmap", default=None,
                    help="cell index map; by default the one each split file names "
                         "in its own sources block")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default="~/cdr_paper")
    a = ap.parse_args()

    print(f"lto_folds_from_frozen_splits v{VERSION}\n")

    files = sorted(Path(X(a.splits)).parent.glob(Path(a.splits).name))
    if not files:
        raise SystemExit(f"no split files matched {a.splits}")
    print(f"splits  {len(files)} files")
    for f in files:
        print(f"        {f}")

    specs = []
    for f in files:
        s = json.loads(f.read_text())
        if s.get("protocol") != "LTO":
            raise SystemExit(f"{f} is not an LTO split (protocol="
                             f"{s.get('protocol')!r})")
        for k in ("seed", "test_cells", "test_tissues", "n_test_cells",
                  "n_test_pairs", "n_working_pairs", "sources"):
            if k not in s:
                raise SystemExit(f"{f} has no {k!r} key")
        specs.append((f, s))

    maps = {s["sources"].get("cellmap") for _, s in specs}
    if len(maps) != 1:
        raise SystemExit(f"the split files name different cell index maps: {maps}. "
                         f"Resolve that before building a fold file from them.")
    cellmap = a.cellmap or maps.pop()
    print(f"\ncell map  {cellmap}  (named by the split files themselves)")
    CM = pd.read_csv(X(cellmap))
    cc = next((c for c in CM.columns if "cell_index" in c.lower()), None)
    sc = next((c for c in CM.columns
               if "sanger" in c.lower() or "model_id" in c.lower()), None)
    if not cc or not sc:
        raise SystemExit(f"{cellmap}: need a cell_index column and a sanger id "
                         f"column; found {list(CM.columns)}")
    CM = CM[[cc, sc]].rename(columns={cc: "cell_index", sc: "sid"})
    CM["cell_index"] = CM.cell_index.astype(int)
    CM["sid"] = CM.sid.astype(str)
    if CM.cell_index.duplicated().any():
        raise SystemExit(f"{cellmap} maps one cell_index to more than one id")
    print(f"          {len(CM):,} cell lines")

    R = pd.read_csv(X(a.resp))
    need = ("drug_index", "cell_index", "drug_name", "sanger_id", "LN_IC50")
    for c in need:
        if c not in R.columns:
            raise SystemExit(f"{a.resp} has no {c!r} column")
    R = R[list(need)].copy()
    R["cell_index"] = R.cell_index.astype(int)
    R["drug_index"] = R.drug_index.astype(int)
    R["sid"] = R.sanger_id.astype(str)
    R["dn"] = R.drug_name.map(norm)
    print(f"\nresponse  {len(R):,} rows, {R.cell_index.nunique():,} cells, "
          f"{R.dn.nunique():,} drugs")

    working = {s["n_working_pairs"] for _, s in specs}
    if len(working) != 1:
        raise SystemExit(f"the split files disagree on n_working_pairs: {working}")
    w = working.pop()
    if len(R) != w:
        raise SystemExit(
            f"the response table has {len(R):,} rows but the split files were built "
            f"on {w:,}. These are different cohorts and the frozen assignment cannot "
            f"be transferred. Point --resp at the table the split files name in their "
            f"sources block.")
    print(f"          matches n_working_pairs = {w:,}")

    # the id map must cover every test cell before anything is selected
    idx2sid = dict(zip(CM.cell_index, CM.sid))
    out, seen = [], {}
    print("\nper fold")
    print("-" * 96)
    print(f"{'fold':>5}{'tissues':>9}{'cells':>7}{'expected':>10}{'built':>9}"
          f"{'pairs ok':>10}{'cells ok':>10}")
    for f, s in specs:
        fold = int(s["seed"])
        tc = [int(c) for c in s["test_cells"]]
        unknown = [c for c in tc if c not in idx2sid]
        if unknown:
            raise SystemExit(f"{f}: {len(unknown)} test cell indices are absent from "
                             f"{cellmap}, first few {unknown[:5]}. Wrong map or wrong "
                             f"index space; stopping.")
        sids = {idx2sid[c] for c in tc}
        G = R[R.cell_index.isin(tc)].copy()
        pairs_ok = len(G) == int(s["n_test_pairs"])
        cells_ok = G.cell_index.nunique() == int(s["n_test_cells"])
        print(f"{fold:>5}{len(s['test_tissues']):>9}{len(tc):>7}"
              f"{int(s['n_test_pairs']):>10,}{len(G):>9,}"
              f"{'yes' if pairs_ok else 'NO':>10}{'yes' if cells_ok else 'NO':>10}")
        if not (pairs_ok and cells_ok):
            raise SystemExit(
                f"fold {fold}: built {len(G):,} pairs over "
                f"{G.cell_index.nunique()} cells, the split file states "
                f"{int(s['n_test_pairs']):,} over {int(s['n_test_cells'])}. The "
                f"mapping is wrong and nothing will be written.")
        for c in tc:
            if c in seen:
                raise SystemExit(
                    f"cell index {c} is held out in both fold {seen[c]} and fold "
                    f"{fold}. The split files claim each cancer type is held out in "
                    f"exactly one fold, so this contradicts them; stopping.")
            seen[c] = fold
        G["fold"] = fold
        out.append(G)

    T = pd.concat(out, ignore_index=True)
    T = T.rename(columns={"drug_index": "drug", "cell_index": "cell",
                          "LN_IC50": "y"})
    T = T[["fold", "drug", "cell", "y", "sid", "dn", "drug_name", "sanger_id"]]
    if T.duplicated(["fold", "sid", "dn"]).any():
        n = int(T.duplicated(["fold", "sid", "dn"]).sum())
        raise SystemExit(f"{n:,} repeated (fold, sid, dn) keys in the fold file; "
                         f"--folds-from would multiply rows on a join. Stopping.")

    print("-" * 96)
    print(f"total     {len(T):,} rows, {T.cell.nunique():,} held-out cells across "
          f"{T.fold.nunique()} folds, {T.dn.nunique():,} drugs")
    print(f"          every held-out cell appears in exactly one fold: yes")
    excl = specs[0][1].get("excluded_from_pool", [])
    if excl:
        print(f"          {len(excl)} cancer types excluded from the pool: {excl}")

    if a.dry_run:
        print("\n--dry-run: nothing written.")
        return

    run = start_run("lto-folds-from-frozen-splits", config=vars(a), root=a.out)
    p = run.dir / "lto_frozen_folds.csv"
    T.to_csv(p, index=False)
    (run.dir / "summary.txt").write_text(
        f"LTO fold file built from the frozen splits.\n"
        f"lto_folds_from_frozen_splits v{VERSION}\n\n"
        f"Splits: {[str(f) for f, _ in specs]}\n"
        f"Cell map: {cellmap} (named by the split files)\n"
        f"Response table: {a.resp} ({len(R):,} rows = n_working_pairs)\n\n"
        f"{len(T):,} rows over {T.fold.nunique()} folds "
        f"(seeds {sorted(T.fold.unique())}).\n"
        f"Per fold, the built pair and cell counts match the split files' own "
        f"n_test_pairs and n_test_cells exactly.\n"
        f"No cell line is held out in more than one fold, consistent with the "
        f"splits' claim that each eligible cancer type appears in exactly one fold.\n"
        f"Cancer types excluded from the pool: {excl}\n")
    log(run, f"{len(T):,} rows, {T.fold.nunique()} folds")
    finish_run(run, "ok", f"{len(T):,} rows across {T.fold.nunique()} LTO folds")
    print(f"\nfold file  {p}")
    print(f"\nNext, with the baselines:")
    print(f"  python baselines_protocol.py --features <table> \\")
    print(f"    --folds-from {p} --drop-unmatched \\")
    print(f"    --models linsvr,rbfsvr,mlp --out ~/cdr_paper")
    print("The baselines' feature table covers a different cohort, so expect rows to")
    print("drop. Whatever survives is the row set any comparison against")
    print("DeepFusionCDR's LTO result has to be made on, and the count must be stated.")


if __name__ == "__main__":
    main()
