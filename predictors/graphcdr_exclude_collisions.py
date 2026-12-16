#!/usr/bin/env python3
"""
graphcdr_exclude_collisions.py -- remove the rows GraphCDR's split could not keep apart.

GraphCDR's released split is a mask over a dense cell x drug matrix whose drug axis is
the PubChem `graph_key`. Two keys of 239 serve two `drug_id`s each, so those columns
hold two compounds, and `y_dense[cell, key] = y` keeps only the later assignment
wherever a cell line was screened under both. 811 measurements are lost that way,
before any training happens.

Predictions on those columns cannot be attributed to one compound, so they are removed
rather than reported. This finds them from the run's own pairs_used.csv and writes a
cleaned prediction file, with every count the methods section needs.

    python graphcdr_exclude_collisions.py \\
      --pairs ~/MSY_Share/Table1/GDSC2/GraphCDR/results/reg_20260929_105258/pairs_used.csv \\
      --pred  ~/cdr_paper/runs/R032_2026-10-07_recover-ids-GraphCDR/predictions/GraphCDR_test_recovered.csv \\
      --out   ~/cdr_paper --dry-run

Read-only on its inputs. Writes one prediction file and one summary, and only when the
checks pass.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE / "lib", HERE.parent / "scripts" / "lib"):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))
try:
    from runlog import start_run, finish_run, log
except ImportError:
    print("WARNING: runlog not importable; writing to the current directory with no "
          "run id. Searched " + ", ".join(str(p) for p in
                                          (HERE, HERE / "lib",
                                           HERE.parent / "scripts" / "lib")))

    def start_run(name, config=None, root=None):
        class R:
            id, dir = "R000", Path(".")
        return R()

    def finish_run(*a, **k):
        pass

    def log(run, m):
        print(m, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True,
                    help="pairs_used.csv from the GraphCDR run, which carries "
                         "graph_key and drug_id")
    ap.add_argument("--pred", required=True,
                    help="the recovered prediction file (drug_id, sanger_id, y_true, "
                         "y_pred)")
    ap.add_argument("--out", default="~/cdr_paper")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    X = os.path.expanduser
    P = pd.read_csv(X(a.pairs))
    for c in ("graph_key", "drug_id", "sanger_id"):
        if c not in P.columns:
            raise SystemExit(f"{a.pairs} has no {c!r} column; columns are "
                             f"{list(P.columns)}")
    Q = pd.read_csv(X(a.pred))
    for c in ("drug_id", "sanger_id", "y_true", "y_pred"):
        if c not in Q.columns:
            raise SystemExit(f"{a.pred} has no {c!r} column; columns are "
                             f"{list(Q.columns)}")

    print(f"pairs_used  {len(P):,} rows, {P.graph_key.nunique():,} graph keys, "
          f"{P.drug_id.nunique():,} drug ids")
    print(f"predictions {len(Q):,} rows, {Q.drug_id.nunique():,} drug ids, "
          f"{Q.sanger_id.nunique():,} cell lines")

    # which graph keys serve more than one compound
    per_key = P.groupby("graph_key").drug_id.nunique()
    bad_keys = per_key[per_key > 1].index
    bad_ids = sorted(int(x) for x in
                 P.loc[P.graph_key.isin(bad_keys), "drug_id"].unique())
    affected_pairs = int(P.graph_key.isin(bad_keys).sum())

    # how many measurements the dense assignment actually overwrote
    slots = (P[P.graph_key.isin(bad_keys)]
             .groupby(["sanger_id", "graph_key"]).size())
    collisions = int((slots - 1).clip(lower=0).sum())
    double_slots = int((slots > 1).sum())

    print(f"\ngraph keys serving more than one drug id : {len(bad_keys):,} of "
          f"{len(per_key):,}")
    print(f"  drug ids on those keys                 : {bad_ids}")
    print(f"  pairs sitting on those keys            : {affected_pairs:,}")
    print(f"  cell x key slots holding two measurements: {double_slots:,}")
    print(f"  measurements silently overwritten      : {collisions:,}")

    if len(bad_keys) == 0:
        print("\nNo collisions, so nothing to exclude. Stopping without writing.")
        return

    drop = Q.drug_id.isin(bad_ids)
    kept = Q[~drop].reset_index(drop=True)
    print(f"\npredictions on colliding keys          : {int(drop.sum()):,} "
          f"({drop.mean():.2%})")
    print(f"  compounds removed                    : "
          f"{sorted(int(x) for x in Q.loc[drop, 'drug_id'].unique())}")
    print(f"  cell lines touched                   : "
          f"{Q.loc[drop, 'sanger_id'].nunique():,}")
    print(f"rows remaining                         : {len(kept):,}  "
          f"{kept.drug_id.nunique():,} drugs, {kept.sanger_id.nunique():,} cells")

    if kept.duplicated(["drug_id", "sanger_id"]).any():
        n = int(kept.duplicated(["drug_id", "sanger_id"]).sum())
        raise SystemExit(f"{n:,} repeated (drug_id, sanger_id) pairs remain, so the "
                         f"key does not identify a row; stopping rather than writing "
                         f"a file that will multiply rows in a join")

    if a.dry_run:
        print("\n--dry-run: nothing written.")
        return

    run = start_run("graphcdr-exclude-collisions", config=vars(a), root=a.out)
    (run.dir / "predictions").mkdir(exist_ok=True)
    out = run.dir / "predictions" / "GraphCDR_pairsplit_clean.csv"
    kept.to_csv(out, index=False)
    (run.dir / "summary.txt").write_text(
        "GraphCDR pair-split predictions, columns that two compounds share removed.\n\n"
        f"The released split masks a dense cell x drug matrix indexed by PubChem\n"
        f"graph_key. {len(bad_keys)} of {len(per_key)} keys serve two drug_ids each\n"
        f"(ids {bad_ids}), so {affected_pairs:,} pairs sit on a shared column and\n"
        f"{collisions:,} measurements are overwritten before training.\n\n"
        f"Predictions on those columns cannot be attributed to one compound, so\n"
        f"{int(drop.sum()):,} of {len(Q):,} rows ({drop.mean():.2%}) are excluded.\n"
        f"{len(kept):,} rows remain: {kept.drug_id.nunique():,} compounds, "
        f"{kept.sanger_id.nunique():,} cell lines.\n"
        f"(drug_id, sanger_id) identifies a row uniquely in what remains.\n")
    log(run, f"kept {len(kept):,} of {len(Q):,} rows")
    finish_run(run, "ok", f"{len(kept):,} rows kept, {int(drop.sum()):,} excluded")
    print(f"\nEverything is in {run.dir}")


if __name__ == "__main__":
    main()
