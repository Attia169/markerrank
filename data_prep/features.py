#!/usr/bin/env python3
"""
features.py -- load the prebuilt feature table and work out which columns are what.

Put in  ~/cdr_paper/scripts/lib/.

The table your SVM and MLP already read has three kinds of column: identifiers,
drug fingerprint bits, and cell-line expression PCA components (`cell_pc_*`), plus
the response. This module finds them by name so every script in the project reads
the table the same way.
"""

from __future__ import annotations

import re
import sys

import numpy as np
import pandas as pd

ID_NAMES = ("cosmic_id", "cell_name", "sanger_id", "model_id", "drug_id",
            "drug_name", "cell_line_name", "cell_id", "index", "unnamed: 0")
TARGETS = ("ln_ic50", "lnic50", "y", "response", "label")
DRUG_PAT = re.compile(r"^(fp|bit|morgan|ecfp|drug_fp|drug_bit|fpbit)[_\-]?\d+$", re.I)
CELL_PAT = re.compile(r"^(cell_pc|cellpc|pc|expr_pc|exp_pc)[_\-]?\d+$", re.I)


class Layout:
    def __init__(self, df: pd.DataFrame, target: str | None = None,
                 require_target: bool = True):
        cols = list(df.columns)
        low = {c: c.strip().lower() for c in cols}

        self.target = target
        if self.target is None:
            for c in cols:
                if low[c] in TARGETS:
                    self.target = c
                    break
        if self.target is None and require_target:
            raise SystemExit(
                "could not find the response column. Columns are:\n  "
                + ", ".join(cols[:40])
                + "\nPass it with --target")

        self.ids = [c for c in cols if low[c] in ID_NAMES]
        self.drug = [c for c in cols if DRUG_PAT.match(low[c])]
        self.cell = [c for c in cols if CELL_PAT.match(low[c])]

        known = set(self.ids) | set(self.drug) | set(self.cell)
        if self.target:
            known = known | {self.target}
        self.other = [c for c in cols if c not in known]

        # cell_pc_1, cell_pc_2 ... keep them in numeric order
        def num(c):
            m = re.search(r"(\d+)$", c)
            return int(m.group(1)) if m else 0

        self.drug.sort(key=num)
        self.cell.sort(key=num)

    def describe(self) -> str:
        out = [f"  response         {self.target or '(none - classification)'}",
               f"  identifiers      {len(self.ids):>5}   {self.ids}",
               f"  drug features    {len(self.drug):>5}   "
               f"{self.drug[:3]} ... {self.drug[-2:] if self.drug else ''}",
               f"  cell features    {len(self.cell):>5}   "
               f"{self.cell[:3]} ... {self.cell[-2:] if self.cell else ''}"]
        if self.other:
            shown = self.other[:12]
            out.append(f"  unclassified     {len(self.other):>5}   {shown}"
                       + (" ..." if len(self.other) > 12 else ""))
        return "\n".join(out)

    def matrix(self, df: pd.DataFrame, use_drug=True, use_cell=True,
               n_cell: int | None = None) -> np.ndarray:
        cols = []
        if use_drug:
            cols += self.drug
        if use_cell:
            cols += self.cell[:n_cell] if n_cell else self.cell
        if not cols:
            raise SystemExit("no feature columns selected")
        return df[cols].to_numpy(dtype=np.float32)


def load(path: str, target: str | None = None, verbose=True,
         require_target: bool = True):
    df = pd.read_csv(path)
    lay = Layout(df, target, require_target)
    if verbose:
        print(f"feature table   {path}")
        print(f"                {len(df):,} rows x {len(df.columns):,} columns")
        print(lay.describe())
        if lay.target:
            n_na = int(df[lay.target].isna().sum())
            if n_na:
                print(f"  WARNING: {n_na:,} rows have no response and will be "
                      f"dropped")
    if lay.target:
        df = df[df[lay.target].notna()].reset_index(drop=True)
    return df, lay


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python features.py <feature_table.csv> [target_column]")
        raise SystemExit(1)
    load(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
