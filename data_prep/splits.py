#!/usr/bin/env python3
"""
splits.py -- the four evaluation designs, in one place.

Put in  ~/cdr_paper/scripts/lib/.

Every script that evaluates a model imports its split from here, so CDR-Lite, the
additive baseline and anything added later are scored on exactly the same test rows
and can be compared pair by pair.

    from splits import make_split, describe
    tr, va, te = make_split(df, "lco", seed=42, cell_col="sanger_id",
                            drug_col="drug_id")

  lpo   leave pairs out. The split is applied to the list of measurements, so
        every cell line and every drug appears on both sides. This is what the
        original work did; it is reproduced here, not endorsed.

  lco   leave cell lines out. 20% of unique cell lines are drawn, and every
        measurement involving them goes to test. No test cell line appears
        anywhere in training.

  ldo   leave drugs out. The same, on drugs.

  lto   leave tissues out. Whole tissues held out. Needs a tissue label per cell
        line, passed in as a mapping.

For lco, ldo and lto the validation partition is also disjoint, drawn from the
training groups, so model selection never sees a test group either.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PROTOCOLS = ("lpo", "lco", "ldo", "lto")


def _group_split(groups: np.ndarray, seed: int, test_frac: float,
                 val_frac: float):
    """hold out whole groups, then hold out whole groups again for validation"""
    from sklearn.model_selection import train_test_split

    uniq = np.array(sorted(pd.unique(groups)))
    g_trval, g_te = train_test_split(uniq, test_size=test_frac,
                                     random_state=seed)
    g_tr, g_va = train_test_split(g_trval, test_size=val_frac,
                                  random_state=seed)
    s_te, s_va = set(g_te.tolist()), set(g_va.tolist())
    te = np.where(np.isin(groups, list(s_te)))[0]
    va = np.where(np.isin(groups, list(s_va)))[0]
    tr = np.where(~np.isin(groups, list(s_te | s_va)))[0]
    return tr, va, te


def make_split(df: pd.DataFrame, protocol: str, seed: int = 42,
               cell_col: str = "sanger_id", drug_col: str = "drug_id",
               tissue: pd.Series | None = None,
               test_frac: float = 0.2, val_frac: float = 0.1):
    """returns (train_idx, val_idx, test_idx) as integer position arrays"""
    protocol = protocol.lower()
    if protocol not in PROTOCOLS:
        raise SystemExit(f"protocol must be one of {PROTOCOLS}, got {protocol!r}")

    if protocol == "lpo":
        # identical to the published pipeline: split the list of measurements
        from sklearn.model_selection import train_test_split
        idx = np.arange(len(df))
        tr_val, te = train_test_split(idx, test_size=test_frac,
                                      random_state=seed)
        tr, va = train_test_split(tr_val, test_size=val_frac, random_state=seed)
        return tr, va, te

    if protocol == "lco":
        return _group_split(df[cell_col].astype(str).to_numpy(), seed,
                            test_frac, val_frac)

    if protocol == "ldo":
        return _group_split(df[drug_col].astype(str).to_numpy(), seed,
                            test_frac, val_frac)

    if tissue is None:
        raise SystemExit(
            "lto needs a tissue label for every cell line. Pass --tissue-map "
            "with a CSV holding a cell identifier column and a tissue column.")
    t = tissue.astype(str).to_numpy()
    if pd.isna(tissue).any():
        raise SystemExit(f"{int(pd.isna(tissue).sum()):,} rows have no tissue "
                         f"label; resolve them or drop them before splitting.")
    return _group_split(t, seed, test_frac, val_frac)


def describe(df, protocol, tr, va, te, cell_col="sanger_id",
             drug_col="drug_id", tissue=None) -> str:
    """the verification paragraph: what is actually held out"""
    out = [f"protocol {protocol.upper()}   "
           f"train {len(tr):,}  val {len(va):,}  test {len(te):,}"]

    for name, col in (("cell lines", cell_col), ("drugs", drug_col)):
        if col not in df.columns:
            continue
        a = set(df.iloc[tr][col].astype(str))
        b = set(df.iloc[te][col].astype(str))
        out.append(f"  {name:<12} {len(a | b):>6,} total   {len(a):>6,} in train   "
                   f"{len(b):>6,} in test   {len(a & b):>6,} in BOTH   "
                   f"{len(b - a):>5,} unseen at test")

    if tissue is not None:
        a = set(pd.Series(tissue).iloc[tr].astype(str))
        b = set(pd.Series(tissue).iloc[te].astype(str))
        out.append(f"  {'tissues':<12} {len(a | b):>6,} total   {len(a):>6,} in "
                   f"train   {len(b):>6,} in test   {len(a & b):>6,} in BOTH   "
                   f"{len(b - a):>5,} unseen at test")

    if protocol == "lpo":
        out.append("  LPO leaks by construction: nothing is unseen at test time. "
                   "That is the finding, not a defect of this script.")
    else:
        out.append("  the held-out groups appear nowhere in training or "
                   "validation.")
    return "\n".join(out)


def load_tissue_map(path: str, df: pd.DataFrame, cell_col: str) -> pd.Series:
    """read a CSV mapping cell identifier -> tissue, return one label per row"""
    m = pd.read_csv(path, dtype=str)
    low = {c.lower(): c for c in m.columns}
    key = next((low[c] for c in low
                if c in (cell_col.lower(), "sanger_id", "model_id", "cosmic_id",
                         "cell_name", "cell_line_name")), None)
    tis = next((low[c] for c in low
                if "tissue" in c or "tcga" in c or "cancer_type" in c
                or "site" in c), None)
    if not key or not tis:
        raise SystemExit(f"{path}: need a cell identifier column and a tissue "
                         f"column; found {list(m.columns)}")
    table = dict(zip(m[key].astype(str), m[tis].astype(str)))
    s = df[cell_col].astype(str).map(table)
    miss = int(s.isna().sum())
    if miss:
        print(f"  {miss:,} of {len(df):,} rows have no tissue label "
              f"(matched {key} against {cell_col})")
    return s
