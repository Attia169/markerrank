#!/usr/bin/env python3
"""A1: the additive baseline, recomputed on the unified table.

Run-order item 8 of METHODOLOGY-LOCKED-2026-10-05. The earlier figures
(PCC 0.8896, SCC 0.8589, RMSE 1.2416) came from the 203,073-pair intermediate
and are superseded; this produces their replacement on pairs_trainable.csv.

What it does, in order:

  1. reads the table and PRINTS which column it took for drug, cell and
     response, before computing anything, so a wrong guess is visible
  2. partitions 80/20 at random over pairs, seed 42, matching the reference
     protocol
  3. fits mu + alpha_d + beta_c on the training rows only
  4. scores PCC, SCC and RMSE on the test rows
  5. computes the same thing a second time through a completely separate
     implementation that shares only the input file, and reports whether the
     two agree to four decimal places
  6. runs the two controls: fit on all rows including test, and shuffled
     responses

Writes one dated folder under results/. Overwrites nothing, deletes nothing.
If the folder already exists it stops rather than writing into it.

Run:  python3 a1_additive_unified.py <path to pairs_trainable.csv>
"""
import json
import math
import os
import sys
from datetime import date

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

SEED = 42
TEST_FRAC = 0.20

DRUG_HINTS = ["drug_id", "drug", "drug_name", "dn", "DRUG_ID", "drugid"]
CELL_HINTS = ["model_id", "sanger_id", "sid", "cell_line", "cell", "cosmic_id",
              "CELL_LINE_NAME", "cell_id"]
RESP_HINTS = ["ln_ic50", "LN_IC50", "lnic50", "y", "response", "ic50",
              "IC50_PUBLISHED", "value"]


def pick(cols, hints, what):
    low = {c.lower(): c for c in cols}
    for h in hints:
        if h.lower() in low:
            return low[h.lower()]
    for h in hints:
        for c in cols:
            if h.lower() in c.lower():
                return c
    raise SystemExit(
        f"\nCould not find a {what} column.\nColumns present: {list(cols)}\n"
        f"Edit the hint list at the top of this script and run it again.")


def metrics(y, yhat):
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    pcc = float(pearsonr(y, yhat)[0])
    scc = float(spearmanr(y, yhat)[0])
    rmse = float(math.sqrt(float(np.mean((y - yhat) ** 2))))
    return {"PCC": pcc, "SCC": scc, "RMSE": rmse}


# ---------------------------------------------------------------- impl A
def fit_predict_pandas(tr, te, d, c, y):
    mu = tr[y].mean()
    alpha = tr.groupby(d)[y].mean() - mu
    beta = tr.groupby(c)[y].mean() - mu
    a = te[d].map(alpha).fillna(0.0).to_numpy()
    b = te[c].map(beta).fillna(0.0).to_numpy()
    return mu + a + b


# ---------------------------------------------------------------- impl B
def fit_predict_plain(tr_rows, te_rows):
    """Pure python over lists of (drug, cell, y). Shares no code with impl A."""
    total = 0.0
    n = 0
    for _, _, v in tr_rows:
        total += v
        n += 1
    mu = total / n

    ds, dn, cs, cn = {}, {}, {}, {}
    for dk, ck, v in tr_rows:
        ds[dk] = ds.get(dk, 0.0) + (v - mu)
        dn[dk] = dn.get(dk, 0) + 1
        cs[ck] = cs.get(ck, 0.0) + (v - mu)
        cn[ck] = cn.get(ck, 0) + 1
    alpha = {k: ds[k] / dn[k] for k in ds}
    beta = {k: cs[k] / cn[k] for k in cs}

    out = []
    for dk, ck, _ in te_rows:
        out.append(mu + alpha.get(dk, 0.0) + beta.get(ck, 0.0))
    return out


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    path = argv[1]
    if not os.path.exists(path):
        print(f"not found: {path}")
        return 2

    outdir = os.path.join("results", f"A1_additive_unified_{date.today()}")
    if os.path.exists(outdir):
        print(f"\n{outdir} already exists. Nothing written.")
        print("Rename or move it if you mean to run again.")
        return 1

    print("=" * 70)
    print("A1  additive baseline on the unified table")
    print("=" * 70)

    df = pd.read_csv(path)
    print(f"\n  file   {path}")
    print(f"  rows   {len(df):,}")
    print(f"  cols   {list(df.columns)}")

    d = pick(df.columns, DRUG_HINTS, "drug")
    c = pick(df.columns, CELL_HINTS, "cell line")
    y = pick(df.columns, RESP_HINTS, "response")
    print(f"\n  drug column      {d}")
    print(f"  cell column      {c}")
    print(f"  response column  {y}")
    print(f"\n  distinct drugs   {df[d].nunique():,}")
    print(f"  distinct cells   {df[c].nunique():,}")
    print(f"  response mean    {df[y].mean():.4f}   sd {df[y].std():.4f}")

    df = df[[d, c, y]].dropna().reset_index(drop=True)
    print(f"  rows after dropping nulls in those three columns  {len(df):,}")

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(df))
    ntest = int(round(TEST_FRAC * len(df)))
    te_idx, tr_idx = perm[:ntest], perm[ntest:]
    tr, te = df.iloc[tr_idx], df.iloc[te_idx]
    print(f"\n  random pair split, seed {SEED}: "
          f"{len(tr):,} train, {len(te):,} test")

    # ---- implementation A
    pa = fit_predict_pandas(tr, te, d, c, y)
    ma = metrics(te[y], pa)

    # ---- implementation B
    tr_rows = list(zip(tr[d].tolist(), tr[c].tolist(), tr[y].tolist()))
    te_rows = list(zip(te[d].tolist(), te[c].tolist(), te[y].tolist()))
    pb = fit_predict_plain(tr_rows, te_rows)
    mb = metrics(te[y], pb)

    agree = all(round(ma[k], 4) == round(mb[k], 4) for k in ma)

    print("\n  " + "-" * 66)
    print("  THE FIGURES")
    print("  " + "-" * 66)
    print(f"    implementation A   PCC {ma['PCC']:.4f}   "
          f"SCC {ma['SCC']:.4f}   RMSE {ma['RMSE']:.4f}")
    print(f"    implementation B   PCC {mb['PCC']:.4f}   "
          f"SCC {mb['SCC']:.4f}   RMSE {mb['RMSE']:.4f}")
    print(f"    agree to four decimal places: {agree}")

    # ---- control 1: fit on everything, test rows included
    pall = fit_predict_pandas(df, te, d, c, y)
    mall = metrics(te[y], pall)

    # ---- control 2: shuffled responses, refit, rescore
    sh = df.copy()
    sh[y] = sh[y].to_numpy()[np.random.default_rng(SEED + 1)
                             .permutation(len(sh))]
    shtr, shte = sh.iloc[tr_idx], sh.iloc[te_idx]
    psh = fit_predict_pandas(shtr, shte, d, c, y)
    msh = metrics(shte[y], psh)

    print("\n  " + "-" * 66)
    print("  CONTROLS")
    print("  " + "-" * 66)
    print(f"    fit on all rows incl. test   PCC {mall['PCC']:.4f}   "
          f"RMSE {mall['RMSE']:.4f}")
    print(f"      higher than the reported figure: "
          f"{mall['PCC'] > ma['PCC']}  (must be True)")
    print(f"    responses shuffled           PCC {msh['PCC']:.4f}   "
          f"RMSE {msh['RMSE']:.4f}")
    print(f"      near zero: {abs(msh['PCC']) < 0.05}  (must be True)")

    os.makedirs(outdir)
    rec = {
        "task": "A1 additive baseline, unified table",
        "date": str(date.today()),
        "input_file": os.path.abspath(path),
        "rows_in_file": int(len(df)),
        "columns_used": {"drug": d, "cell": c, "response": y},
        "n_drugs": int(df[d].nunique()),
        "n_cells": int(df[c].nunique()),
        "protocol": "random pair split, 80/20",
        "seed": SEED,
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "implementation_A": ma,
        "implementation_B": mb,
        "implementations_agree_4dp": bool(agree),
        "control_fit_on_all": mall,
        "control_shuffled": msh,
        "supersedes": "PCC 0.8896 / SCC 0.8589 / RMSE 1.2416 on the "
                      "203,073-pair intermediate",
    }
    with open(os.path.join(outdir, "metrics.json"), "w") as f:
        json.dump(rec, f, indent=2)
    pd.DataFrame({
        d: te[d].to_numpy(), c: te[c].to_numpy(),
        "y_true": te[y].to_numpy(), "y_pred": np.asarray(pa),
    }).to_csv(os.path.join(outdir, "test_predictions.csv"), index=False)
    with open(os.path.join(outdir, "status.txt"), "w") as f:
        f.write("A1 additive baseline on the unified table, "
                f"{date.today()}\ncomplete\n")

    print(f"\n  written to {outdir}/")
    print("    metrics.json, test_predictions.csv, status.txt")
    print("\n" + "=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
