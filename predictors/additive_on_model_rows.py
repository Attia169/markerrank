#!/usr/bin/env python3
"""The additive baseline, scored on a model's own test rows.

Section 4.5 of the locked methodology requires the naive additive baseline on
identical test rows. The A1 run of 13 October fitted it on its own seed-42
split, which is the baseline's performance on the unified table but is not
row-matched to any model, so no difference may be taken against it.

This fixes that. It reads a run's test_predictions.csv, treats those pairs as
the test partition and everything else in the response file as training, fits

    yhat(d,c) = mu + alpha_d + beta_c

on the training rows alone, and scores it on exactly the model's rows. It then
reports the model and the baseline side by side and bootstraps the difference
on shared resamples.

Three checks run before any number is produced:

  * every test pair is present in the response file
  * the observed values in test_predictions.csv agree with the response file
  * the training and test partitions do not overlap

Writes one dated folder. Overwrites nothing.

    python3 -I additive_on_model_rows.py \\
        --pred ~/..../results_seed7/test_predictions.csv \\
        --ic50 ~/..../mydata/GDSC/IC50_GDSC2ONLY.pkl \\
        --unit cell
"""
import argparse
import json
import math
import os
import pickle
import sys
from datetime import date

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

SEED = 12345
B = 2000


def metrics(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    return {"PCC": float(pearsonr(y, p)[0]),
            "SCC": float(spearmanr(y, p)[0]),
            "RMSE": float(math.sqrt(np.mean((y - p) ** 2)))}


def fit_additive(tr_d, tr_c, tr_y):
    mu = float(np.mean(tr_y))
    dev = tr_y - mu
    alpha, beta = {}, {}
    for key, arr in (("d", tr_d), ("c", tr_c)):
        sums, cnts = {}, {}
        for k, v in zip(arr, dev):
            sums[k] = sums.get(k, 0.0) + v
            cnts[k] = cnts.get(k, 0) + 1
        tgt = alpha if key == "d" else beta
        for k in sums:
            tgt[k] = sums[k] / cnts[k]
    return mu, alpha, beta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True,
                    help="a run's test_predictions.csv")
    ap.add_argument("--ic50", required=True,
                    help="the response pickle that run was trained on")
    ap.add_argument("--unit", choices=["row", "cell"], default="cell",
                    help="the resampling unit: the held-out unit of the "
                         "protocol. cell for a cell-blind split, row for a "
                         "random pair split.")
    ap.add_argument("--out", default="results")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    pred_path = os.path.expanduser(a.pred)
    ic50_path = os.path.expanduser(a.ic50)
    for p in (pred_path, ic50_path):
        if not os.path.exists(p):
            print(f"not found: {p}")
            return 2

    print("=" * 72)
    print("additive baseline on a model's own test rows")
    print("=" * 72)

    with open(ic50_path, "rb") as f:
        IC50 = pickle.load(f)
    allrows = [(int(x[0]), int(x[1]), float(x[2])) for x in IC50]
    n_drugs = len({r[0] for r in allrows})
    n_cells = len({r[1] for r in allrows})
    print(f"\n  response file {os.path.basename(ic50_path)}: "
          f"{len(allrows):,} pairs, {n_drugs:,} drugs, {n_cells:,} cell lines")

    P = pd.read_csv(pred_path)
    print(f"  prediction file: {len(P):,} rows, columns {list(P.columns)}")

    low = {c.lower(): c for c in P.columns}
    def pick(cands, what):
        for c in cands:
            if c in low:
                return low[c]
        raise SystemExit(f"no {what} column in {list(P.columns)}")
    dcol = pick(["drug", "drug_index", "drug_id"], "drug")
    ccol = pick(["cell_line", "cell", "cell_index", "cell_line_index"], "cell")
    ycol = pick(["actual_ic50", "actual", "y_true", "label"], "observed")
    pcol = pick(["predicted_ic50", "predicted", "y_pred", "prediction"],
                "predicted")
    print(f"  using  drug={dcol}  cell={ccol}  observed={ycol}  "
          f"predicted={pcol}")

    lookup = {(d, c): y for d, c, y in allrows}

    # Do not trust the headers: try both assignments and keep the one that
    # actually joins. The released prediction files have them swapped.
    def build(dc, cc):
        return {(int(d), int(c)): (float(y), float(p))
                for d, c, y, p in zip(P[dc], P[cc], P[ycol], P[pcol])}
    cand_a = build(dcol, ccol)
    cand_b = build(ccol, dcol)
    hit_a = sum(1 for k in cand_a if k in lookup)
    hit_b = sum(1 for k in cand_b if k in lookup)
    if hit_b > hit_a:
        print(f"  COLUMN SWAP: '{dcol}' holds cell indices and '{ccol}' holds "
              f"drug indices; using them the other way round "
              f"({hit_b:,} pairs join against {hit_a:,}).")
        te_keys = cand_b
    else:
        te_keys = cand_a

    missing = [k for k in te_keys if k not in lookup]
    if missing:
        print(f"\n  {len(missing):,} of {len(te_keys):,} test pairs are not in "
              f"the response file. Wrong pairing; nothing scored.")
        for k in missing[:5]:
            print(f"      drug {k[0]}  cell {k[1]}")
        return 2
    gaps = [abs(lookup[k] - te_keys[k][0]) for k in te_keys]
    print(f"  every test pair found. Largest disagreement between the "
          f"prediction file's observed value and the response file: "
          f"{max(gaps):.2e}")
    if max(gaps) > 1e-4:
        print("  those should be identical. Nothing scored.")
        return 2

    tr = [(d, c, y) for d, c, y in allrows if (d, c) not in te_keys]
    print(f"  training {len(tr):,} pairs, test {len(te_keys):,} pairs, "
          f"overlap {len(allrows) - len(tr) - len(te_keys):,}")
    if a.dry_run:
        print("\n  dry run: joins check out, nothing fitted.")
        return 0

    mu, alpha, beta = fit_additive(np.array([r[0] for r in tr]),
                                   np.array([r[1] for r in tr]),
                                   np.array([r[2] for r in tr], float))

    keys = sorted(te_keys)
    y = np.array([te_keys[k][0] for k in keys])
    mdl = np.array([te_keys[k][1] for k in keys])
    base = np.array([mu + alpha.get(k[0], 0.0) + beta.get(k[1], 0.0)
                     for k in keys])
    cells = np.array([k[1] for k in keys])

    m_model = metrics(y, mdl)
    m_base = metrics(y, base)
    print("\n  " + "-" * 68)
    print(f"  {'':<12}{'PCC':>10}{'SCC':>10}{'RMSE':>10}")
    print(f"  {'model':<12}{m_model['PCC']:>10.4f}{m_model['SCC']:>10.4f}"
          f"{m_model['RMSE']:>10.4f}")
    print(f"  {'additive':<12}{m_base['PCC']:>10.4f}{m_base['SCC']:>10.4f}"
          f"{m_base['RMSE']:>10.4f}")

    rng = np.random.default_rng(SEED)
    if a.unit == "cell":
        units = np.unique(cells)
        idx_by_unit = {u: np.where(cells == u)[0] for u in units}
    else:
        units = np.arange(len(y))
    dp, dr = [], []
    for _ in range(B):
        if a.unit == "cell":
            draw = rng.choice(units, size=len(units), replace=True)
            sel = np.concatenate([idx_by_unit[u] for u in draw])
        else:
            sel = rng.choice(units, size=len(units), replace=True)
        yy = y[sel]
        if np.std(yy) == 0:
            continue
        dp.append(pearsonr(yy, mdl[sel])[0] - pearsonr(yy, base[sel])[0])
        dr.append(math.sqrt(np.mean((yy - mdl[sel]) ** 2))
                  - math.sqrt(np.mean((yy - base[sel]) ** 2)))
    dp, dr = np.array(dp), np.array(dr)
    lo_p, hi_p = np.percentile(dp, [2.5, 97.5])
    lo_r, hi_r = np.percentile(dr, [2.5, 97.5])
    res_p = "resolved" if lo_p * hi_p > 0 else "not resolved"
    res_r = "resolved" if lo_r * hi_r > 0 else "not resolved"
    print(f"\n  model minus additive, {B} resamples of the "
          f"{'cell line' if a.unit == 'cell' else 'row'}, seed {SEED}")
    print(f"    PCC   {m_model['PCC'] - m_base['PCC']:+.4f}  "
          f"[{lo_p:+.4f}, {hi_p:+.4f}]   {res_p}")
    print(f"    RMSE  {m_model['RMSE'] - m_base['RMSE']:+.4f}  "
          f"[{lo_r:+.4f}, {hi_r:+.4f}]   {res_r}")
    print("  " + "-" * 68)

    tag = os.path.basename(os.path.dirname(os.path.abspath(pred_path)))
    outdir = os.path.join(a.out,
                          f"ADDITIVE_on_model_rows_{tag}_{date.today()}")
    if os.path.exists(outdir):
        print(f"\n  {outdir} exists; printed above, nothing written.")
        return 0
    os.makedirs(outdir)
    with open(os.path.join(outdir, "metrics.json"), "w") as f:
        json.dump({"date": str(date.today()),
                   "pred_file": os.path.abspath(pred_path),
                   "ic50_file": os.path.abspath(ic50_path),
                   "n_train": len(tr), "n_test": len(keys),
                   "resample_unit": a.unit, "B": B, "seed": SEED,
                   "model": m_model, "additive": m_base,
                   "diff_PCC": m_model["PCC"] - m_base["PCC"],
                   "diff_PCC_interval": [float(lo_p), float(hi_p)],
                   "diff_RMSE": m_model["RMSE"] - m_base["RMSE"],
                   "diff_RMSE_interval": [float(lo_r), float(hi_r)]}, f,
                  indent=2)
    pd.DataFrame({"drug": [k[0] for k in keys], "cell": [k[1] for k in keys],
                  "y": y, "model": mdl, "additive": base}).to_csv(
        os.path.join(outdir, "paired_predictions.csv"), index=False)
    print(f"\n  written to {outdir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
