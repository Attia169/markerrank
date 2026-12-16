#!/usr/bin/env python3
"""
additive_baseline.py -- step 5. The predictor that reads no biology.

    python additive_baseline.py --features <svm_training_matrix.csv>

For drug d on cell line c:

    y(d, c) = mu + alpha_d + beta_c

mu is the mean response over training rows, alpha_d the mean deviation of drug d
from mu over those rows, beta_c the same for cell line c. A key never seen in
training contributes zero.

It opens the response column and the two identifier columns. No feature matrix,
no molecular structure, no omics. If it comes close to a multi-omics transformer,
that is the finding.

The split is the same 0.20 test / 0.10 validation with the same seed as
ablate_baselines.py and cdrlite.py, computed on the same table, so the test rows
are identical and the three are directly comparable pair by pair.

Two controls run automatically:
  * fitted on ALL rows including test -- must score higher than the honest fit,
    confirming the reported figure is the conservative one
  * responses shuffled, refitted, rescored -- must return a correlation near zero,
    confirming nothing leaks through the procedure

Writes only inside its own run folder. Seconds, not minutes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE / "lib", HERE.parent / "scripts" / "lib"):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from features import load as load_features            # noqa: E402
from splits import make_split, describe, load_tissue_map   # noqa: E402

try:
    from runlog import start_run, finish_run, log
except ImportError:
    def start_run(name, config=None, root=None):
        class R:
            id, dir = "R000", Path(".")
        print("[runlog not found - writing to the current folder]")
        return R()

    def finish_run(*a, **k):
        pass

    def log(run, m):
        print(m, flush=True)


def metrics(y, p):
    from scipy.stats import pearsonr, spearmanr
    y, p = np.asarray(y, float), np.asarray(p, float)
    return dict(pcc=float(pearsonr(y, p)[0]), scc=float(spearmanr(y, p)[0]),
                rmse=float(np.sqrt(np.mean((y - p) ** 2))))


def fit_predict(train: pd.DataFrame, score: pd.DataFrame, dcol, ccol, ycol):
    mu = float(train[ycol].mean())
    alpha = (train.groupby(dcol)[ycol].mean() - mu)
    resid = train[ycol] - mu - train[dcol].map(alpha).fillna(0.0)
    beta = resid.groupby(train[ccol]).mean()
    pred = (mu
            + score[dcol].map(alpha).fillna(0.0).to_numpy()
            + score[ccol].map(beta).fillna(0.0).to_numpy())
    return pred, mu, alpha, beta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--target", default=None)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--protocol", default="lpo",
                    choices=["lpo", "lco", "ldo", "lto"])
    ap.add_argument("--tissue-map", default=None)
    ap.add_argument("--root", default="~/cdr_paper")
    a = ap.parse_args()

    df, lay = load_features(a.features, a.target)
    dcol = next((c for c in lay.ids if c.lower() == "drug_id"), None)
    ccol = next((c for c in lay.ids
                 if c.lower() in ("sanger_id", "model_id", "cosmic_id")), None)
    if not dcol or not ccol:
        raise SystemExit(f"need a drug and a cell identifier; found {lay.ids}")
    ycol = lay.target
    print(f"drug key {dcol}   cell key {ccol}   response {ycol}")

    tis = None
    if a.protocol == "lto":
        if not a.tissue_map:
            raise SystemExit("--protocol lto needs --tissue-map")
        tis = load_tissue_map(a.tissue_map, df, ccol)
        keep = tis.notna().to_numpy()
        if not keep.all():
            print(f"  dropping {int((~keep).sum()):,} rows with no tissue label")
            df = df[keep].reset_index(drop=True)
            tis = tis[keep].reset_index(drop=True)
    tr, va, te = make_split(df, a.protocol, a.split_seed, ccol, dcol, tis)
    split_text = describe(df, a.protocol, tr, va, te, ccol, dcol, tis)
    print()
    print(split_text)

    run = start_run(f"additive-baseline-{a.protocol}",
                    config=dict(features=a.features, split_seed=a.split_seed,
                                protocol=a.protocol, drug_key=dcol,
                                cell_key=ccol), root=a.root)
    (run.dir / "split.txt").write_text(split_text + "\n")
    log(run, f"{len(df):,} pairs   train {len(tr):,}  val {len(va):,}  "
             f"test {len(te):,}")

    train, test = df.iloc[tr], df.iloc[te]
    y_te = test[ycol].to_numpy(float)

    pred, mu, alpha, beta = fit_predict(train, test, dcol, ccol, ycol)
    m = metrics(y_te, pred)
    log(run, f"honest fit      PCC {m['pcc']:.4f}  SCC {m['scc']:.4f}  "
             f"RMSE {m['rmse']:.4f}")
    log(run, f"                mu {mu:.4f}   {len(alpha):,} drug effects   "
             f"{len(beta):,} cell effects")

    unseen_d = int((~test[dcol].isin(alpha.index)).sum())
    unseen_c = int((~test[ccol].isin(beta.index)).sum())
    log(run, f"                test rows with an unseen drug {unseen_d:,}, "
             f"unseen cell line {unseen_c:,}")
    if unseen_c or unseen_d:
        log(run, "                an unseen key contributes zero, so under this "
                 "protocol the predictor collapses toward the global mean plus "
                 "whichever effect survives")

    out = test[lay.ids].copy()
    out["y_true"] = y_te
    out["y_pred"] = pred
    (run.dir / "predictions").mkdir(exist_ok=True)
    out.to_csv(run.dir / "predictions" / "additive_test.csv", index=False)

    # control 1: fit on everything, including the test rows
    p_all, *_ = fit_predict(df, test, dcol, ccol, ycol)
    m_all = metrics(y_te, p_all)
    log(run, f"control: fit on all rows   PCC {m_all['pcc']:.4f}  "
             f"({'higher, as it must be' if m_all['pcc'] > m['pcc'] else 'NOT higher - investigate'})")

    # control 2: shuffle the responses, refit, rescore
    rng = np.random.default_rng(a.split_seed)
    sh = df.copy()
    sh[ycol] = rng.permutation(sh[ycol].to_numpy())
    p_sh, *_ = fit_predict(sh.iloc[tr], sh.iloc[te], dcol, ccol, ycol)
    m_sh = metrics(sh.iloc[te][ycol].to_numpy(float), p_sh)
    log(run, f"control: shuffled response PCC {m_sh['pcc']:+.4f}  "
             f"({'near zero, as it must be' if abs(m_sh['pcc']) < 0.05 else 'NOT near zero - investigate'})")

    tab = pd.DataFrame([dict(fit="honest (train only)", **m),
                        dict(fit="control: all rows", **m_all),
                        dict(fit="control: shuffled", **m_sh)])
    tab.to_csv(run.dir / "metrics.csv", index=False)
    (run.dir / "summary.txt").write_text(
        tab.to_string(index=False) + "\n\n"
        f"protocol {a.protocol.upper()}, test rows {len(te):,}, identical to "
        f"CDR-Lite under the same protocol (same table, same split seed "
        f"{a.split_seed}).\n"
        "This predictor reads only the response column and the two identifier "
        "columns.\n")
    print("\n" + tab.to_string(index=False))
    finish_run(run, "ok", f"{a.protocol.upper()} PCC {m['pcc']:.4f} on {len(te):,} test rows")
    print(f"\nEverything is in {run.dir}")


if __name__ == "__main__":
    main()
