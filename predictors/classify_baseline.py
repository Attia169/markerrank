#!/usr/bin/env python3
"""
classify_baseline.py -- the no-biology comparator for the classification task.

    python classify_baseline.py --labels <author_labels_1to5.csv>
    python classify_baseline.py --labels <...> --dry-run     # show columns only

The regression paper has the additive baseline. This is its classification twin,
so the claim covers both tasks rather than half of them.

For drug d on cell line c the score is

    s(d, c) = (how often drug d is sensitive) + (how often cell line c is
              sensitive) - (how often anything is sensitive)

fitted on the training partition only. It reads the label column and the two
identifier columns. No fingerprint, no omics, no structure. AUC only needs a
ranking, so no probability calibration is involved.

Reports AUC, AUPR on the sensitive class and AUPR on the resistant class, each
with a 2,000-resample interval, and prints the no-skill rate beside every AUPR
because at 1:10 the resistant class alone scores about 0.91.

Split 0.20 test / 0.10 validation, seed 42, matching the classification configs.
Writes only inside its own run folder.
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

CELL_HINTS = ("sanger_id", "model_id", "cosmic_id", "cell_name", "cell_id",
              "cell_line_name")
DRUG_HINTS = ("drug_id", "drug_name", "pubchem", "cid")
LAB_HINTS = ("label", "y", "sensitive", "response", "class", "label_resistant")


def pick(cols, hints):
    low = {c: c.lower() for c in cols}
    for h in hints:
        for c in cols:
            if low[c] == h:
                return c
    for h in hints:
        for c in cols:
            if h in low[c]:
                return c
    return None


def metrics(y, s):
    from sklearn.metrics import roc_auc_score, average_precision_score
    y = np.asarray(y, int)
    s = np.asarray(s, float)
    if len(np.unique(y)) < 2:
        return dict(auc=np.nan, aupr_sens=np.nan, aupr_res=np.nan)
    return dict(auc=float(roc_auc_score(y, s)),
                aupr_sens=float(average_precision_score(y, s)),
                aupr_res=float(average_precision_score(1 - y, -s)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True,
                    help="the label file for one ratio, e.g. author_labels_1to5.csv")
    ap.add_argument("--label-col", default=None)
    ap.add_argument("--features", default=None,
                    help="optional: restrict to pairs present in this feature "
                         "table, so the baseline is scored on exactly the rows "
                         "a model trained on those features could use")
    ap.add_argument("--sensitive-value", default=None,
                    help="the value in the label column that means SENSITIVE; "
                         "by default the rarer class is taken as sensitive")
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--protocol", default="lpo",
                    choices=["lpo", "lco", "ldo", "lto"],
                    help="lpo keeps the stratified pair split used for the "
                         "published comparison; lco/ldo/lto hold out whole "
                         "cell lines, drugs or tissues")
    ap.add_argument("--tissue-map", default=None)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=12345)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--root", default="~/cdr_paper")
    a = ap.parse_args()

    from sklearn.model_selection import train_test_split

    df = pd.read_csv(a.labels)
    ccol = pick(df.columns, CELL_HINTS)
    dcol = pick(df.columns, DRUG_HINTS)
    lcol = a.label_col or pick(df.columns, LAB_HINTS)

    print(f"label file  {a.labels}")
    print(f"            {len(df):,} rows   columns {list(df.columns)}")
    print(f"            cell={ccol}  drug={dcol}  label={lcol}")
    if not (ccol and dcol and lcol):
        raise SystemExit("could not identify the cell, drug and label columns. "
                         "Pass --label-col, and tell me the column names.")

    before = len(df)
    dup = int(df.duplicated([dcol, ccol]).sum())
    if dup:
        print(f"            label file has {dup:,} repeated drug-cell pairs; "
              f"keeping the first of each")
        df = df.drop_duplicates([dcol, ccol], keep="first").reset_index(drop=True)
    if a.features:
        fe = pd.read_csv(a.features, usecols=lambda c: c.lower() in
                         ("drug_id", "sanger_id", "model_id", "cosmic_id"),
                         dtype=str)
        fl = {c.lower(): c for c in fe.columns}
        fd, fc = fl.get("drug_id"), (fl.get("sanger_id") or fl.get("model_id"))
        if not fd or not fc:
            raise SystemExit(f"{a.features}: no drug_id/sanger_id columns to "
                             f"restrict on")
        have = set(zip(fe[fd].astype(str), fe[fc].astype(str)))
        keep = [t in have for t in zip(df[dcol].astype(str),
                                       df[ccol].astype(str))]
        print(f"            restricting to pairs present in the feature table: "
              f"{sum(keep):,} of {len(df):,} kept")
        df = df[keep].reset_index(drop=True)

    vc = df[lcol].value_counts()
    print(f"            label counts: {vc.to_dict()}")
    if a.sensitive_value is not None:
        sens_val = type(df[lcol].iloc[0])(a.sensitive_value)
    else:
        sens_val = vc.idxmin()          # the rarer class is the sensitive one
        print(f"            taking {sens_val!r} as SENSITIVE (the rarer class). "
              f"Override with --sensitive-value if that is wrong.")
    y = (df[lcol] == sens_val).astype(int).to_numpy()
    print(f"            sensitive {int(y.sum()):,} of {len(y):,} "
          f"({y.mean():.1%})")

    tis = None
    if a.protocol == "lpo":
        # unchanged from the runs used for the published comparison: a
        # stratified split of the pair list, so those results stay reproducible
        idx = np.arange(len(df))
        tr_val, te = train_test_split(idx, test_size=0.2,
                                      random_state=a.split_seed, stratify=y)
        tr, va = train_test_split(tr_val, test_size=0.1,
                                  random_state=a.split_seed,
                                  stratify=y[tr_val])
        split_text = (f"protocol LPO (stratified pair split)   train {len(tr):,}  "
                      f"val {len(va):,}  test {len(te):,}\n"
                      f"  every cell line and every drug may appear on both "
                      f"sides; that is the published protocol.")
    else:
        if a.protocol == "lto":
            if not a.tissue_map:
                raise SystemExit("--protocol lto needs --tissue-map")
            tis = load_tissue_map(a.tissue_map, df, ccol)
            keep = tis.notna().to_numpy()
            if not keep.all():
                print(f"  dropping {int((~keep).sum()):,} rows with no tissue "
                      f"label")
                df = df[keep].reset_index(drop=True)
                tis = tis[keep].reset_index(drop=True)
                y = y[keep]
        tr, va, te = make_split(df, a.protocol, a.split_seed, ccol, dcol, tis)
        split_text = describe(df, a.protocol, tr, va, te, ccol, dcol, tis)
    print()
    print(split_text)

    # printed in the same words the model's script uses, so the two dry-run logs
    # can be read side by side: if these two numbers differ, the two predictors
    # are not on the same rows and no comparison between them is meaningful
    print(f"\ntest rows {len(te):,}, sensitive {int(y[te].sum()):,} "
          f"({y[te].mean():.1%})")

    if len(np.unique(y[te])) < 2:
        raise SystemExit("the test partition has only one class under this "
                         "protocol; AUC is undefined. Try another seed.")

    if a.dry_run:
        print("\n--dry-run: the join and the split are checked above. Nothing "
              "was fitted and nothing was written.")
        return

    run = start_run(f"classify-baseline-{a.protocol}-{Path(a.labels).stem}",
                    config=dict(labels=a.labels, split_seed=a.split_seed,
                                protocol=a.protocol,
                                sensitive_value=str(sens_val)), root=a.root)
    (run.dir / "split.txt").write_text(split_text + "\n")
    log(run, f"train {len(tr):,}  val {len(va):,}  test {len(te):,}   "
             f"sensitive in test {int(y[te].sum()):,}")

    d = df[dcol].astype(str).to_numpy()
    c = df[ccol].astype(str).to_numpy()
    base = y[tr].mean()
    alpha = pd.Series(y[tr]).groupby(pd.Series(d[tr])).mean() - base
    beta = pd.Series(y[tr]).groupby(pd.Series(c[tr])).mean() - base
    score = (base
             + pd.Series(d[te]).map(alpha).fillna(0.0).to_numpy()
             + pd.Series(c[te]).map(beta).fillna(0.0).to_numpy())

    unseen_d = int((~pd.Series(d[te]).isin(alpha.index)).sum())
    unseen_c = int((~pd.Series(c[te]).isin(beta.index)).sum())
    log(run, f"test rows with an unseen drug {unseen_d:,}, "
             f"unseen cell line {unseen_c:,}")
    if unseen_d or unseen_c:
        log(run, "an unseen key contributes zero, so the score reduces to the "
                 "overall rate plus whichever effect survives")

    m = metrics(y[te], score)
    no_skill_sens = float(y[te].mean())
    no_skill_res = 1.0 - no_skill_sens

    rng = np.random.default_rng(a.boot_seed)
    n = len(te)
    boots = {k: [] for k in m}
    for _ in range(a.B):
        ix = rng.integers(0, n, n)
        r = metrics(y[te][ix], score[ix])
        for k, v in r.items():
            if np.isfinite(v):
                boots[k].append(v)
    ci = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
          for k, v in boots.items() if v}

    rows = []
    for k, label, floor in (("auc", "AUC", 0.5),
                            ("aupr_sens", "AUPR sensitive", no_skill_sens),
                            ("aupr_res", "AUPR resistant", no_skill_res)):
        lo, hi = ci.get(k, (np.nan, np.nan))
        rows.append(dict(metric=label, value=round(m[k], 4),
                         lo=round(lo, 4), hi=round(hi, 4),
                         no_skill=round(floor, 4),
                         above_no_skill=round(m[k] - floor, 4)))
        log(run, f"{label:<16} {m[k]:.4f} [{lo:.4f}, {hi:.4f}]   "
                 f"no-skill {floor:.4f}   above no-skill {m[k]-floor:+.4f}")

    out = pd.DataFrame({dcol: d[te], ccol: c[te]})
    out["y_true"] = y[te]
    out["y_pred"] = score
    (run.dir / "predictions").mkdir(exist_ok=True)
    out.to_csv(run.dir / "predictions" / "classify_baseline_test.csv", index=False)
    pd.DataFrame(rows).to_csv(run.dir / "metrics.csv", index=False)
    (run.dir / "summary.txt").write_text(
        pd.DataFrame(rows).to_string(index=False) + "\n\n"
        f"protocol {a.protocol.upper()}, {len(te):,} test rows, "
        f"{int(y[te].sum()):,} sensitive.\n"
        "The score is the training sensitivity rate of the drug plus that of the "
        "cell line, minus the overall rate. No features are read.\n"
        f"{a.B:,} resamples, seed {a.boot_seed}.\n")
    print("\n" + pd.DataFrame(rows).to_string(index=False))
    finish_run(run, "ok", f"{a.protocol.upper()} AUC {m['auc']:.4f} on {len(te):,} test rows")
    print(f"\nEverything is in {run.dir}")


if __name__ == "__main__":
    main()
