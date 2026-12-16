#!/usr/bin/env python3
"""
cellblind_table.py -- the cell-blind regression table, every model on identical rows.

Four predictors now exist on the same four phaseA folds: DeepFusionCDR, CDR-Lite,
and the SVM and MLP from the matched-folds run. This joins them, reports PCC, SCC and
RMSE per fold and averaged, and puts a paired interval on every difference against
DeepFusionCDR.

    python cellblind_table.py \\
      --cdrlite ~/cdr_paper/runs/R022_2026-10-06_cdrlite-biomarker/cdrlite_phaseA_predictions.csv.gz \\
      --baselines ~/cdr_paper/runs/R033_2026-10-07_baselines-matched-folds/predictions \\
      --out ~/cdr_paper

Rows are the intersection of what every predictor covers, so nothing is compared
across different measurements. The count that survives is printed and belongs in the
caption.

Resampling is over CELL LINES within each fold, identically for every predictor, so
the shared movement cancels in a difference. 2,000 resamples, seed 12345, the values
used everywhere else in this project. A difference is resolved when its own interval
excludes zero.

CDR-Lite is reported as the mean over its seeds of each seed's metric, not the metric
of the averaged prediction, because the published DeepFusionCDR column is one run.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())


def pcc(y, p):
    y = y - y.mean()
    p = p - p.mean()
    d = np.sqrt((y * y).sum() * (p * p).sum())
    return float((y * p).sum() / d) if d else np.nan


def scc(y, p):
    from scipy.stats import rankdata
    return pcc(rankdata(y), rankdata(p))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


METRICS = {"PCC": pcc, "SCC": scc, "RMSE": rmse}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cdrlite", required=True,
                    help="cdrlite_phaseA_predictions.csv.gz from R022")
    ap.add_argument("--baselines", required=True, action="append",
                    help="a predictions/ folder holding *_matched_folds.csv; give it "
                         "more than once to join several runs, for example the "
                         "baselines run and the DeepTTA run")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--dedup", action="store_true",
                    help="keep the first row of a repeated (fold, cell, drug) "
                         "key instead of stopping; the count is reported")
    ap.add_argument("--drop-y-mismatch", action="store_true",
                    help="a prediction file whose recorded response disagrees with "
                         "the fold file is on a different measurement under the same "
                         "label. By default that stops the run. With this flag the "
                         "disagreeing rows are dropped instead and the count is "
                         "reported in the output, which belongs in the caption.")
    ap.add_argument("--fold-models", default=None,
                    help="comma-separated predictor columns to carry over from the "
                         "fold file, for example 'TissueMean,GradBoost,Ridge'. "
                         "DeepFusionCDR is always included when present.")
    ap.add_argument("--all-fold-models", action="store_true",
                    help="carry over every predictor column the fold file holds")
    ap.add_argument("--list-fold-models", action="store_true",
                    help="print the predictor columns the fold file holds and stop")
    ap.add_argument("--out", default=None, help="write the report here too")
    a = ap.parse_args()

    X = os.path.expanduser
    W = pd.read_csv(X(a.cdrlite))
    W["sid"] = W.sid.astype(str)
    W["dn"] = W.dn.astype(str)
    W["fold"] = W.fold.astype(int)
    seeds = sorted([c for c in W.columns if re.fullmatch(r"CDR-Lite_seed\d+", c)],
                   key=lambda c: int(c.rsplit("seed", 1)[1]))

    # The fold file carries more predictors than DeepFusionCDR -- the phaseA run
    # scored eight of them on these same rows. They were dropped here by an early
    # choice of mine, not by anything about the data.
    key_cols = {"fold", "sid", "dn", "y", "drug", "cell", "CDR-Lite"}
    available = [c for c in W.columns if c not in key_cols and c not in seeds]
    if a.list_fold_models:
        print("predictors present in the fold file:")
        for c in available:
            print(f"  {c}")
        return
    if a.all_fold_models:
        carry = list(available)
    else:
        want = [s.strip() for s in (a.fold_models or "").split(",") if s.strip()]
        unknown = [w for w in want if w not in W.columns]
        if unknown:
            raise SystemExit(
                f"not in the fold file: {unknown}\navailable: {available}")
        carry = (["DeepFusionCDR"] if "DeepFusionCDR" in W.columns else []) + \
                [w for w in want if w != "DeepFusionCDR"]

    T = W[["fold", "sid", "dn", "y"] + carry + seeds].copy()
    print(f"CDR-Lite file: {len(T):,} rows, "
          f"folds {[int(x) for x in sorted(T.fold.unique())]}, "
          f"{len(seeds)} seeds")
    print(f"from the fold file: {', '.join(carry) if carry else '(none)'}")

    found = []
    for d in a.baselines:
        bdir = Path(X(d))
        hits = sorted(bdir.glob("*_matched_folds.csv"))
        if not hits:
            raise SystemExit(f"no *_matched_folds.csv in {bdir}")
        found += hits
    names = [f.stem.replace("_matched_folds", "") for f in found]
    if len(set(names)) != len(names):
        raise SystemExit(
            f"two folders carry a prediction file with the same model name "
            f"({names}); one would silently overwrite the other in the join")
    print(f"prediction files: {', '.join(names)}")
    for f in found:
        name = f.stem.replace("_matched_folds", "")
        B = pd.read_csv(f)
        dcol = next(c for c in B.columns if c.lower() == "drug_name")
        ccol = next(c for c in B.columns if c.lower() == "sanger_id")
        B["sid"] = B[ccol].astype(str)
        B["dn"] = B[dcol].map(norm)
        B["fold"] = B.fold.astype(int)
        ycol = next((c for c in B.columns if c.lower() in ("y_true", "y")), None)
        keep = ["fold", "sid", "dn", "y_pred"] + ([ycol] if ycol else [])
        B = B[keep].rename(columns={"y_pred": name,
                                    **({ycol: "_y_" + name} if ycol else {})})
        key = ["fold", "sid", "dn"]
        dl, dr = int(T.duplicated(key).sum()), int(B.duplicated(key).sum())
        if dl or dr:
            msg = (f"\n{name}: the key {key} does not identify a row uniquely "
                   f"({dl} duplicates on the left, {dr} on the right). Joining would "
                   f"multiply rows and every number after it would be wrong.")
            if not a.dedup:
                raise SystemExit(
                    msg + "\nUsually this means one drug name maps to two drug ids. "
                          "Check which, then re-run with --dedup to keep the first "
                          "of each and have the count reported in the output.")
            print(msg + f"\n  --dedup given: keeping the first of each")
            T = T.drop_duplicates(key, keep="first")
            B = B.drop_duplicates(key, keep="first")
        before = len(T)
        T = T.merge(B, on=key, how="inner")
        print(f"  joined {name:<8} {len(B):,} rows -> {len(T):,} in common "
              f"(was {before:,})")
        if len(T) > before:
            raise SystemExit("the join grew the table, which cannot be right; "
                             "stopping rather than reporting it")

    # Row identity, checked rather than assumed. Each prediction file carries the
    # response it was scored against. If that disagrees with the response the fold
    # file recorded, the two files describe different measurements under the same
    # (fold, cell, drug name) label, and every number below would be a comparison
    # between a prediction for one measurement and the truth of another.
    ycols = [c for c in T.columns if c.startswith("_y_")]
    y_note = None
    if ycols:
        bad = np.zeros(len(T), dtype=bool)
        print("\nrow identity (recorded response vs the fold file):")
        for c in ycols:
            d = np.abs(T[c].to_numpy(float) - T.y.to_numpy(float))
            m = d > 1e-9
            bad |= m
            print(f"  {c[3:]:<14}{int(m.sum()):>8,} rows disagree   "
                  f"largest gap {float(d.max()):.2e}")
        nb = int(bad.sum())
        if nb:
            msg = (f"{nb:,} of {len(T):,} rows ({nb/len(T):.2%}) are not the same "
                   f"measurement in every file.")
            if not a.drop_y_mismatch:
                raise SystemExit(
                    "\n" + msg +
                    "\nStopping. These rows would compare one model's prediction for "
                    "one measurement against another model's truth for a different "
                    "one.\nFix the source run, or re-run with --drop-y-mismatch to "
                    "report the table on the agreeing rows only.")
            T = T[~bad].reset_index(drop=True)
            y_note = (f"{nb:,} rows dropped because the prediction files did not "
                      f"agree on which measurement the (fold, cell, drug) label "
                      f"refers to; {len(T):,} rows remain.")
            print(f"  --drop-y-mismatch given: {y_note}")
        else:
            y_note = ("every prediction file agrees with the fold file on the "
                      "response, so the rows are identical measurements, verified.")
            print("  " + y_note)
        T = T.drop(columns=ycols)

    models = [c for c in T.columns
              if c not in ("fold", "sid", "dn", "y") and c not in seeds]
    print(f"\nrows compared: {len(T):,}   "
          f"cells {T.sid.nunique():,}   drugs {T.dn.nunique():,}")
    print(f"models: {models} plus CDR-Lite over {len(seeds)} seeds\n")

    folds = sorted(T.fold.unique())
    rng = np.random.default_rng(a.seed)

    # one resample of cell lines per fold, shared by every predictor
    draws = {}
    for f in folds:
        cells = np.array(sorted(T.sid[T.fold == f].unique()))
        idx = rng.integers(0, len(cells), size=(a.B, len(cells)))
        mult = np.zeros((a.B, len(cells)), dtype=np.float32)
        np.add.at(mult, (np.repeat(np.arange(a.B), len(cells)), idx.ravel()), 1.0)
        draws[f] = (cells, mult)

    # Every resample is built once per (fold, replicate) and then reused for every
    # predictor and every metric. Expanding it per predictor instead made this run
    # for minutes on a fixture a fraction of the real size.
    all_cols = models + seeds
    point = {c: {m: [] for m in METRICS} for c in all_cols}
    boot = {c: {m: [] for m in METRICS} for c in all_cols}

    for f in folds:
        g = T[T.fold == f]
        yv = g.y.to_numpy(float)
        pv = {c: g[c].to_numpy(float) for c in all_cols}
        for c in all_cols:
            for mname, metric in METRICS.items():
                point[c][mname].append(metric(yv, pv[c]))

        # PCC and RMSE under multiplicity weights have closed forms, so every
        # replicate is a matrix product rather than an expanded copy of the rows.
        # Expanding instead made this unusably slow even on a small fixture.
        cells, mult = draws[f]
        cpos = {c: i for i, c in enumerate(cells)}
        take = np.fromiter((cpos[s] for s in g.sid), dtype=np.int64, count=len(g))
        w = mult[:, take].astype(np.float64)          # B x n_rows
        sw = w.sum(axis=1)
        sw[sw == 0] = np.nan
        vals = {c: {m: np.full(a.B, np.nan) for m in METRICS} for c in all_cols}
        my = (w @ yv) / sw
        syy = (w @ (yv * yv)) / sw - my * my
        for c in all_cols:
            p = pv[c]
            mp = (w @ p) / sw
            spp = (w @ (p * p)) / sw - mp * mp
            syp = (w @ (yv * p)) / sw - my * mp
            den = np.sqrt(np.clip(syy, 0, None) * np.clip(spp, 0, None))
            with np.errstate(invalid="ignore", divide="ignore"):
                vals[c]["PCC"] = np.where(den > 0, syp / den, np.nan)
            vals[c]["RMSE"] = np.sqrt((w @ ((yv - p) ** 2)) / sw)
            # Spearman has no weighted closed form; its point estimates are
            # reported per fold and no interval is placed on it.
            vals[c]["SCC"] = np.full(a.B, np.nan)
        for c in all_cols:
            for mname in METRICS:
                boot[c][mname].append(vals[c][mname])

    def per_fold(colname, metric_name):
        pts = point[colname][metric_name]
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter("ignore", RuntimeWarning)
            bb = np.nanmean(np.vstack(boot[colname][metric_name]), axis=0)
        return float(np.nanmean(pts)), bb, pts

    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    # Provenance in the file itself. Two of these reports differing only by which run
    # folder they came from are indistinguishable once written, and one overwrote the
    # other before this was added.
    lines.append(f"cell-blind regression table, written {pd.Timestamp.now():%Y-%m-%d %H:%M}")
    lines.append(f"  fold source / CDR-Lite / DeepFusionCDR : {a.cdrlite}")
    for i, d in enumerate(a.baselines):
        lines.append(f"  prediction folder {i + 1:<21}: {d}")
    lines.append(f"  {len(T):,} rows, {T.sid.nunique():,} cell lines, "
                 f"{T.dn.nunique():,} drugs, {a.B:,} resamples, seed {a.seed}")
    lines.append("")

    for mname, metric in METRICS.items():
        say(f"=== {mname} ===")
        res = {}
        for c in models:
            pt, bb, pf = per_fold(c, mname)
            res[c] = (pt, bb)
            say(f"{c:<16}{pt:>9.4f}   per fold " +
                " ".join(f"{v:.4f}" for v in pf))
        pts, bbs = [], []
        for s in seeds:
            pt, bb, _ = per_fold(s, mname)
            pts.append(pt)
            bbs.append(bb)
        res["CDR-Lite"] = (float(np.mean(pts)), np.mean(bbs, axis=0))
        say(f"{'CDR-Lite':<16}{np.mean(pts):>9.4f}   seeds " +
            " ".join(f"{v:.4f}" for v in pts))

        if mname == "SCC":
            say("")
            say("  no interval: Spearman has no weighted closed form, so it is "
                "reported per fold only.")
            say("")
            continue

        if "DeepFusionCDR" in res:
            say("")
            say(f"  paired against DeepFusionCDR, {a.B:,} resamples of cell lines")
            for c in [x for x in res if x not in ("DeepFusionCDR", "OBSERVED")]:
                d = res[c][0] - res["DeepFusionCDR"][0]
                db = res[c][1] - res["DeepFusionCDR"][1]
                lo, hi = np.nanpercentile(db, [2.5, 97.5])
                tag = "resolved" if (lo > 0 or hi < 0) else "NOT resolved"
                say(f"    {c:<14}{d:>+9.4f}   [{lo:+.4f}, {hi:+.4f}]   {tag}")
        say("")

    say(f"{len(T):,} rows, {T.sid.nunique():,} held-out cell lines, "
        f"{len(folds)} folds. Identical rows for every predictor.")
    if y_note:
        say("Row identity: " + y_note)
    say("Resampling is over cell lines within fold, shared across predictors, so a "
        "difference's interval reflects only what differs between them.")

    if a.out:
        d = Path(X(a.out))
        d.mkdir(parents=True, exist_ok=True)
        p = d / "cellblind_regression_table.txt"
        p.write_text("\n".join(lines) + "\n")
        print(f"\nwritten to {p}")


if __name__ == "__main__":
    main()
