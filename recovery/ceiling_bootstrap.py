#!/usr/bin/env python3
"""Bootstrap intervals for the per-drug noise ceiling table.

Methods III-I promises that the per-drug correlation against the noise ceiling
carries a bootstrap interval, "because it is a comparison against an attainable
value and the question of whether the gap lies inside the noise has to be
answerable". ceiling_table.py has no bootstrap, so that promise is currently
unmet. This supplies it.

Nothing in ceiling_table.py changes. This script imports its loaders, so the
row set is identical by construction rather than by reimplementation.

    # verification first: point estimates only, nothing resampled
    python ceiling_bootstrap.py --folds <same as ceiling_table> \
        --preds <same> --point-only

    # then the real thing
    python ceiling_bootstrap.py --folds <same> --preds <same>

What is resampled
-----------------
Held-out cell lines, drawn with replacement within each fold, which is the unit
the protocol holds out and the same unit every other interval in this paper
uses. 2,000 draws at seed 12345. One replicate resamples all folds, then
averages across them, matching how ceiling_table reports its means.

Why weights rather than a loop
------------------------------
Drawing cells and then rebuilding the frame 2,000 times would take hours. A
draw is equivalent to a vector of per-cell counts, so every quantity becomes a
weighted sum and the whole replicate is a handful of bincounts. Seconds, not
hours, and the arithmetic is the same.

Conventions copied from ceiling_table.per_drug, deliberately, including one
inconsistency in it: the correlation uses a population standard deviation
(numpy default, ddof=0) while the pooled label spread behind the ceiling uses
the sample standard deviation (pandas default, ddof=1). Reproducing both is the
only way the point estimates can match, which is what makes the intervals
trustworthy.
"""
import argparse
import sys

import numpy as np
import pandas as pd

try:
    from ceiling_table import load_fold_source, attach, per_drug
except ImportError as e:
    sys.exit(f"cannot import from ceiling_table.py: {e}\n"
             f"run this from the same directory as ceiling_table.py")

try:
    from ceiling_table import start_run, log, finish_run
    HAVE_RUNLOG = True
except ImportError:
    HAVE_RUNLOG = False


def fold_blocks(W, preds, min_cells):
    """Pre-compute, per fold, everything a replicate needs.

    Returns a list of dicts. Each holds the integer drug index per row, the
    integer cell index per row, the response, and one array per predictor.
    """
    blocks = []
    for fold, G in W.groupby("fold", sort=True):
        G = G.reset_index(drop=True)
        dn_codes, _ = pd.factorize(G["dn"], sort=True)
        sid_codes, sid_uniq = pd.factorize(G["sid"], sort=True)
        blocks.append({
            "fold": int(fold),
            "g": dn_codes.astype(np.int64),
            "K": int(dn_codes.max()) + 1,
            "c": sid_codes.astype(np.int64),
            "m": int(len(sid_uniq)),
            "y": G["y"].to_numpy(float),
            "P": {p: G[p].to_numpy(float) for p in preds if p in G.columns},
        })
    return blocks


def replicate(blocks, preds, sigmas, min_cells, w_rows):
    """One replicate. w_rows is a list of per-row weight vectors, one per fold.

    Returns a dict keyed by quantity name. Weights of all ones reproduce the
    point estimate, which is how the verification gate works.
    """
    per_fold = []
    for blk, w in zip(blocks, w_rows):
        g, K, y = blk["g"], blk["K"], blk["y"]

        Sw = np.bincount(g, weights=w, minlength=K)
        Sy = np.bincount(g, weights=w * y, minlength=K)
        Syy = np.bincount(g, weights=w * y * y, minlength=K)

        keep = Sw >= min_cells
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_y = Sy / Sw
            # ddof=1, as pandas .std() gives, for the pooled label spread
            var1_y = (Syy - Sy * Sy / Sw) / (Sw - 1.0)
            # ddof=0, as numpy .std() gives, for the correlation
            var0_y = Syy / Sw - mean_y * mean_y

        ok = keep & np.isfinite(var1_y) & (var1_y > 0)
        if not ok.any():
            return None
        n_i = Sw[ok]
        pooled_sd = float(np.sqrt(np.average(var1_y[ok], weights=n_i)))

        row = {"pooled_label_sd": pooled_sd}
        for s in sigmas:
            row[f"ceiling_{s}"] = float(
                np.sqrt(max(0.0, 1.0 - s * s / (pooled_sd * pooled_sd))))

        for name in preds:
            p = blk["P"].get(name)
            if p is None:
                continue
            Sp = np.bincount(g, weights=w * p, minlength=K)
            Spp = np.bincount(g, weights=w * p * p, minlength=K)
            Syp = np.bincount(g, weights=w * y * p, minlength=K)
            with np.errstate(invalid="ignore", divide="ignore"):
                mean_p = Sp / Sw
                var0_p = Spp / Sw - mean_p * mean_p
                cov = Syp / Sw - mean_y * mean_p
                r = cov / np.sqrt(var0_y * var0_p)

            use = keep & np.isfinite(r) & (var0_y > 0) & (var0_p > 0)
            row[f"r_{name}"] = float(r[use].mean()) if use.any() else np.nan
            row[f"nd_{name}"] = int(use.sum())
        per_fold.append(row)

    out = {}
    for k in per_fold[0]:
        vals = [f[k] for f in per_fold]
        out[k] = float(np.nanmean(vals))

    # the quantities the paper actually quotes
    for name in preds:
        rk = f"r_{name}"
        if rk not in out:
            continue
        for s in sigmas:
            c = out[f"ceiling_{s}"]
            out[f"frac_{s}_{name}"] = out[rk] / c if c > 0 else np.nan
            out[f"gap_{s}_{name}"] = c - out[rk]
    return out


def ci(v):
    v = np.asarray([x for x in v if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return (np.nan, np.nan)
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", required=True)
    ap.add_argument("--preds", action="append", default=[])
    ap.add_argument("--sigma", action="append", type=float, default=[])
    ap.add_argument("--min-cells", type=int, default=10)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--point-only", action="store_true",
                    help="print point estimates and stop, for verification")
    ap.add_argument("--out", default="~/cdr_paper")
    a = ap.parse_args()
    sigmas = a.sigma or [1.3327, 1.1698]

    W, models = load_fold_source(a.folds)
    added = []
    for folder in a.preds:
        W, got = attach(W, folder, a.tol)
        added += got
    preds = models + added
    before = len(W)
    W = W.dropna(subset=preds).reset_index(drop=True)
    print(f"[rows ] {len(W):,} complete of {before:,} across "
          f"{len(preds)} predictors")
    print(f"[sigma] {sigmas}")
    print(f"[cells] min {a.min_cells} per drug\n")

    blocks = fold_blocks(W, preds, a.min_cells)
    ones = [np.ones(len(b["y"])) for b in blocks]
    point = replicate(blocks, preds, sigmas, a.min_cells, ones)
    if point is None:
        sys.exit("no drug passed the minimum cell count")

    # ---- verification gate ------------------------------------------
    print("POINT ESTIMATES, mean over folds")
    print("  compare these against ceiling_table.py before trusting any")
    print("  interval below. They should agree to four decimal places.\n")
    print(f"  pooled_label_sd       {point['pooled_label_sd']:.4f}")
    for s in sigmas:
        print(f"  ceiling sigma={s:<8} {point[f'ceiling_{s}']:.4f}")
    print()
    print(f"  {'predictor':<18}{'drugs':>7}{'mean r':>10}"
          + "".join(f"{'frac s=' + str(s):>14}" for s in sigmas))
    for name in preds:
        if f"r_{name}" not in point:
            continue
        print(f"  {name:<18}{point[f'nd_{name}']:>7.0f}"
              f"{point[f'r_{name}']:>10.4f}"
              + "".join(f"{point[f'frac_{s}_{name}']:>14.3f}" for s in sigmas))

    if a.point_only:
        print("\n--point-only: nothing resampled, nothing written.")
        return 0

    # ---- the bootstrap ----------------------------------------------
    rng = np.random.default_rng(a.seed)
    draws = []
    for _ in range(a.B):
        w_rows = []
        for b in blocks:
            d = rng.integers(0, b["m"], b["m"])
            wc = np.bincount(d, minlength=b["m"]).astype(float)
            w_rows.append(wc[b["c"]])
        r = replicate(blocks, preds, sigmas, a.min_cells, w_rows)
        if r is not None:
            draws.append(r)
    print(f"\n[boot ] {len(draws):,} of {a.B:,} replicates usable, "
          f"seed {a.seed}, resampling cell lines within fold")

    def col(k):
        return [d[k] for d in draws if k in d]

    rows = []
    for s in sigmas:
        lo, hi = ci(col(f"ceiling_{s}"))
        rows.append({"quantity": f"ceiling (sigma={s})",
                     "value": point[f"ceiling_{s}"], "lo": lo, "hi": hi})
    for name in preds:
        if f"r_{name}" not in point:
            continue
        lo, hi = ci(col(f"r_{name}"))
        rows.append({"quantity": f"mean per-drug r, {name}",
                     "value": point[f"r_{name}"], "lo": lo, "hi": hi})
        for s in sigmas:
            lo, hi = ci(col(f"gap_{s}_{name}"))
            rows.append({"quantity": f"ceiling minus r, {name} (sigma={s})",
                         "value": point[f"gap_{s}_{name}"], "lo": lo, "hi": hi})
            lo, hi = ci(col(f"frac_{s}_{name}"))
            rows.append({"quantity": f"share of ceiling, {name} (sigma={s})",
                         "value": point[f"frac_{s}_{name}"], "lo": lo, "hi": hi})
    T = pd.DataFrame(rows)
    T["resolved"] = np.where((T.lo > 0) | (T.hi < 0), "yes", "no")

    print("\n" + "=" * 78)
    print("INTERVALS. Resolved means the interval excludes zero.")
    print("For 'ceiling minus r', resolved means the gap is larger than the")
    print("noise, which is the question Section III-I says must be answerable.")
    print("=" * 78)
    print(T.to_string(index=False,
                      formatters={"value": "{:.4f}".format,
                                  "lo": "{:+.4f}".format,
                                  "hi": "{:+.4f}".format}))

    # paired differences, same draws on both sides
    named = [p for p in preds if f"r_{p}" in point]
    drows = []
    for i in range(len(named)):
        for j in range(i + 1, len(named)):
            A, Bn = named[i], named[j]
            d = [x[f"r_{A}"] - x[f"r_{Bn}"] for x in draws]
            lo, hi = ci(d)
            drows.append({"difference": f"{A} minus {Bn}",
                          "value": point[f"r_{A}"] - point[f"r_{Bn}"],
                          "lo": lo, "hi": hi})
    D = pd.DataFrame(drows)
    if len(D):
        D["resolved"] = np.where((D.lo > 0) | (D.hi < 0), "yes", "no")
        print("\nPAIRED differences in mean per-drug correlation. Identical")
        print("resampled cells on both sides, so shared movement cancels.")
        print(D.to_string(index=False,
                          formatters={"value": "{:+.4f}".format,
                                      "lo": "{:+.4f}".format,
                                      "hi": "{:+.4f}".format}))

    print("\nWhat this does not cover: the panel of drugs is fixed, fold")
    print("assignment is fixed, and weight initialisation is reported")
    print("separately. Only the choice of held-out cell lines is resampled.")

    if HAVE_RUNLOG:
        run = start_run("ceiling-bootstrap", config=vars(a), root=a.out)
        T.to_csv(run.dir / "ceiling_intervals.csv", index=False)
        if len(D):
            D.to_csv(run.dir / "paired_differences.csv", index=False)
        pd.DataFrame(draws).to_csv(run.dir / "bootstrap_draws.csv.gz",
                                   index=False, compression="gzip")
        with open(run.dir / "summary.txt", "w") as fh:
            fh.write("Bootstrap intervals for the per-drug noise ceiling\n\n")
            fh.write(f"{len(W):,} rows, {len(preds)} predictors, "
                     f"sigmas {sigmas}, min {a.min_cells} cells per drug.\n")
            fh.write(f"{len(draws):,} of {a.B:,} replicates, seed {a.seed}, "
                     f"resampling cell lines within fold.\n\n")
            fh.write(T.to_string(index=False) + "\n\n")
            if len(D):
                fh.write(D.to_string(index=False) + "\n")
        log(run, f"{len(draws)} replicates over {len(preds)} predictors")
        finish_run(run, "ok", "ceiling intervals")
        print(f"\nEverything is in {run.dir}")
    else:
        print("\nrunlog not importable from ceiling_table; nothing written.")
        print("Re-run from the scripts directory to get a run folder.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
