#!/usr/bin/env python3
"""
Friedman omnibus and Nemenyi post-hoc on the per-drug correlations behind
Figure 4.

Run it from the scripts directory, so that ceiling_table is importable:

    cd ~/cdr_paper/scripts
    python fig4_test.py

It takes the row set from ceiling_table's own loaders, the same way
ceiling_bootstrap.py does, so the rows are identical to R075 by construction
rather than by reimplementation. Conventions copied from that run:

    rows dropped where any predictor is missing
    correlation computed inside each fold, grouping by drug name
    at least 10 cells for that drug within that fold
    predictors whose values are constant within a drug are skipped

SELF-CHECK. It prints the mean per-drug correlation per predictor, computed the
way R075 computes it: mean across drugs within each fold, then mean across
folds. Those must match the "mean per-drug r" lines in
runs/R075_2026-10-19_ceiling-bootstrap/summary.txt, where DeepFusionCDR is
0.4397 and ElasticNet is 0.4447. If they do not match, nothing below is usable.

For the test itself each drug contributes one value per predictor, the mean of
its within-fold correlations. Drugs are the blocks, predictors the treatments.
"""

import glob
import math
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.getcwd())
try:
    from ceiling_table import load_fold_source, attach
except ImportError as e:
    sys.exit(f"cannot import from ceiling_table.py: {e}\n"
             f"run this from ~/cdr_paper/scripts")

HOME = os.path.expanduser(os.environ.get("MARKERRANK_HOME", "~"))
RUNS = os.path.join(HOME, "cdr_paper", "runs")
TOL = 1e-6
MIN_CELLS = 10
DROP = {"DrugMean", "Ensemble(DFC+EN)"}

# the side files arrive named after their file stem
RENAME = {"linsvr": "LinearSVR", "mlp": "MLP",
          "rbfsvr": "RBF SVR", "deeptta": "DeepTTA"}

# same colours as Fig. 4
CRIMSON, OCHRE, SLATE = "#9b2242", "#c0882b", "#2f4b60"

QTAB = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
        8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313}


def one(pattern):
    hits = sorted(glob.glob(pattern))
    if not hits:
        sys.exit(f"nothing matched {pattern}")
    return hits[0]


def load():
    folds = one(os.path.join(RUNS, "R022_*", "cdrlite_phaseA_predictions.csv.gz"))
    folders = [one(os.path.join(RUNS, "R035_*", "predictions")),
               one(os.path.join(RUNS, "R038_*", "predictions"))]

    W, models = load_fold_source(folds)
    added = []
    for folder in folders:
        W, got = attach(W, folder, TOL)
        added += got
    preds = models + added
    W = W.rename(columns=RENAME)
    preds = [RENAME.get(p, p) for p in preds]

    before = len(W)
    W = W.dropna(subset=preds).reset_index(drop=True)
    print(f"[rows ] {len(W):,} complete of {before:,} across {len(preds)} predictors")
    print(f"[preds] {', '.join(preds)}")
    print(f"[folds] {W['fold'].nunique()}")
    print(f"[cells] min {MIN_CELLS} per drug within fold\n")
    return W, preds


def per_fold_drug_r(W, preds):
    recs = []
    for fold, G in W.groupby("fold", sort=True):
        for dn, g in G.groupby("dn", sort=True):
            if len(g) < MIN_CELLS:
                continue
            y = g["y"].to_numpy(float)
            if np.std(y) <= 0:
                continue
            row = {"fold": int(fold), "dn": dn, "n": len(g)}
            for p in preds:
                x = g[p].to_numpy(float)
                if np.std(x) <= 0:
                    row[p] = np.nan
                else:
                    row[p] = float(np.corrcoef(x, y)[0, 1])
            recs.append(row)
    return pd.DataFrame(recs)


def main():
    W, preds = load()
    R = per_fold_drug_r(W, preds)
    print(f"[cells] {len(R):,} fold-by-drug cells, "
          f"{R['dn'].nunique()} distinct drugs\n")

    fold_means = R.groupby("fold")[preds].mean()
    overall = fold_means.mean()

    print("SELF-CHECK  mean per-drug r, against R075/summary.txt")
    print("            DeepFusionCDR must read 0.4397, ElasticNet 0.4447")
    for p in preds:
        print(f"  {p:<20} {overall[p]:.4f}")
    print()

    M = R.groupby("dn")[preds].mean()

    keep = [p for p in preds if p not in DROP]
    for p in preds:
        if p in DROP:
            why = ("per-drug correlation is zero by construction"
                   if p == "DrugMean" else "diagnostic, not among the twelve")
            print(f"  excluded {p} ({why})")
    M = M[keep]

    n_all = len(M)
    M = M.dropna(axis=0, how="any")
    k, N = M.shape[1], M.shape[0]
    print(f"\nblocks: {n_all} drugs, {N} complete, {n_all - N} dropped")
    print(f"predictors tested: {k}\n")
    if k not in QTAB:
        print(f"  note: {k} predictors, expected 11. Check the excluded list.\n")

    stat, p = stats.friedmanchisquare(*[M[c].values for c in M.columns])
    mean_ranks = M.rank(axis=1, ascending=False).mean().sort_values()

    try:
        q = stats.studentized_range.ppf(0.95, k, np.inf) / math.sqrt(2)
        qsrc = "studentized range, computed"
    except Exception:
        q = QTAB[k]
        qsrc = "Demsar 2006 Table 5"
    se = math.sqrt(k * (k + 1) / (6.0 * N))
    cd = q * se

    def pair_p(a, b):
        z = abs(mean_ranks[a] - mean_ranks[b]) / se
        try:
            return float(stats.studentized_range.sf(z * math.sqrt(2), k, np.inf))
        except Exception:
            return float("nan")

    print("FRIEDMAN")
    print(f"  chi-square  {stat:.4f}")
    print(f"  df          {k - 1}")
    print(f"  p           {p:.3e}")
    print(f"  verdict     {'they differ' if p < 0.05 else 'not separated'} at 0.05\n")

    print("MEAN RANKS  (1 is best)")
    for name, r in mean_ranks.items():
        print(f"  {name:<20} {r:.3f}")
    print()

    print("NEMENYI")
    print(f"  q(0.05, k={k}) {q:.4f}  [{qsrc}]")
    print(f"  CD            {cd:.4f}\n")

    for anchor in [a for a in ("DeepFusionCDR", "TissueMean") if a in mean_ranks]:
        print(f"  {anchor} against each other predictor")
        for other in mean_ranks.index:
            if other == anchor:
                continue
            d = abs(mean_ranks[anchor] - mean_ranks[other])
            print(f"    {other:<20} gap {d:6.3f}  p {pair_p(anchor, other):.4f}  "
                  f"{'separated' if d > cd else 'not separated'}")
        print()

    n_sep = sum(1 for a, b in combinations(mean_ranks.index, 2)
                if abs(mean_ranks[a] - mean_ranks[b]) > cd)
    print(f"pairs separated: {n_sep} of {k * (k - 1) // 2}\n")

    base = os.path.join(HOME, "cdr_paper")
    M.to_csv(os.path.join(base, "fig4_per_drug_r.csv"))
    R.to_csv(os.path.join(base, "fig4_fold_by_drug_r.csv"), index=False)
    mean_ranks.rename("mean_rank").to_csv(
        os.path.join(base, "fig4_mean_ranks.csv"))
    print(f"matrix written to {base}/fig4_per_drug_r.csv")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
        order, vals = mean_ranks.index.tolist(), mean_ranks.values
        cols = [CRIMSON if n == "DeepFusionCDR"
                else OCHRE if n == "TissueMean" else SLATE for n in order]

        plt.rcParams.update({"font.size": 9})
        fig, ax = plt.subplots(figsize=(3.5, 4.0))

        # the zone inside which nothing is separated from DeepFusionCDR
        if "DeepFusionCDR" in mean_ranks:
            c0 = mean_ranks["DeepFusionCDR"]
            ax.axvspan(c0 - cd, c0 + cd, color=CRIMSON, alpha=0.08,
                       lw=0, zorder=0)

        ax.scatter(vals, range(k), s=32, c=cols, zorder=3)
        for i, v in enumerate(vals):
            ax.text(v + 0.25, i, f"{v:.2f}", va="center", ha="left",
                    fontsize=7, color="0.35")

        ax.set_yticks(range(k))
        ax.set_yticklabels(order)
        ax.invert_yaxis()
        ax.set_xlabel("mean rank")
        ax.set_xlim(1, 11.4)
        ax.set_xticks([1, 3, 5, 7, 9, 11])
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)

        handles = [
            plt.Line2D([], [], marker="o", ls="", color=CRIMSON, ms=5,
                       label="DeepFusionCDR"),
            plt.Line2D([], [], marker="o", ls="", color=OCHRE, ms=5,
                       label="no molecular features"),
            plt.Line2D([], [], marker="o", ls="", color=SLATE, ms=5,
                       label="other predictors"),
            Patch(facecolor=CRIMSON, alpha=0.18, lw=0,
                  label=f"within CD = {cd:.2f} of DeepFusionCDR"),
        ]
        ax.legend(handles=handles, loc="lower center",
                  bbox_to_anchor=(0.45, 1.01), frameon=False, fontsize=7.5,
                  handletextpad=0.5, labelspacing=0.3, borderpad=0.1)
        fig.tight_layout()
        png = os.path.join(base, "cd_diagram_fig4.png")
        fig.savefig(png, dpi=300)
        print(f"CD diagram written to {png}")
    except Exception as e:
        print(f"CD diagram skipped: {e}")


if __name__ == "__main__":
    main()
