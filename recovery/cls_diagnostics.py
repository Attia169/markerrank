#!/usr/bin/env python3
"""
cls_diagnostics.py -- is ElasticNet's lead in R059 real, or an artefact of pooling?

R059 scored all thirteen predictors as classifiers on the LCO folds and ElasticNet came
first at 0.7075 AUROC, having come LAST of thirteen on pooled regression PCC at 0.7603.
That reversal needs explaining before it is written about.

Hypothesis: the label is each drug's own 7th percentile, so a predictor that reproduces
drug-level means well gains nothing, while one whose output varies mostly across CELL
LINES ranks pairs in a way that aligns with a per-drug-relative label. Heavy shrinkage
would produce exactly that. DrugMean sitting at chance (0.5113) is consistent with it.

Two diagnostics, both over files that already exist.

1. WITHIN-DRUG AUROC. Computed inside each drug, then averaged over drugs. This removes
   cross-drug comparability from the measurement entirely. If ElasticNet's lead survives,
   it is a real property of the predictor; if it vanishes, the pooled figure is an
   artefact of pooling and must not be reported as a ranking.

   This also carries a decisive check. Since the label is a threshold on the measured
   response within each drug, scoring with minus the measured response must give a
   within-drug AUROC of exactly 1.000. Anything else means the labels, the orientation or
   the join is wrong, and the script stops.

2. VARIANCE DECOMPOSITION. Each predictor's output on the test rows is split into a
   between-drug part, a between-cell part and a residual. This tests the mechanism
   directly: the hypothesis predicts ElasticNet has an unusually small between-drug share.

   The decomposition is the additive one, x_dc = mu + a_d + b_c + e, with a_d and b_c
   estimated as marginal means. The design is unbalanced, so the three shares do not sum
   to exactly 1; the sum is printed so the reader can see the overlap rather than having
   it hidden.

    python cls_diagnostics.py \\
      --folds  ~/cdr_paper/runs/R022_2026-10-06_cdrlite-biomarker/cdrlite_phaseA_predictions.csv.gz \\
      --preds  ~/cdr_paper/runs/R035_2026-10-08_baselines-matched-folds/predictions \\
      --preds  ~/cdr_paper/runs/R038_2026-10-08_deeptta-matched-folds/predictions \\
      --labels ~/my_first_project/experiments/cls_gdsc/results/labels_gdsc2/cls_labels_gdsc2.csv

Read-only on its inputs. Writes one report into a numbered run folder.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = 1

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE / "lib", HERE.parent / "scripts" / "lib"):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))
try:
    from runlog import start_run, finish_run, log
except ImportError:
    print("WARNING: runlog not importable; writing to the current directory with no "
          "run id.")

    def start_run(name, config=None, root=None):
        class R:
            id, dir = "R000", Path(".")
        return R()

    def finish_run(*a, **k):
        pass

    def log(run, m):
        print(m, flush=True)

X = os.path.expanduser
KEY = ["fold", "sid", "dn"]
NOT_PREDICTORS = {"fold", "drug", "cell", "y", "sid", "dn"}
FOLDS = {7: "07", 13: "13", 21: "21", 99: "99"}

norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())


def auroc(y, s):
    y = np.asarray(y)
    n1 = int(y.sum())
    n0 = y.size - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(s).rank(method="average").to_numpy()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def load_fold_source(path):
    W = pd.read_csv(X(path))
    for c in KEY + ["y"]:
        if c not in W.columns:
            raise SystemExit(f"{path} has no {c!r} column")
    W["sid"] = W.sid.astype(str)
    W["dn"] = W.dn.map(norm)
    models = [c for c in W.columns
              if c not in NOT_PREDICTORS and not re.search(r"_seed\d+$", str(c))]
    W = W[KEY + ["y"] + models].copy()
    if W.duplicated(KEY).any():
        raise SystemExit(f"{path} has repeated (fold, sid, dn) keys; stopping")
    print(f"fold source  {len(W):,} rows, {len(models)} predictor columns")
    return W, models


def attach(W, folder, tol):
    added = []
    for f in sorted(Path(X(folder)).glob("*_matched_folds.csv")):
        name = f.name.replace("_matched_folds.csv", "")
        d = pd.read_csv(f)
        need = ("fold", "sanger_id", "drug_name", "y_true", "y_pred")
        for c in need:
            if c not in d.columns:
                raise SystemExit(f"{f} has no {c!r} column")
        d = d[list(need)].copy()
        d["sid"] = d.sanger_id.astype(str)
        d["dn"] = d.drug_name.map(norm)
        d = d[["fold", "sid", "dn", "y_true", "y_pred"]]
        if d.duplicated(KEY).any():
            raise SystemExit(f"{f} has repeated keys; stopping")
        m = W[KEY + ["y"]].merge(d, on=KEY, how="inner")
        bad = int((np.abs(m.y.to_numpy(float) - m.y_true.to_numpy(float)) > tol).sum())
        print(f"  {name:<12}{len(m):>9,} matched, y disagreements {bad:,}")
        if bad:
            raise SystemExit(f"{f} disagrees with the fold file on y_true; stopping")
        W = W.merge(d[KEY + ["y_pred"]].rename(columns={"y_pred": name}),
                    on=KEY, how="left")
        added.append(name)
    return W, added


def decompose(df, col):
    """Additive variance shares for df[col] over (dn, sid)."""
    x = df[col].to_numpy(float)
    mu = x.mean()
    a = df.groupby("dn")[col].transform("mean").to_numpy(float) - mu
    b = df.groupby("sid")[col].transform("mean").to_numpy(float) - mu
    tot = x.var()
    if tot <= 0:
        return dict(between_drug=np.nan, between_cell=np.nan, residual=np.nan,
                    total=tot)
    e = x - mu - a - b
    return dict(between_drug=a.var() / tot, between_cell=b.var() / tot,
                residual=e.var() / tot, total=tot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", required=True)
    ap.add_argument("--preds", action="append", default=[])
    ap.add_argument("--labels", required=True)
    ap.add_argument("--label-kind", default="final")
    ap.add_argument("--min-cells", type=int, default=10)
    ap.add_argument("--min-per-class", type=int, default=2)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--out", default="~/cdr_paper")
    a = ap.parse_args()

    print(f"cls_diagnostics v{VERSION}")
    print("score = MINUS the prediction (1 = sensitive = low LN_IC50)\n")

    W, models = load_fold_source(a.folds)
    added = []
    for folder in a.preds:
        print(f"attaching {folder}")
        W, got = attach(W, folder, a.tol)
        added += got
    preds = models + added
    W = W.dropna(subset=preds).reset_index(drop=True)
    print(f"\ncomplete rows across {len(preds)} predictors: {len(W):,}")

    L = pd.read_csv(X(a.labels))
    L["sid"] = L.sanger_id.astype(str)
    L["dn"] = L.drug_name.map(norm)

    wrows, vrows = [], []
    for fold, tag in FOLDS.items():
        G = W[W.fold == fold]
        if G.empty:
            continue
        lab, test = f"label_{a.label_kind}_lco_{tag}", f"lco_test_{tag}"
        for c in (lab, test):
            if c not in L.columns:
                raise SystemExit(f"the label file has no {c!r} column")
        Ls = L[["sid", "dn", lab, test]].rename(columns={lab: "label",
                                                         test: "is_test"})
        M = G.merge(Ls, on=["sid", "dn"], how="left")
        M = M[(M.label.notna()) & (M.is_test == 1)].reset_index(drop=True)
        M["label"] = M.label.astype(int)

        # which drugs are scorable within this fold
        ok = []
        for dn, H in M.groupby("dn"):
            y = H.label.to_numpy()
            if (len(H) >= a.min_cells and int(y.sum()) >= a.min_per_class
                    and int((1 - y).sum()) >= a.min_per_class):
                ok.append(dn)
        S = M[M.dn.isin(ok)]
        print(f"\nfold {fold:>2}  {len(M):,} rows, {M.dn.nunique()} drugs  ->  "
              f"{len(S):,} rows, {len(ok)} drugs scorable within-drug "
              f"(>={a.min_cells} cells and >={a.min_per_class} of each class)")

        # the decisive check
        orc = np.array([auroc(H.label.to_numpy(), -H.y.to_numpy(float))
                        for _, H in S.groupby("dn")])
        orc_mean = float(np.nanmean(orc))
        print(f"        oracle within-drug AUROC: {orc_mean:.6f} "
              f"(min {np.nanmin(orc):.6f})")
        if orc_mean < 0.999:
            raise SystemExit(
                f"the oracle's within-drug AUROC is {orc_mean:.6f}, not 1.0. The label "
                f"is supposed to be a threshold on the measured response inside each "
                f"drug, so minus the response must separate it perfectly. Something is "
                f"wrong with the labels, the orientation or the join. Stopping.")

        wrows.append({"fold": fold, "predictor": "ORACLE (measured)",
                      "drugs": len(ok), "rows": len(S), "within_auroc": orc_mean})
        for name in preds:
            v = np.array([auroc(H.label.to_numpy(), -H[name].to_numpy(float))
                          for _, H in S.groupby("dn")])
            wrows.append({"fold": fold, "predictor": name, "drugs": len(ok),
                          "rows": len(S), "within_auroc": float(np.nanmean(v))})

        d = decompose(M, "y")
        d.update(fold=fold, predictor="y (measured)")
        vrows.append(d)
        for name in preds:
            d = decompose(M, name)
            d.update(fold=fold, predictor=name)
            vrows.append(d)

    Wd = pd.DataFrame(wrows)
    Vd = pd.DataFrame(vrows)

    A = (Wd.groupby("predictor").within_auroc.mean()
         .sort_values(ascending=False).rename("within_drug_auroc"))
    B = (Vd.groupby("predictor")[["between_drug", "between_cell", "residual",
                                  "total"]].mean())

    print("\n" + "=" * 78)
    print("1. WITHIN-DRUG AUROC, mean over drugs then over the four folds")
    print("=" * 78)
    for name, v in A.items():
        print(f"{name:<20}{v:>9.4f}")

    print("\n" + "=" * 78)
    print("2. VARIANCE SHARES of each predictor's output on the test rows")
    print("=" * 78)
    print(f"{'predictor':<20}{'drug':>9}{'cell':>9}{'resid':>9}{'sum':>9}{'var':>10}")
    for name, r in B.sort_values("between_cell", ascending=False).iterrows():
        s = r.between_drug + r.between_cell + r.residual
        print(f"{name:<20}{r.between_drug:>9.3f}{r.between_cell:>9.3f}"
              f"{r.residual:>9.3f}{s:>9.3f}{r.total:>10.3f}")

    print("\nReading it. The label is each drug's own 7th percentile, so between-drug")
    print("variance cannot help and between-cell variance can. If ElasticNet's pooled")
    print("lead in R059 came from an unusually small between-drug share, that shows up")
    print("here, and its within-drug AUROC above will NOT be exceptional. If instead its")
    print("within-drug AUROC is also first, the lead is a real property of the predictor.")

    run = start_run("cls-diagnostics", config=vars(a), root=a.out)
    Wd.to_csv(run.dir / "within_drug_auroc_by_fold.csv", index=False)
    Vd.to_csv(run.dir / "variance_shares_by_fold.csv", index=False)
    with open(run.dir / "summary.txt", "w") as fh:
        fh.write(f"cls_diagnostics v{VERSION}\n\n")
        fh.write("Within-drug AUROC (mean over drugs, then folds):\n")
        fh.write(A.to_string() + "\n\n")
        fh.write("Variance shares (mean over folds):\n")
        fh.write(B.to_string() + "\n")
    log(run, f"{len(preds)} predictors diagnosed")
    finish_run(run, "ok", f"within-drug AUROC and variance shares")
    print(f"\nEverything is in {run.dir}")


if __name__ == "__main__":
    main()
