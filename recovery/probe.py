#!/usr/bin/env python
"""
probe.py -- the middle link of the biology argument.

  1. the signal is in the measurements        OBSERVED, already measured: 0.615
  2. the signal is RECOVERABLE from the inputs   <-- this script
  3. the predictions do not carry it           DeepFusionCDR, already measured: 0.508

Steps 1 and 3 alone are a disappointment. Step 2 turns them into a mechanism: the
information is there, a simple model finds it, and the trained model discards it.

Method. Exactly the panel, folds, cells and AUC definitions of
`main_recovery.py` -- nothing about the evaluation changes. The only change is the
predictor: for each drug and each fold, a ridge regression is fitted on the omics of
the TRAINING cells of that fold and used to score the held-out cells.

Fitted per drug, which is the point. The ElasticNet in the earlier run was a single
linear model on [embedding + drug one-hot] with no drug-by-cell interaction, so it
produced one cell ranking for every drug and could not express a marker effect. A
per-drug fit can.

    python probe.py \\
      --pred    ~/my_first_project/paper/runs/6_phaseA/phaseA_predictions.csv.gz \\
      --drugmap ~/my_first_project/IC50_prediction/results/drug_index_map.csv \\
      --cellmap ~/my_first_project/IC50_prediction/results/cellline_index_map.csv \\
      --mut     ~/my_first_project/Cellline_feature_mining/fea_rebuilt/mutation_rebuilt.csv \\
      --cnv     ~/my_first_project/Cellline_feature_mining/fea_rebuilt/cnv_rebuilt.csv \\
      --out     ~/cdr_paper/runs

Add --expr <expression matrix> to give the probe transcriptome as well.
Use --dry-run first: it checks every join and fits nothing.
"""
import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE / "lib", HERE.parent / "scripts" / "lib"):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))
try:
    from runlog import start_run, finish_run, log
except ImportError:
    def start_run(name, config=None, root=None):
        class R:
            id, dir = "R000", Path(".")
        return R()

    def finish_run(*a, **k):
        pass

    def log(run, m):
        print(m, flush=True)

ap = argparse.ArgumentParser()
for k in ("pred", "drugmap", "cellmap", "mut", "cnv"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--expr", default=None, help="optional expression matrix")
ap.add_argument("--min_pos", type=int, default=3)
ap.add_argument("--max_features", type=int, default=4000,
                help="keep this many highest-variance omics columns")
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--out", default="~/cdr_paper/runs")
a = ap.parse_args()

X = os.path.expanduser
norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())

# ------------------------------------------------- the panel, copied unchanged
BRAFi = ["dabrafenib", "plx4720", "sb590885", "az628"]
MEKi = ["trametinib", "selumetinib", "pd0325901", "refametinib", "binimetinib",
        "cobimetinib"]
ERKi = ["sch772984", "ulixertinib", "vx11e"]
PANEL = (
    [("BRAF mut", d) for d in BRAFi + MEKi + ERKi] +
    [("KRAS/NRAS mut", d) for d in MEKi] +
    [("ERBB2 gain", d) for d in ["lapatinib", "afatinib"]] +
    [("EGFR mut", d) for d in ["gefitinib", "erlotinib", "afatinib"]] +
    [("PIK3CA mut", d) for d in ["alpelisib", "taselisib"]] +
    [("TP53 wild-type", "nutlin3a")]
)


def omics(path):
    M = pd.read_csv(X(path))
    idc = next((c for c in M.columns
                if M[c].astype(str).str.startswith("SIDM").mean() > 0.9), None)
    M = M.set_index(idc) if idc else M.set_index(M.columns[0])
    M.columns = [str(c).upper() for c in M.columns]
    return M


MUT, CNV = omics(a.mut), omics(a.cnv)
EXPR = omics(a.expr) if a.expr else None
print(f"[omics] mutation {MUT.shape}, CNV {CNV.shape}"
      + (f", expression {EXPR.shape}" if EXPR is not None else ""))


def marker(name):
    if name == "BRAF mut":       return MUT["BRAF"] > 0
    if name == "KRAS/NRAS mut":  return (MUT["KRAS"] > 0) | (MUT["NRAS"] > 0)
    if name == "EGFR mut":       return MUT["EGFR"] > 0
    if name == "PIK3CA mut":     return MUT["PIK3CA"] > 0
    if name == "ERBB2 gain":     return CNV["ERBB2"] > 0
    if name == "TP53 wild-type": return MUT["TP53"] == 0
    raise KeyError(name)


# ------------------------------------------------- the probe's feature matrix
parts = [MUT.add_prefix("MUT_"), CNV.add_prefix("CNV_")]
if EXPR is not None:
    parts.append(EXPR.add_prefix("EXP_"))
F = pd.concat(parts, axis=1, join="inner")
F = F.apply(pd.to_numeric, errors="coerce").fillna(0.0)
if F.shape[1] > a.max_features:
    keep = F.var(axis=0).sort_values(ascending=False).index[:a.max_features]
    F = F[keep]
print(f"[probe] feature matrix {F.shape[0]} cells x {F.shape[1]} columns")

C = pd.read_csv(X(a.cellmap))
ccol = [c for c in C.columns if "index" in c.lower()][0]
scol = max((c for c in C.columns if c != ccol),
           key=lambda c: C[c].astype(str).isin(set(MUT.index.astype(str))).mean())
i2s = dict(zip(C[ccol].astype(int), C[scol].astype(str)))

D = pd.read_csv(X(a.drugmap))
dcol = [c for c in D.columns if "index" in c.lower()][0]
ncol = [c for c in D.columns if "name" in c.lower()][0]
n2i = {}
for i, n in zip(D[dcol].astype(int), D[ncol]):
    n2i.setdefault(norm(n), []).append(i)

P = pd.read_csv(X(a.pred))
W = P.groupby(["fold", "drug", "cell"], as_index=False).y.mean()
if "model" in P.columns and "p" in P.columns:
    piv = P.pivot_table(index=["fold", "drug", "cell"], columns="model",
                        values="p").reset_index()
    W = W.merge(piv, on=["fold", "drug", "cell"], how="left")
W["sid"] = W.cell.map(i2s)
W = W[W.sid.isin(set(F.index.astype(str)))]
folds = sorted(W.fold.unique())
print(f"[pred ] {len(W):,} held-out rows, folds {folds}, "
      f"{W.cell.nunique()} cells, {W.drug.nunique()} drugs")

have_dfc = "DeepFusionCDR" in W.columns
have_tis = "TissueMean" in W.columns
print(f"[pred ] DeepFusionCDR column present: {have_dfc}; TissueMean: {have_tis}")


def auc(pos, score):
    return roc_auc_score(pos.astype(int), -score) if 0 < pos.sum() < len(pos) else np.nan


def auc_within(pos, score, strata):
    conc = tot = 0.0
    for k in np.unique(strata):
        m = strata == k
        pp, nn = score[m & pos], score[m & ~pos]
        if len(pp) and len(nn):
            d = nn[None, :] - pp[:, None]
            conc += (d > 0).sum() + 0.5 * (d == 0).sum()
            tot += d.size
    return (conc / tot if tot else np.nan), int(tot)


pairs = []
seen = set()
for mk, dn in PANEL:
    if (mk, dn) in seen:
        continue
    seen.add((mk, dn))
    ids = n2i.get(dn, [])
    if not ids:
        print(f"[skip ] {dn}: not in this dataset")
        continue
    try:
        marker(mk)
    except KeyError as e:
        print(f"[skip ] {mk}: gene {e} not in the omics matrix")
        continue
    for di in ids:
        pairs.append((mk, dn, di))
print(f"[panel] {len(pairs)} drug-marker pairs testable")

if a.dry_run:
    print("\n--dry-run: joins checked, nothing fitted, nothing written.")
    raise SystemExit(0)

from sklearn.linear_model import RidgeCV                      # noqa: E402
from sklearn.preprocessing import StandardScaler              # noqa: E402

run = start_run("recovery-probe", config=vars(a), root=a.out)
log(run, f"{len(pairs)} pairs, {len(folds)} folds, probe features {F.shape[1]}")

rows = []
pred_rows = []          # per-cell predictions, so the probe can enter a PAIRED
                        # bootstrap with the models instead of being compared
                        # across different resamples
for mk, dn, di in pairs:
    m = marker(mk)
    for f in folds:
        te = W[(W.fold == f) & (W.drug == di)]
        tr = W[(W.fold != f) & (W.drug == di)]
        if len(te) < 2 * a.min_pos or len(tr) < 20:
            continue
        pos = te.sid.map(m)
        te = te[pos.notna()]
        pos = pos[pos.notna()].astype(bool).values
        if pos.sum() < a.min_pos or (~pos).sum() < a.min_pos:
            continue

        Xtr = F.loc[tr.sid.values].to_numpy(dtype=np.float32)
        Xte = F.loc[te.sid.values].to_numpy(dtype=np.float32)
        sc = StandardScaler().fit(Xtr)
        model = RidgeCV(alphas=(1.0, 10.0, 100.0, 1000.0, 10000.0))
        model.fit(sc.transform(Xtr), tr.y.values)
        pred = model.predict(sc.transform(Xte))

        pred_rows.append(pd.DataFrame(
            dict(marker=mk, drug=dn, drug_index=di, fold=f,
                 sid=te.sid.to_numpy(), y=te.y.to_numpy(), probe=pred,
                 pos=pos)))

        r = dict(marker=mk, drug=dn, drug_index=di, fold=f,
                 n_pos=int(pos.sum()), n_neg=int((~pos).sum()),
                 n_train=len(tr), alpha=float(model.alpha_),
                 OBSERVED=auc(pos, te.y.values),
                 PROBE=auc(pos, pred))
        if have_dfc:
            r["DFC"] = auc(pos, te["DeepFusionCDR"].values)
        if have_tis:
            strata = np.round(te["TissueMean"].values, 6)
            r["OBS_within_tissue"], r["pairs_within"] = auc_within(
                pos, te.y.values, strata)
            r["PROBE_within_tissue"], _ = auc_within(pos, pred, strata)
            if have_dfc:
                r["DFC_within_tissue"], _ = auc_within(
                    pos, te["DeepFusionCDR"].values, strata)
        rows.append(r)
    log(run, f"  {mk:<16} {dn:<14} done")

R = pd.DataFrame(rows)
if R.empty:
    finish_run(run, "failed", "no pair had enough positive and negative cells")
    raise SystemExit("[stop] no drug-marker pair had enough held-out cells")

R.to_csv(run.dir / "probe_auc_by_fold.csv", index=False)
if pred_rows:
    PR = pd.concat(pred_rows, ignore_index=True)
    PR.to_csv(run.dir / "probe_predictions.csv.gz", index=False)
    print(f"[save ] {len(PR):,} per-cell probe predictions -> "
          f"probe_predictions.csv.gz  (feed this to main_recovery.py "
          f"with --probe-pred)")
cols = [c for c in ("OBSERVED", "PROBE", "DFC", "OBS_within_tissue",
                    "PROBE_within_tissue", "DFC_within_tissue") if c in R.columns]
S = (R.groupby(["marker", "drug"])
       .agg(folds=("fold", "size"), n_pos=("n_pos", "mean"),
            n_neg=("n_neg", "mean"), **{c: (c, "mean") for c in cols})
       .reset_index())
S.to_csv(run.dir / "probe_auc_summary.csv", index=False)

pd.set_option("display.width", 220)
print("\nAUC separating marker-positive from marker-negative HELD-OUT cells "
      "(mean over folds)")
print(S.round(3).to_string(index=False))
print("\nMean over drug-marker pairs:")
print(S[cols].mean().round(3).to_string())

text = (S.round(3).to_string(index=False) + "\n\nmean over pairs\n"
        + S[cols].mean().round(3).to_string() + "\n\n"
        "PROBE is a ridge regression fitted per drug on the omics of that fold's\n"
        "training cells. Panel, folds, cells and AUC definitions are identical to\n"
        "main_recovery.py; only the predictor differs.\n")
(run.dir / "summary.txt").write_text(text)

if "PROBE_within_tissue" in S.columns:
    v = S.dropna(subset=["OBS_within_tissue", "PROBE_within_tissue"])
    msg = (f"within tissue, {len(v)} pairs: observed "
           f"{v.OBS_within_tissue.mean():.3f}, probe "
           f"{v.PROBE_within_tissue.mean():.3f}")
    if "DFC_within_tissue" in v.columns:
        msg += f", DeepFusionCDR {v.DFC_within_tissue.mean():.3f}"
    print("\n" + msg)
    log(run, msg)

finish_run(run, "ok", f"{len(S)} pairs")
print(f"\nEverything is in {run.dir}")
