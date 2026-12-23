#!/usr/bin/env python
"""
cdrlite_recovery.py -- does CDR-Lite carry the marker signal the transformer loses?

This trains CDR-Lite on the SAME cell-blind folds as the phaseA run and scores the
SAME held-out cells, then puts its predictions through the SAME recovery test --
same 21 drug-marker pairs, same within-tissue AUC, same strata. The only thing that
differs from DeepFusionCDR's column is the model.

    python cdrlite_recovery.py \\
      --pred     ~/my_first_project/paper/runs/6_phaseA/phaseA_predictions.csv.gz \\
      --drugmap  ~/my_first_project/IC50_prediction/results/drug_index_map.csv \\
      --cellmap  ~/my_first_project/IC50_prediction/results/cellline_index_map.csv \\
      --features ~/MSY_Share/Table1/GDSC2/data/svm_training_matrix.csv \\
      --mut      ~/my_first_project/Cellline_feature_mining/fea_rebuilt/mutation_rebuilt.csv \\
      --cnv      ~/my_first_project/Cellline_feature_mining/fea_rebuilt/cnv_rebuilt.csv \\
      --out      ~/cdr_paper --dry-run

Drop --dry-run to train. One model per fold, all drugs together, exactly as
DeepFusionCDR is a single shared model -- so this is a like-for-like comparison, not
the per-drug probe.

Validation for early stopping is cell-blind too: 10% of the training cells of each
fold are held out, so the checkpoint never sees a training cell's response either.
A cell line held out in the fold being scored is also removed from training even if
another fold's rows contain it, and the count is logged.

The reported CDR-Lite AUC is the mean over seeds of a SINGLE model's AUC, because
the published column is one run. Averaging the seeds' predictions first would make
CDR-Lite quieter than anything it is being compared with; that ensemble is reported
separately and labelled as a diagnostic.

Three answers are possible and all three are publishable:
  CDR-Lite near the probe (~0.58)  -> fusion discards biology a simpler path keeps
  CDR-Lite near DFC (~0.51)        -> the loss is general, a statement about the task
  CDR-Lite between them            -> report where it lands, with the interval

Worth saying out loud before the numbers arrive: CDR-Lite reads a fingerprint and
expression components. It never sees mutation or copy number, and every marker in
the panel is one or the other. If it still separates marker-positive cells better
than the model that does read those layers, that is the finding, not a mistake.
"""
import argparse
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE / "lib", HERE.parent / "scripts" / "lib"):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from features import load as load_features              # noqa: E402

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
for k in ("pred", "drugmap", "cellmap", "features", "mut", "cnv"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--epochs", type=int, default=200)
ap.add_argument("--patience", type=int, default=10)
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--min_pos", type=int, default=3)
ap.add_argument("--report", type=int, default=10)
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--out", default="~/cdr_paper")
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


def marker(name):
    if name == "BRAF mut":       return MUT["BRAF"] > 0
    if name == "KRAS/NRAS mut":  return (MUT["KRAS"] > 0) | (MUT["NRAS"] > 0)
    if name == "EGFR mut":       return MUT["EGFR"] > 0
    if name == "PIK3CA mut":     return MUT["PIK3CA"] > 0
    if name == "ERBB2 gain":     return CNV["ERBB2"] > 0
    if name == "TP53 wild-type": return MUT["TP53"] == 0
    raise KeyError(name)


# --------------------------------------- CDR-Lite's own features, by drug and cell
F, lay = load_features(X(a.features), target=None, verbose=False,
                       require_target=False)
fd = next(c for c in F.columns if c.lower() == "drug_name")
fc = next(c for c in F.columns if c.lower() == "sanger_id")
F["_dn"] = F[fd].map(norm)
DRUGF = F.groupby("_dn")[lay.drug].first()
CELLF = F.groupby(F[fc].astype(str))[lay.cell].first()
print(f"[feat ] {len(DRUGF)} drugs x {len(lay.drug)} fingerprint bits, "
      f"{len(CELLF)} cells x {len(lay.cell)} expression components")

C = pd.read_csv(X(a.cellmap))
ccol = [c for c in C.columns if "index" in c.lower()][0]
scol = max((c for c in C.columns if c != ccol),
           key=lambda c: C[c].astype(str).isin(set(MUT.index.astype(str))).mean())
i2s = dict(zip(C[ccol].astype(int), C[scol].astype(str)))

D = pd.read_csv(X(a.drugmap))
dcol = [c for c in D.columns if "index" in c.lower()][0]
ncol = [c for c in D.columns if "name" in c.lower()][0]
i2d = dict(zip(D[dcol].astype(int), D[ncol].map(norm)))
n2i = {}
for i, n in zip(D[dcol].astype(int), D[ncol]):
    n2i.setdefault(norm(n), []).append(i)

P = pd.read_csv(X(a.pred))
W = P.groupby(["fold", "drug", "cell"], as_index=False).y.mean()
piv = P.pivot_table(index=["fold", "drug", "cell"], columns="model",
                    values="p").reset_index()
W = W.merge(piv, on=["fold", "drug", "cell"], how="left")
W["sid"] = W.cell.map(i2s)
W["dn"] = W.drug.map(i2d)

before = len(W)
W = W[W.sid.isin(set(CELLF.index)) & W.dn.isin(set(DRUGF.index))].reset_index(drop=True)
print(f"[pred ] {before:,} held-out rows -> {len(W):,} with CDR-Lite features "
      f"({before - len(W):,} dropped)")
folds = [int(f) for f in sorted(W.fold.unique())]
print(f"[pred ] folds {folds}, {W.cell.nunique()} cells, {W.drug.nunique()} drugs")
have_dfc = "DeepFusionCDR" in W.columns
have_tis = "TissueMean" in W.columns
print(f"[pred ] DeepFusionCDR column: {have_dfc}; TissueMean: {have_tis}")

# Are the folds a partition of the cell lines, or four independent draws? If a cell
# is held out in more than one fold then rows belonging to another fold are NOT safe
# training material for this one, and training on them would leak. Measure it here
# so the number is on the record, and exclude those rows below either way.
cells_by_fold = {f: set(W.sid[W.fold == f]) for f in folds}
overlap = sum(len(cells_by_fold[x] & cells_by_fold[y])
              for i, x in enumerate(folds) for y in folds[i + 1:])
print(f"[fold ] cells shared between at least two folds: {overlap} pair-overlaps"
      + ("  (folds are a clean partition)" if overlap == 0 else
         "  -> those rows are dropped from training, see the per-fold log"))

pairs, seen = [], set()
for mk, dn in PANEL:
    if (mk, dn) in seen:
        continue
    seen.add((mk, dn))
    if dn not in set(W.dn):
        print(f"[skip ] {dn}: not in this dataset")
        continue
    try:
        marker(mk)
    except KeyError as e:
        print(f"[skip ] {mk}: gene {e} not in the omics matrix")
        continue
    pairs.append((mk, dn))
print(f"[panel] {len(pairs)} drug-marker pairs testable")

if a.dry_run:
    print("\n--dry-run: joins checked, nothing trained, nothing written.")
    raise SystemExit(0)

import torch                                                   # noqa: E402
from torch import nn                                           # noqa: E402
from sklearn.preprocessing import StandardScaler               # noqa: E402


def build(n_drug, n_cell, width=128):
    class Lite(nn.Module):
        def __init__(self):
            super().__init__()
            self.d = nn.Sequential(nn.Linear(n_drug, 256), nn.ReLU(),
                                   nn.Dropout(0.1), nn.Linear(256, width), nn.ReLU())
            self.c = nn.Sequential(nn.Linear(n_cell, 256), nn.ReLU(),
                                   nn.Dropout(0.1), nn.Linear(256, width), nn.ReLU())
            self.h = nn.Sequential(nn.Linear(2 * width, 256), nn.ReLU(),
                                   nn.Dropout(0.1), nn.Linear(256, 64), nn.ReLU(),
                                   nn.Linear(64, 1))

        def forward(self, xd, xc):
            return self.h(torch.cat([self.d(xd), self.c(xc)], 1)).squeeze(1)

    return Lite()


Xd_all = DRUGF.loc[W.dn.values].to_numpy(dtype=np.float32)
Xc_all = CELLF.loc[W.sid.values].to_numpy(dtype=np.float32)
y_all = W.y.to_numpy(dtype=np.float32)

run = start_run("cdrlite-recovery", config=vars(a), root=a.out)
log(run, f"{len(W):,} rows, {len(folds)} folds, {len(pairs)} pairs, "
         f"{a.seeds} seed(s)")
dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")

preds = np.full((a.seeds, len(W)), np.nan, dtype=np.float32)
t0 = time.time()
for s in range(1, a.seeds + 1):
    for f in folds:
        te = np.where(W.fold.values == f)[0]
        te_cells = set(W.sid.values[te])
        other = W.fold.values != f
        safe = ~np.isin(W.sid.values, list(te_cells))
        tr_all = np.where(other & safe)[0]
        leaked = int((other & ~safe).sum())
        if leaked:
            log(run, f"  seed {s} fold {f}: {leaked:,} rows from other folds "
                     f"involve a test cell line and were excluded from training")
        rng = np.random.default_rng(1000 * s + int(f))
        tr_cells = np.array(sorted(set(W.sid.values[tr_all])))
        va_cells = set(rng.choice(tr_cells, max(1, len(tr_cells) // 10),
                                  replace=False).tolist())
        isva = np.array([c in va_cells for c in W.sid.values[tr_all]])
        tr, va = tr_all[~isva], tr_all[isva]

        sd = StandardScaler().fit(Xd_all[tr])
        sc = StandardScaler().fit(Xc_all[tr])
        Td = torch.tensor(sd.transform(Xd_all).astype(np.float32))
        Tc = torch.tensor(sc.transform(Xc_all).astype(np.float32))
        Ty = torch.tensor(y_all)

        torch.manual_seed(s)
        model = build(Xd_all.shape[1], Xc_all.shape[1]).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
        lossf = nn.MSELoss()
        best, best_state, bad = np.inf, None, 0
        for ep in range(1, a.epochs + 1):
            model.train()
            perm = np.random.permutation(tr)
            for i in range(0, len(perm), a.batch):
                b = torch.from_numpy(np.ascontiguousarray(perm[i:i + a.batch]))
                opt.zero_grad()
                lossf(model(Td[b].to(dev), Tc[b].to(dev)), Ty[b].to(dev)).backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                pv = []
                for i in range(0, len(va), 8192):
                    b = torch.from_numpy(np.ascontiguousarray(va[i:i + 8192]))
                    pv.append(model(Td[b].to(dev), Tc[b].to(dev)).cpu().numpy())
                pv = np.concatenate(pv)
            vr = float(np.sqrt(np.mean((y_all[va] - pv) ** 2)))
            if ep % a.report == 0 or ep == 1:
                log(run, f"  seed {s} fold {f} epoch {ep:>3}  val RMSE {vr:.4f}")
            if vr < best - 1e-5:
                best, bad = vr, 0
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= a.patience:
                    break
        if best_state:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            pt = []
            for i in range(0, len(te), 8192):
                b = torch.from_numpy(np.ascontiguousarray(te[i:i + 8192]))
                pt.append(model(Td[b].to(dev), Tc[b].to(dev)).cpu().numpy())
        preds[s - 1, te] = np.concatenate(pt)
        log(run, f"  seed {s} fold {f}: trained on {len(tr):,}, validated on "
                 f"{len(va):,}, scored {len(te):,}; best val RMSE {best:.4f}")

W["CDR-Lite"] = preds.mean(axis=0)
for s in range(a.seeds):
    W[f"CDR-Lite_seed{s+1}"] = preds[s]
W.to_csv(run.dir / "cdrlite_phaseA_predictions.csv.gz", index=False)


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


rows = []
for mk, dn in pairs:
    m = marker(mk)
    for f in folds:
        g = W[(W.fold == f) & (W.dn == dn)].copy()
        g["pos"] = g.sid.map(m)
        g = g.dropna(subset=["pos"])
        pos = g.pos.astype(bool).values
        if pos.sum() < a.min_pos or (~pos).sum() < a.min_pos:
            continue
        st = np.round(g["TissueMean"].values, 6) if have_tis else None
        r = dict(marker=mk, drug=dn, fold=f, n_pos=int(pos.sum()),
                 n_neg=int((~pos).sum()),
                 OBSERVED=auc(pos, g.y.values))
        if have_tis:
            r["OBS_within_tissue"], _ = auc_within(pos, g.y.values, st)

        # One seed of CDR-Lite against one run of DeepFusionCDR. Averaging the
        # seeds' PREDICTIONS first would hand CDR-Lite a noise reduction the
        # published column never had, so the headline is the mean of the per-seed
        # AUCs. The ensemble is kept beside it, labelled, as a diagnostic only.
        for s in range(1, a.seeds + 1):
            col = f"CDR-Lite_seed{s}"
            r[f"CDRLite_s{s}"] = auc(pos, g[col].values)
            if have_tis:
                r[f"CDRLite_s{s}_within_tissue"], _ = auc_within(
                    pos, g[col].values, st)
        r["CDRLite_ensemble"] = auc(pos, g["CDR-Lite"].values)
        if have_tis:
            r["CDRLite_ensemble_within_tissue"], _ = auc_within(
                pos, g["CDR-Lite"].values, st)

        if have_dfc:
            r["DFC"] = auc(pos, g["DeepFusionCDR"].values)
            if have_tis:
                r["DFC_within_tissue"], _ = auc_within(
                    pos, g["DeepFusionCDR"].values, st)
        rows.append(r)

R = pd.DataFrame(rows)
if R.empty:
    finish_run(run, "failed", "no pair had enough held-out cells")
    raise SystemExit("[stop] no pair had enough positive and negative cells")
R.to_csv(run.dir / "cdrlite_recovery_by_fold.csv", index=False)

seed_cols = [f"CDRLite_s{s}" for s in range(1, a.seeds + 1)]
seed_win = [c + "_within_tissue" for c in seed_cols]
avg = [c for c in R.columns if c not in ("marker", "drug", "fold")]
S = (R.groupby(["marker", "drug"])
       .agg(folds=("fold", "size"), **{c: (c, "mean") for c in avg})
       .reset_index())

# the headline: one seed's AUC, averaged over seeds -- not the AUC of the average
S["CDRLite"] = S[seed_cols].mean(axis=1)
S["CDRLite_seed_spread"] = S[seed_cols].max(axis=1) - S[seed_cols].min(axis=1)
if have_tis:
    S["CDRLite_within_tissue"] = S[seed_win].mean(axis=1)

cols = [c for c in ("OBSERVED", "CDRLite", "DFC", "CDRLite_ensemble",
                    "OBS_within_tissue", "CDRLite_within_tissue",
                    "DFC_within_tissue", "CDRLite_ensemble_within_tissue")
        if c in S.columns]
show = ["marker", "drug", "folds", "n_pos", "n_neg"] + cols + \
       ["CDRLite_seed_spread"]
S.to_csv(run.dir / "cdrlite_recovery_summary.csv", index=False)

pd.set_option("display.width", 240)
print("\nAUC separating marker-positive from marker-negative HELD-OUT cells")
print(S[show].round(3).to_string(index=False))
print("\nMean over drug-marker pairs:")
print(S[cols].mean().round(3).to_string())

msg = ""
if "CDRLite_within_tissue" in S.columns:
    v = S.dropna(subset=["OBS_within_tissue", "CDRLite_within_tissue"])
    msg = (f"within tissue, {len(v)} pairs: observed "
           f"{v.OBS_within_tissue.mean():.3f}, CDR-Lite "
           f"{v.CDRLite_within_tissue.mean():.3f} "
           f"(mean of {a.seeds} seeds; ensemble of the same seeds "
           f"{v.CDRLite_ensemble_within_tissue.mean():.3f})")
    if "DFC_within_tissue" in v.columns:
        msg += f", DeepFusionCDR {v.DFC_within_tissue.mean():.3f}"
    print("\n" + msg)
    log(run, msg)

(run.dir / "summary.txt").write_text(
    S[show].round(3).to_string(index=False) + "\n\nmean over pairs\n"
    + S[cols].mean().round(3).to_string() + "\n\n" + msg + "\n\n"
    "CDR-Lite trained on the same cell-blind folds as the phaseA run, one shared\n"
    "model per fold across all drugs, validation cells held out from training.\n"
    "Panel, strata and AUC definitions identical to main_recovery.py.\n"
    "\nTwo asymmetries to state wherever these numbers appear:\n"
    "  1. CDRLite is the mean over seeds of a SINGLE model's AUC, which is the\n"
    "     like-for-like comparison with one DeepFusionCDR run. CDRLite_ensemble\n"
    "     averages the seeds' predictions first and is therefore quieter than any\n"
    "     single run; it is a diagnostic, not a comparator.\n"
    "  2. CDR-Lite reads a drug fingerprint and expression components only. It\n"
    "     never sees mutation or copy number, and every marker in this panel is a\n"
    "     mutation or a copy-number call. DeepFusionCDR reads all four omics\n"
    "     layers, mutation and copy number among them.\n")
log(run, f"done in {(time.time()-t0)/60:.1f} min")
finish_run(run, "ok", f"{len(S)} pairs, {a.seeds} seeds")
print(f"\nEverything is in {run.dir}")
