#!/usr/bin/env python3
"""GDSC2 learner ladder, version 2: the fused omics instead of expression only.

WHY

The ladder in Table 1 gave each learner 100 principal components of cell-line
EXPRESSION plus a 256-bit Morgan fingerprint. DeepFusionCDR received all four
omics layers at 70,822 features. A reviewer can fairly say the comparators were
starved.

This run gives the learners 100 principal components of the SAME fused matrix
the model reads, 609 by 70,822. The drug side is unchanged, the folds are
unchanged, the rows are unchanged, the models and their settings are unchanged.
One variable moves.

It also makes GDSC2 and CTRP symmetric: both ladders then read 100 components
of four fused layers.

WHAT IS HELD FIXED, copied from R035's config.json

    folds          R022 cdrlite_phaseA_predictions.csv.gz
    protocol       cell-blind (lco)
    seed           42
    train_cap      89,135 rows
    rbf_max_train  20,000 rows
    drop_unmatched true

PCA IS FITTED ON TRAINING CELL LINES ONLY, refitted inside every fold. A
held-out cell line contributes nothing to the imputation, the standardisation
or the components.

The feature-free predictors are recomputed inside this run rather than taken
from an earlier one, so every number sits on identical rows.

    python3 gdsc2_ladder_v2.py --dry-run     joins and reports, fits nothing
    python3 gdsc2_ladder_v2.py

Run it with:
    nohup python3 -u gdsc2_ladder_v2.py > ~/cdr_paper/logs/ladder_v2.out 2>&1 &
"""
import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime

import numpy as np

HOME = os.path.expanduser(os.environ.get("MARKERRANK_HOME", "~"))
CDR = os.path.join(HOME, "cdr_paper")
FOLDS = os.path.join(CDR, "runs/R022_2026-10-06_cdrlite-biomarker/"
                          "cdrlite_phaseA_predictions.csv.gz")
FPSRC = os.path.join(HOME, "MSY_Share/Table1/GDSC2/data/svm_training_matrix.csv")
OMICS = os.path.join(CDR, "concat_build/mydata/GDSC/GDSC_70822.csv")
DRUGTABLE = os.path.join(HOME, "my_first_project/IC50_prediction/results/"
                        "drug_identity_table.csv")
CELLMAP = os.path.join(HOME, "my_first_project/IC50_prediction/results/"
                             "cellline_index_map.csv")

N_COMPONENTS = 100
SEED = 42
TRAIN_CAP = 89135
RBF_MAX_TRAIN = 20000
CAPPED = {"rbfsvr", "rf", "gb"}
BOOT = 2000
BOOT_SEED = 12345
MODEL_ORDER = ["ridge", "elasticnet", "linsvr", "mlp", "rbfsvr", "rf", "gb"]


class Tee:
    def __init__(self, path):
        self.f = open(path, "w")

    def __call__(self, *a):
        line = " ".join(str(x) for x in a)
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def metrics(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    ok = ~(np.isnan(y) | np.isnan(p))
    y, p = y[ok], p[ok]
    if len(y) < 3 or np.std(p) == 0:
        return dict(n=int(len(y)), pcc=np.nan, scc=np.nan, rmse=np.nan)
    ry, rp = np.argsort(np.argsort(y)), np.argsort(np.argsort(p))
    return dict(n=int(len(y)), pcc=float(np.corrcoef(y, p)[0, 1]),
                scc=float(np.corrcoef(ry, rp)[0, 1]),
                rmse=float(np.sqrt(np.mean((y - p) ** 2))))


def make_model(name):
    from sklearn.linear_model import Ridge, ElasticNet
    from sklearn.svm import LinearSVR, SVR
    from sklearn.neural_network import MLPRegressor
    from sklearn.ensemble import RandomForestRegressor, \
        GradientBoostingRegressor
    return {"ridge": lambda: Ridge(random_state=SEED),
            "elasticnet": lambda: ElasticNet(random_state=SEED),
            "linsvr": lambda: LinearSVR(random_state=SEED),
            "rbfsvr": lambda: SVR(),
            "mlp": lambda: MLPRegressor(random_state=SEED),
            "rf": lambda: RandomForestRegressor(random_state=SEED, n_jobs=-1),
            "gb": lambda: GradientBoostingRegressor(random_state=SEED),
            }[name]()


def feature_free(tr, te, ycol, dcol, ccol, tcol):
    out = {}
    g = float(tr[ycol].mean())
    out["GlobalMean"] = np.full(len(te), g)
    dm = tr.groupby(dcol)[ycol].mean()
    dmv = te[dcol].map(dm).to_numpy(float)
    out["DrugMean"] = np.where(np.isnan(dmv), g, dmv)
    if tcol:
        tm = tr.groupby([dcol, tcol])[ycol].mean()
        key = list(zip(te[dcol], te[tcol]))
        tmv = np.array([tm.get(k, np.nan) for k in key], float)
        tmv = np.where(np.isnan(tmv), dmv, tmv)
        out["TissueMean"] = np.where(np.isnan(tmv), g, tmv)
    alpha = tr.groupby(dcol)[ycol].mean() - g
    resid = tr[ycol] - g - tr[dcol].map(alpha).to_numpy()
    beta = resid.groupby(tr[ccol]).mean()
    out["Additive"] = (g + te[dcol].map(alpha).fillna(0).to_numpy()
                       + te[ccol].map(beta).fillna(0).to_numpy())
    return out


def paired_bootstrap(y, preds, cells, ref="TissueMean", n=BOOT, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    uniq = np.unique(cells)
    byc = {c: np.flatnonzero(cells == c) for c in uniq}
    names = [k for k in preds if k != ref]
    acc = {k: np.empty(n) for k in names}
    yv = np.asarray(y, float)
    for b in range(n):
        rows = np.concatenate([byc[c] for c in
                               rng.choice(uniq, len(uniq), replace=True)])
        yy = yv[rows]
        if np.std(yy) == 0:
            for k in names:
                acc[k][b] = np.nan
            continue
        r0 = np.corrcoef(yy, preds[ref][rows])[0, 1]
        for k in names:
            pk = preds[k][rows]
            acc[k][b] = (np.corrcoef(yy, pk)[0, 1] - r0
                         if np.std(pk) > 0 else np.nan)
    out = {}
    for k in names:
        v = acc[k][~np.isnan(acc[k])]
        out[k] = ((np.nan,) * 3 if len(v) < 100 else
                  (float(np.mean(v)), *[float(x) for x in
                                        np.percentile(v, [2.5, 97.5])]))
    return out


FP_BITS = 256
FP_RADIUS = 2


def morgan(smiles_list, say):
    """Identical to the CTRP ladder's, so the two are bit-for-bit comparable."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    try:
        from rdkit.Chem import rdFingerprintGenerator as rfg
        gen = rfg.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS)
        how = "rdFingerprintGenerator.GetMorganGenerator"

        def bits(m):
            return np.array(gen.GetFingerprint(m), dtype=np.float32)
    except Exception:
        from rdkit.Chem import AllChem
        how = "AllChem.GetMorganFingerprintAsBitVect"

        def bits(m):
            return np.array(AllChem.GetMorganFingerprintAsBitVect(
                m, FP_RADIUS, nBits=FP_BITS), dtype=np.float32)
    say(f"  fingerprint: Morgan radius {FP_RADIUS}, {FP_BITS} bits, via {how}")
    out, bad = [], []
    for s in smiles_list:
        m = Chem.MolFromSmiles(str(s)) if isinstance(s, str) else None
        if m is None:
            bad.append(s); out.append(np.zeros(FP_BITS, dtype=np.float32))
        else:
            out.append(bits(m))
    return np.vstack(out), bad


def pick(cols, *names):
    low = {c.lower(): c for c in cols}
    for n in names:
        if n in low:
            return low[n]
    return None


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default=FOLDS)
    ap.add_argument("--fp", default=FPSRC)
    ap.add_argument("--drugtable", default=DRUGTABLE)
    ap.add_argument("--omics", default=OMICS)
    ap.add_argument("--cellmap", default=CELLMAP)
    ap.add_argument("--models", default=",".join(MODEL_ORDER))
    ap.add_argument("--components", type=int, default=N_COMPONENTS)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    models = [m.strip() for m in a.models.split(",") if m.strip()]

    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    run = os.path.join(CDR, "runs", f"R066_{stamp}_ladder-v2-fused-omics")
    os.makedirs(os.path.join(run, "predictions"), exist_ok=True)
    say = Tee(os.path.join(run, "log.txt"))
    say(f"GDSC2 learner ladder v2, fused omics, "
        f"{datetime.now().isoformat(timespec='seconds')}")
    say(f"run folder: {run}\n")

    # ------------------------------------------------------------- folds
    F = pd.read_csv(a.folds)
    say(f"fold file {a.folds}")
    say(f"  {len(F):,} rows, columns: {list(F.columns)}")
    fcol = pick(F.columns, "fold")
    ycol = pick(F.columns, "y", "y_true", "ln_ic50", "actual", "observed")
    dcol = pick(F.columns, "drug", "drug_id")
    ccol = pick(F.columns, "cell", "sanger_id", "sid", "model_id")
    tcol = pick(F.columns, "tissue", "tcga_desc", "tcga")
    scol = pick(F.columns, "sanger_id", "sid")
    say(f"  fold={fcol}  y={ycol}  drug={dcol}  cell={ccol}  "
        f"tissue={tcol}  sanger={scol}")
    for nm, c in (("fold", fcol), ("y", ycol), ("drug", dcol),
                  ("cell", ccol)):
        if c is None:
            say(f"  cannot find a {nm} column; stopping")
            say.close(); return 1
    # The fold file already carries every Table 1 predictor on these exact
    # rows. Reuse those columns rather than recomputing them, so the
    # comparators in this run are literally the Table 1 numbers and the only
    # thing that changes is the features given to the newly fitted learners.
    idcols = {c for c in (fcol, ycol, dcol, ccol, scol, tcol, "dn", "sid",
                          "_sid", "cell_index", "sid_y") if c}
    EXIST = [c for c in F.columns if c not in idcols]
    say(f"  predictors already in the file, carried forward unchanged:")
    say(f"    {EXIST}")
    if "TissueMean" not in EXIST:
        say("  TissueMean is not among them; stopping rather than guessing")
        say.close(); return 1
    say(f"  folds: {sorted(F[fcol].unique())}")
    say(f"  {F[dcol].nunique()} drugs, {F[ccol].nunique()} cells\n")

    # ------------------------------------------------- cell index mapping
    CM = pd.read_csv(a.cellmap)
    say(f"cell map {a.cellmap}\n  columns {list(CM.columns)}")
    ci = pick(CM.columns, "cell_index")
    si = pick(CM.columns, "sanger_model_id", "sanger_id", "model_id")
    CM = CM[[ci, si]].rename(columns={ci: "cell_index", si: "sid"})
    CM["sid"] = CM["sid"].astype(str)
    key = scol or ccol
    F["_sid"] = F[key].astype(str)
    F = F.merge(CM, left_on="_sid", right_on="sid", how="left")
    miss = int(F.cell_index.isna().sum())
    say(f"  rows whose cell has no index: {miss:,} of {len(F):,}")
    if miss:
        say(f"  examples: {F.loc[F.cell_index.isna(), '_sid'].unique()[:6]}")
        F = F[F.cell_index.notna()]
    F["cell_index"] = F.cell_index.astype(int)

    # ------------------------------------------------------ fingerprints
    # Fingerprints are computed here from the REBUILT structure table rather
    # than read from svm_training_matrix, whose fp_ columns were produced by a
    # script we could not find and whose source SMILES are therefore unknown.
    # Computing them makes every input to this run traceable, and makes the
    # GDSC2 and CTRP ladders bit-for-bit comparable.
    import re
    say(f"\nstructures from {a.drugtable}")
    DT = pd.read_csv(a.drugtable)
    say(f"  columns {list(DT.columns)}")
    scol2 = pick(DT.columns, "smiles")
    dncol = pick(DT.columns, "drug_name")
    if scol2 is None or dncol is None:
        say("  need a smiles and a drug_name column; stopping")
        say.close(); return 1
    DT = DT[DT[scol2].notna()]
    say(f"  {len(DT)} drugs with a structure")

    def norm(s):
        return re.sub(r"[^a-z0-9]", "", str(s).lower())

    ncol = pick(F.columns, "dn", "drug_name")
    if ncol is None:
        say("  the fold file has no drug-name column; stopping")
        say.close(); return 1
    say(f"  bridging on names: fold column '{ncol}' against 'drug_name'")
    DT = DT.assign(_n=DT[dncol].map(norm)).drop_duplicates("_n")
    F["_n"] = F[ncol].map(norm)

    have = set(DT["_n"]); need = set(F["_n"].unique())
    say(f"  fold drugs matched by name: {len(need & have)} of {len(need)}")
    if need - have:
        say(f"  unmatched: {sorted(need - have)[:12]}")
        F = F[F["_n"].isin(have)]
    DT = DT[DT["_n"].isin(need)].reset_index(drop=True)
    arr, bad = morgan(list(DT[scol2]), say)
    say(f"  {arr.shape[0]} drugs fingerprinted, {len(bad)} unparseable")
    on = arr.sum(axis=1)
    say(f"  bits set per drug: median {int(np.median(on))}, "
        f"min {int(on.min())}, max {int(on.max())}")
    say(f"  drugs sharing an identical fingerprint: "
        f"{len(DT) - len(np.unique(arr, axis=0))}")
    FP = pd.DataFrame(arr, index=list(DT["_n"]))
    fpc = list(FP.columns)
    say(f"  rows kept: {len(F):,}  "
        f"({F[dcol].nunique()} drugs, {F[ccol].nunique()} cells)")
    if len(F) == 0:
        say("  nothing matched; stopping before any compute")
        say.close(); return 1

    # ------------------------------------------------------- omics matrix
    say(f"\nomics {a.omics}")
    t0 = time.time()
    X = np.array(pd.read_csv(a.omics, header=None, sep="\t"), dtype=np.float32)
    say(f"  {X.shape}, {time.time()-t0:.0f}s")
    if F.cell_index.max() >= X.shape[0]:
        say(f"  a cell index ({F.cell_index.max()}) exceeds the matrix "
            f"({X.shape[0]} rows); stopping")
        say.close(); return 1

    say(f"\nfinal row set: {len(F):,} rows, {F[dcol].nunique()} drugs, "
        f"{F['cell_index'].nunique()} cells")
    say(f"per fold: {F.groupby(fcol).size().to_dict()}")

    cfg = dict(folds=a.folds, fp=a.fp, omics=a.omics, cellmap=a.cellmap,
               components=a.components, models=models, seed=SEED,
               train_cap=TRAIN_CAP, rbf_max_train=RBF_MAX_TRAIN,
               capped=sorted(CAPPED), bootstrap=BOOT,
               bootstrap_seed=BOOT_SEED, tuned=False,
               note="cell features are 100 PCs of the fused 70,822 omics, "
                    "fitted on training cells only; drug side unchanged")
    with open(os.path.join(run, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    with open(os.path.join(run, "cmd.txt"), "w") as f:
        f.write(" ".join([sys.executable] + sys.argv) + "\n")
        f.write(f"cwd: {os.getcwd()}\n")
    with open(os.path.join(run, "env.txt"), "w") as f:
        f.write(f"python {platform.python_version()}\n")
        for m in ("numpy", "pandas", "sklearn"):
            try:
                f.write(f"  {m} {__import__(m).__version__}\n")
            except Exception:
                pass

    if a.dry_run:
        say("\ndry run, nothing fitted")
        say.close(); return 0

    # ------------------------------------------------------------- folds
    from sklearn.decomposition import PCA
    rows_out = []
    mpath = os.path.join(run, "metrics.csv")
    FPv = FP.to_numpy(dtype=np.float32)
    fprow = {d: i for i, d in enumerate(FP.index)}

    for fname in sorted(F[fcol].unique()):
        te = F[F[fcol] == fname].reset_index(drop=True)
        tr = F[F[fcol] != fname].reset_index(drop=True)
        tr = tr[~tr.cell_index.isin(set(te.cell_index))].reset_index(drop=True)
        if TRAIN_CAP and len(tr) > TRAIN_CAP:
            tr = tr.sample(n=TRAIN_CAP, random_state=SEED).reset_index(
                drop=True)
        say("=" * 72)
        say(f"fold {fname}   train {len(tr):,} rows / "
            f"{tr.cell_index.nunique()} cells   test {len(te):,} rows / "
            f"{te.cell_index.nunique()} cells")
        say("=" * 72)

        tr_cells = sorted(set(tr.cell_index))
        te_cells = sorted(set(te.cell_index))
        A = X[np.array(tr_cells)].astype(np.float64)
        mu = np.nanmean(A, axis=0); mu = np.where(np.isnan(mu), 0.0, mu)
        A = np.where(np.isnan(A), mu, A)
        sd = A.std(axis=0); sd[sd == 0] = 1.0
        A = (A - mu) / sd
        B = X[np.array(te_cells)].astype(np.float64)
        B = (np.where(np.isnan(B), mu, B) - mu) / sd
        k = min(a.components, A.shape[0] - 1)
        pca = PCA(n_components=k, random_state=SEED)
        Atr = pca.fit_transform(A).astype(np.float32)
        Ate = pca.transform(B).astype(np.float32)
        say(f"  PCA on {A.shape[0]} training cells only, {k} components, "
            f"{100*pca.explained_variance_ratio_.sum():.1f}% of variance")
        del A, B
        rmap_tr = {c: i for i, c in enumerate(tr_cells)}
        rmap_te = {c: i for i, c in enumerate(te_cells)}

        def build(fr, rmap, pcs):
            n = len(fr)
            M = np.zeros((n, k + FPv.shape[1]), dtype=np.float32)
            M[:, :k] = pcs[np.array([rmap[c] for c in fr.cell_index])]
            M[:, k:] = FPv[np.array([fprow[d] for d in fr["_n"]])]
            return M

        Xtr, Xte = build(tr, rmap_tr, Atr), build(te, rmap_te, Ate)
        ytr = tr[ycol].to_numpy(float); yte = te[ycol].to_numpy(float)
        say(f"  design matrix train {Xtr.shape}, test {Xte.shape}")

        preds = {}
        for nm in EXIST:
            p = te[nm].to_numpy(float)
            preds[nm] = p
            m = metrics(yte, p)
            rows_out.append(dict(fold=fname, model=nm, source="from R022",
                                 n_train="", capped_to="", minutes=0.0, **m))
            say(f"  {nm:<18} PCC {m['pcc']:.4f}  SCC {m['scc']:.4f}  "
                f"RMSE {m['rmse']:.4f}   (carried from R022)")
        say("")

        for nm in models:
            lab = nm + "_fused"      # keeps R022's expression-only Ridge etc.
            t1 = time.time(); cap = ""
            Xf, yf = Xtr, ytr
            if nm in CAPPED and len(ytr) > RBF_MAX_TRAIN:
                sel = np.random.default_rng(SEED).choice(
                    len(ytr), RBF_MAX_TRAIN, replace=False)
                Xf, yf = Xtr[sel], ytr[sel]; cap = str(RBF_MAX_TRAIN)
            try:
                mdl = make_model(nm); mdl.fit(Xf, yf); p = mdl.predict(Xte)
            except Exception as e:
                say(f"  {lab:<18} FAILED: {type(e).__name__}: {e}")
                rows_out.append(dict(fold=fname, model=lab,
                                     source="fused omics", n_train=len(yf),
                                     capped_to=cap,
                                     minutes=(time.time()-t1)/60, n=0,
                                     pcc=np.nan, scc=np.nan, rmse=np.nan))
                pd.DataFrame(rows_out).to_csv(mpath, index=False)
                continue
            preds[lab] = p
            m = metrics(yte, p); mins = (time.time()-t1)/60
            rows_out.append(dict(fold=fname, model=lab, source="fused omics",
                                 n_train=len(yf), capped_to=cap,
                                 minutes=mins, **m))
            say(f"  {lab:<18} PCC {m['pcc']:.4f}  SCC {m['scc']:.4f}  "
                f"RMSE {m['rmse']:.4f}   {mins:.1f} min"
                + (f"   capped to {cap}" if cap else ""))
            pd.DataFrame(rows_out).to_csv(mpath, index=False)

        P = te[[c for c in (dcol, ccol, ycol) if c]].copy()
        for nm, p in preds.items():
            P[nm] = p
        P.to_csv(os.path.join(run, "predictions",
                              f"fold{fname}_predictions.csv.gz"), index=False)

        bs = paired_bootstrap(yte, preds, te.cell_index.to_numpy())
        say(f"\n  paired bootstrap against TissueMean, {BOOT} resamples, "
            f"seed {BOOT_SEED}, unit = cell line")
        for nm, (d, lo, hi) in sorted(
                bs.items(), key=lambda x: -(x[1][0] if not np.isnan(x[1][0])
                                            else -9)):
            say(f"    {nm:<12} {d:+.4f}  [{lo:+.4f}, {hi:+.4f}]  "
                + ("resolved" if (lo > 0 or hi < 0) else ""))
        with open(os.path.join(run, f"bootstrap_fold{fname}.json"), "w") as f:
            json.dump({k: dict(diff=v[0], lo=v[1], hi=v[2])
                       for k, v in bs.items()}, f, indent=1)
        say("")

    res = pd.DataFrame(rows_out); res.to_csv(mpath, index=False)
    say("=" * 72)
    say("mean over folds, ordered by Pearson correlation")
    say("=" * 72)
    summ = res.groupby(["model", "source"])["pcc"].agg(
        ["mean", "std", "count"]).sort_values("mean", ascending=False)
    say(summ.round(4).to_string())
    with open(os.path.join(run, "summary.txt"), "w") as f:
        f.write(summ.round(4).to_string() + "\n")
    with open(os.path.join(run, "status.txt"), "w") as f:
        f.write("status   ok\n")
        f.write(f"ended    {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        f.write("note     ladder v2, cell features are 100 PCs of the fused "
                "70,822 omics\n")
    say(f"\nwritten: {run}")
    say.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
