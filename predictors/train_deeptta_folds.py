#!/usr/bin/env python3
"""
train_deeptta_folds.py -- DeepTTA on the phaseA cell-blind folds.

The published DeepTTA run used a random pair split, so its predictions cannot enter
the cell-blind table. This trains the SAME model with the SAME hyperparameters on the
SAME four folds DeepFusionCDR, CDR-Lite, SVM and MLP were scored on, so all six sit in
one table on identical rows.

Nothing about the model, the encoder or the optimiser is changed. The only difference
from train_deeptta.py is where the split comes from.

    python train_deeptta_folds.py \\
      --deeptta-dir ~/MSY_Share/Table1/GDSC2/DeepTTA \\
      --data-dir    ~/MSY_Share/Table1/GDSC2/data \\
      --folds-from  ~/cdr_paper/runs/R022_2026-10-06_cdrlite-biomarker/cdrlite_phaseA_predictions.csv.gz \\
      --out ~/cdr_paper --dry-run

Reads from MSY_Share, writes only inside ~/cdr_paper.

Three things it does that the original does not, each matching what the other
cell-blind runs already do:

  * a cell line held out in the fold being scored is removed from TRAINING even when
    another fold contains it, because the phaseA folds are four independent draws
    rather than a partition;
  * validation is cell-blind too -- 10% of each fold's training cell lines are held
    out, so the early-stopping checkpoint never sees a training cell's response;
  * the gene scaler is fitted on that fold's training rows alone.

Predictions are written as predictions/deeptta_matched_folds.csv with drug_name,
sanger_id, fold, y_true and y_pred, which is the format cellblind_table.py reads.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

TARGET_COL = "ln_ic50"
norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())


def log(msg=""):
    print(msg, flush=True)


def load_drugs(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    smile_col = "SMILES" if "SMILES" in df.columns else "smiles"
    out = df[["DRUG_ID", smile_col]].copy()
    out = out.rename(columns={"DRUG_ID": "drug_id", smile_col: "SMILES"})
    out["drug_id"] = out["drug_id"].astype(int)
    out["SMILES"] = out["SMILES"].astype(str)
    out = out[out["SMILES"].str.len() > 0]
    out = out[out["SMILES"].str.lower() != "nan"]
    return out.drop_duplicates("drug_id", keep="first")


def load_cell_pca(path: Path):
    df = pd.read_csv(path)
    pc_cols = [c for c in df.columns if c.startswith("cell_pc_")]
    out = df[["sanger_id"] + pc_cols].copy()
    out["sanger_id"] = out["sanger_id"].astype(str)
    return out.drop_duplicates("sanger_id", keep="first"), pc_cols


def load_pairs(path: Path, drugs: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    pairs = pd.read_csv(path)
    pairs["drug_id"] = pairs["drug_id"].astype(int)
    pairs["sanger_id"] = pairs["sanger_id"].astype(str)
    pairs = pairs.dropna(subset=[TARGET_COL])
    m = pairs.merge(drugs, on="drug_id", how="inner")
    m = m.merge(cells, on="sanger_id", how="inner")
    return m.reset_index(drop=True)


def build_folds(df: pd.DataFrame, folds_file: Path, val_cell_frac: float, seed: int,
                drop_unmatched: bool = False, dropped_total: dict | None = None,
                train_cap: int | None = None):
    """test rows per fold, with the training guard and a cell-blind validation slice"""
    F = pd.read_csv(folds_file)
    need = {"fold", "sid", "dn"}
    missing = need - set(F.columns)
    if missing:
        raise SystemExit(
            f"{folds_file} is missing {sorted(missing)}. Use the predictions file "
            f"written by cdrlite_recovery.py, which carries fold, sid and dn.")
    F["sid"] = F.sid.astype(str)
    F["dn"] = F.dn.astype(str)
    folds = [int(x) for x in sorted(F.fold.unique())]

    if "drug_name" not in df.columns:
        raise SystemExit("the pairs file has no drug_name column, so it cannot be "
                         "matched to the fold source by drug name")
    df = df.copy()
    df["_sid"] = df.sanger_id.astype(str)
    df["_dn"] = df.drug_name.map(norm)
    pos = {}
    for i, k in enumerate(zip(df._sid, df._dn)):
        pos.setdefault(k, []).append(i)
    dup = sum(1 for v in pos.values() if len(v) > 1)
    if dup:
        log(f"  {dup:,} (cell, drug name) keys carry more than one measurement in this "
            f"pairs file. Which one is scored is decided below by matching the "
            f"response the fold file recorded, not by position.")

    have = set(pos)
    F["_ok"] = [t in have for t in zip(F.sid, F.dn)]
    log(f"  fold source: {len(F):,} scored rows, folds {folds}, "
        f"{F.sid.nunique():,} cells, {F.dn.nunique():,} drugs")
    log(f"  {int(F._ok.sum()):,} of them exist in this pairs file "
        f"({int((~F._ok).sum()):,} dropped)")
    F = F[F._ok]
    if F.empty:
        raise SystemExit("no scored row survives the join; check the identifiers")

    # A (cell, drug name) key can match several rows, because one drug name can
    # carry two drug ids with their own measurements. Picking "the first" or "the
    # last" is arbitrary and the other cell-blind runs did not all pick the same
    # one. So the row is chosen by its RESPONSE: among the candidates, take the one
    # whose ln_ic50 equals the value the fold file recorded. That makes this model
    # scored on the identical measurement as every other model in the table, and
    # the check below proves it rather than assuming it.
    if "y" not in F.columns:
        raise SystemExit("the fold file has no y column, so row identity cannot be "
                         "verified. Use the predictions file from "
                         "cdrlite_recovery.py, which carries it.")
    yv = df[TARGET_COL].to_numpy(float)

    def choose(key, y_recorded):
        cands = pos[key]
        if len(cands) == 1:
            return cands[0], abs(yv[cands[0]] - y_recorded)
        diffs = [abs(yv[i] - y_recorded) for i in cands]
        j = int(np.argmin(diffs))
        return cands[j], diffs[j]

    if dropped_total is None:
        dropped_total = {}
    rng = np.random.default_rng(seed)
    plan = []
    sid_all = df._sid.to_numpy()
    for f in folds:
        sub = F[F.fold == f]
        picked = [choose(k, y) for k, y in
                  zip(zip(sub.sid, sub.dn), sub.y.to_numpy(float))]
        ok = np.array([p[1] <= 1e-6 for p in picked])
        te_all = np.array([p[0] for p in picked], dtype=np.int64)
        worst_all = max((p[1] for p in picked), default=0.0)
        bad = int((~ok).sum())
        ambig = sum(1 for k in zip(sub.sid, sub.dn) if len(pos[k]) > 1)
        if bad and not drop_unmatched:
            raise SystemExit(
                f"fold {f}: {bad:,} rows have no measurement matching the one the "
                f"fold file recorded (largest gap {worst_all:.2e}). The two files do "
                f"not describe the same measurements; stopping rather than comparing "
                f"models on different rows.\n"
                f"Pass --drop-unmatched to score the rows that DO match and have the "
                f"count reported, which is what the cell-blind table already does.")
        te = te_all[ok]
        worst = max((p[1] for p, k in zip(picked, ok) if k), default=0.0)
        if bad:
            log(f"  fold {f}: {bad:,} of {len(picked):,} scored rows dropped -- the "
                f"fold file's response matches no measurement for that key "
                f"(largest gap among them {worst_all:.2e})")
            dropped_total[f] = bad
        if len(set(te)) != len(te):
            raise SystemExit(f"fold {f}: the same row was chosen twice; stopping")
        te_cells = set(sub.sid.unique())
        safe = np.where(~np.isin(sid_all, list(te_cells)))[0]
        tr_cells = np.array(sorted(set(sid_all[safe])))
        n_val = max(1, int(round(len(tr_cells) * val_cell_frac)))
        va_cells = set(rng.choice(tr_cells, n_val, replace=False).tolist())
        is_val = np.isin(sid_all[safe], list(va_cells))
        tr, va = safe[~is_val], safe[is_val]
        if train_cap and len(tr) > train_cap:
            # Matched-volume control: DeepFusionCDR reports ~89,135 training pairs for
            # a comparable cell-blind holdout, and this model sees ~115,000. The cap
            # is drawn with the run seed and the validation and test sets are left
            # exactly as they were, so only training volume changes.
            tr = np.sort(rng.choice(tr, size=train_cap, replace=False))
            log(f"  fold {f}: training rows capped to {train_cap:,} "
                f"(drawn with seed {seed}); validation and test untouched")
        both = len(te_cells & set(sid_all[tr]))
        log(f"  fold {f}: train {len(tr):,}  val {len(va):,}  test {len(te):,}   "
            f"held-out cells {len(te_cells):,}  val cells {len(va_cells):,}  "
            f"(test cells leaking into train: {both})")
        log(f"           {ambig:,} of the {len(te):,} scored rows had more than one "
            f"candidate measurement; all were resolved by response, largest "
            f"disagreement {worst:.2e}")
        if both:
            raise SystemExit("a test cell line reached training; stopping")
        plan.append((f, tr, va, te))
    return df, plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deeptta-dir", required=True,
                    help="the folder holding model_deeptta.py, smiles_bpe.py and "
                         "upstream_official/")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--folds-from", required=True)
    ap.add_argument("--hyper", default=None,
                    help="hyperparameters.yaml; defaults to the one in --deeptta-dir "
                         "so the settings match the published run exactly")
    ap.add_argument("--val-cell-frac", type=float, default=0.10)
    ap.add_argument("--train-cap", type=int, default=None,
                    help="cap each fold's training rows to this many, drawn with "
                         "the run seed, to match another model's training volume. "
                         "Validation and test are untouched.")
    ap.add_argument("--drop-unmatched", action="store_true",
                    help="score only the rows whose response matches the one the fold "
                         "file recorded, dropping the rest and reporting the count. "
                         "Without this the run stops on the first unmatched row.")
    ap.add_argument("--epochs", type=int, default=None,
                    help="override only to shorten a trial run; leave unset to use "
                         "the yaml")
    ap.add_argument("--out", default="~/cdr_paper")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    X = os.path.expanduser
    DD = Path(X(a.deeptta_dir))
    DATA = Path(X(a.data_dir))
    if not DD.is_dir():
        raise SystemExit(f"not a folder: {DD}")
    sys.path.insert(0, str(DD))

    hyper = Path(X(a.hyper)) if a.hyper else DD / "hyperparameters.yaml"
    if not hyper.is_file():
        raise SystemExit(f"no hyperparameters.yaml at {hyper}")
    cfg = {k: v for k, v in yaml.safe_load(hyper.read_text()).items()
           if not str(k).startswith("_")}
    if a.epochs:
        cfg["epochs"] = a.epochs
    seed = int(cfg["seed"])
    log(f"settings from {hyper}")
    log(f"  lr {cfg['lr']}  batch {cfg['batch_size']}  epochs {cfg['epochs']}  "
        f"patience {cfg.get('early_stopping_patience')}  seed {seed}")

    drugs = load_drugs(DATA / str(cfg["drugs_file"]))
    cells, pc_cols = load_cell_pca(DATA / str(cfg["cell_pca_file"]))
    df = load_pairs(DATA / str(cfg["pairs_file"]), drugs, cells)
    log(f"\npairs {len(df):,}   drugs {len(drugs):,}   cells {len(cells):,}   "
        f"PCs {len(pc_cols)}")

    dropped = {}
    df, plan = build_folds(df, Path(X(a.folds_from)), a.val_cell_frac, seed,
                           a.drop_unmatched, dropped, a.train_cap)
    if dropped:
        log(f"\n{sum(dropped.values()):,} scored rows dropped in total because the "
            f"fold file's response matches no measurement for their key. "
            f"{sum(len(p[3]) for p in plan):,} rows remain and every one of them is "
            f"the same measurement the other models were scored on.")

    if a.dry_run:
        log("\n--dry-run: folds built and the guard checked. Nothing trained, "
            "nothing written.")
        log("Imports of model_deeptta and smiles_bpe are NOT exercised by a dry run; "
            "the first real run is what proves them.")
        return

    import torch
    import torch.nn as nn
    from sklearn.preprocessing import StandardScaler
    from torch.utils.data import DataLoader, Dataset
    from scipy.stats import pearsonr, spearmanr
    from sklearn.metrics import mean_squared_error

    from model_deeptta import DeepTTAClassifier
    from smiles_bpe import SmilesBPEEncoder

    # runlog lives in scripts/lib in this project, not beside this file. Inserting
    # only this file's folder made the import fail silently, and the fallback wrote
    # everything into the current directory with no run id.
    HERE = Path(__file__).resolve().parent
    for p in (HERE, HERE / "lib", HERE.parent / "scripts" / "lib"):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    try:
        from runlog import start_run, finish_run
    except ImportError:
        log("WARNING: runlog could not be imported, so this run gets no run id and "
            "writes into the current directory. Searched: "
            + ", ".join(str(p) for p in (HERE, HERE / "lib",
                                         HERE.parent / "scripts" / "lib")))

        def start_run(name, config=None, root=None):
            class R:
                id, dir = "R000", Path(".")
            (Path(".") / "predictions").mkdir(exist_ok=True)
            return R()

        def finish_run(*x, **k):
            pass

    class PairDS(Dataset):
        def __init__(self, tok, msk, gen, y):
            self.tok, self.msk = tok.astype(np.int64), msk.astype(np.int64)
            self.gen, self.y = gen.astype(np.float32), y.astype(np.float32)

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            return (torch.from_numpy(self.tok[i]), torch.from_numpy(self.msk[i]),
                    torch.from_numpy(self.gen[i]), torch.tensor(self.y[i]))

    def loader(tok, msk, gen, y, shuffle):
        return DataLoader(PairDS(tok, msk, gen, y),
                          batch_size=int(cfg["batch_size"]), shuffle=shuffle,
                          num_workers=int(cfg.get("num_workers") or 0),
                          pin_memory=torch.cuda.is_available())

    @torch.no_grad()
    def predict(model, dl, dev):
        model.eval()
        ys, ps = [], []
        for tok, msk, gen, yb in dl:
            ps.append(model(tok.to(dev), msk.to(dev), gen.to(dev)).cpu().numpy())
            ys.append(yb.numpy())
        return np.concatenate(ys), np.concatenate(ps)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    run = start_run("deeptta-matched-folds", config={**cfg, "folds_from": a.folds_from},
                    root=a.out)
    (run.dir / "predictions").mkdir(exist_ok=True)

    enc = SmilesBPEEncoder(vocab_dir=DD / "upstream_official",
                           max_len=int(cfg.get("max_smiles_len", 50)))
    smiles = df["SMILES"].tolist()
    tok_all, msk_all = enc.encode_many(smiles)
    gene_raw = df[pc_cols].to_numpy(dtype=np.float64)
    y_all = df[TARGET_COL].to_numpy(dtype=np.float64)

    out_rows, metrics_rows = [], []
    t_start = time.perf_counter()
    for f, tr, va, te in plan:
        sc = StandardScaler().fit(gene_raw[tr])
        gen = sc.transform(gene_raw).astype(np.float32)
        dl_tr = loader(tok_all[tr], msk_all[tr], gen[tr], y_all[tr], True)
        dl_va = loader(tok_all[va], msk_all[va], gen[va], y_all[va], False)
        dl_te = loader(tok_all[te], msk_all[te], gen[te], y_all[te], False)

        model = DeepTTAClassifier(
            gene_input_dim=len(pc_cols), vocab_size=enc.vocab_size,
            drug_emb=int(cfg.get("drug_emb_size", 128)),
            gene_out=int(cfg.get("gene_out_dim", 256)),
            gene_hidden=list(cfg.get("gene_hidden") or [1024, 256, 64]),
            head_hidden=list(cfg.get("head_hidden") or [1024, 1024, 512]),
            dropout=float(cfg.get("dropout", 0.1)),
            n_layers=int(cfg.get("drug_n_layers", 8)),
            n_heads=int(cfg.get("drug_n_heads", 8)),
            max_len=int(cfg.get("max_smiles_len", 50))).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]),
                               weight_decay=float(cfg.get("weight_decay", 0.0)))
        crit = nn.MSELoss()
        best, best_state, stale = np.inf, None, 0
        patience = int(cfg.get("early_stopping_patience") or 0)
        for ep in range(1, int(cfg["epochs"]) + 1):
            model.train()
            for tok, msk, gg, yb in dl_tr:
                opt.zero_grad()
                crit(model(tok.to(dev), msk.to(dev), gg.to(dev)), yb.to(dev)).backward()
                opt.step()
            yv, pv = predict(model, dl_va, dev)
            vr = float(np.sqrt(mean_squared_error(yv, pv)))
            if ep % 5 == 0 or ep == 1:
                log(f"    fold {f} epoch {ep:03d}  val RMSE {vr:.4f}")
            if vr < best - 1e-6:
                best, stale = vr, 0
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            else:
                stale += 1
                if patience and stale >= patience:
                    log(f"    fold {f}: early stop at epoch {ep}, "
                        f"best val RMSE {best:.4f}")
                    break
        if best_state:
            model.load_state_dict(best_state)
        yt, pt = predict(model, dl_te, dev)
        o = df.iloc[te][["drug_id", "drug_name", "sanger_id"]].copy()
        o["fold"], o["y_true"], o["y_pred"] = f, yt, pt
        out_rows.append(o)
        m = dict(fold=f, n_train=len(tr), n_val=len(va), n_test=len(te),
                 PCC=float(pearsonr(yt, pt)[0]), SCC=float(spearmanr(yt, pt)[0]),
                 RMSE=float(np.sqrt(mean_squared_error(yt, pt))),
                 best_val_rmse=round(best, 5))
        metrics_rows.append(m)
        log(f"  fold {f}: PCC {m['PCC']:.4f}  SCC {m['SCC']:.4f}  "
            f"RMSE {m['RMSE']:.4f}")

    P = pd.concat(out_rows, ignore_index=True)
    P.to_csv(run.dir / "predictions" / "deeptta_matched_folds.csv", index=False)
    M = pd.DataFrame(metrics_rows)
    M.to_csv(run.dir / "metrics.csv", index=False)
    text = (f"DeepTTA on the folds of {a.folds_from}\n"
            f"settings from {hyper}, unchanged\n"
            f"validation is cell-blind: {a.val_cell_frac:.0%} of each fold's "
            f"training cell lines\n"
            f"rows dropped because the fold file's response matched no measurement "
            f"for their key: {sum(dropped.values()):,}"
            + (f" (per fold {dropped})" if dropped else "") + "\n\n"
            + M.to_string(index=False)
            + "\n\nmean over folds\n"
            + M[["PCC", "SCC", "RMSE"]].mean().round(5).to_string() + "\n")
    (run.dir / "summary.txt").write_text(text)
    (run.dir / "metrics.json").write_text(json.dumps(
        {"model": "DeepTTA", "folds_from": a.folds_from,
         "per_fold": metrics_rows,
         "mean": M[["PCC", "SCC", "RMSE"]].mean().round(6).to_dict(),
         "minutes": round((time.perf_counter() - t_start) / 60, 2)}, indent=2))
    log("\n" + text)
    finish_run(run, "ok", f"DeepTTA {len(plan)} folds, "
                          f"PCC {M['PCC'].mean():.4f}")
    log(f"Everything is in {run.dir}")


if __name__ == "__main__":
    main()
