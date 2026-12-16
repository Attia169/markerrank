#!/usr/bin/env python
"""
cdrlite_omics.py -- CDR-Lite with the benchmark's own inputs.

Arm A of CDR-Lite reads 100 pre-built expression components. That makes it a fair
comparator for the published SVM and MLP, which read the same table, but it cannot be
placed beside DeepFusionCDR, which reads mutation, copy number, transcriptome and
methylation. This runs the same architecture on those four layers.

    --cells omics4    all four layers, 100 components each        (arm B, primary)
    --cells expr      transcriptome only, same rows, same pipeline (arm C, control)

Both arms are restricted to the cell lines present in ALL FOUR matrices, whichever
arm is run, so B and C are row-identical by construction and the difference between
them is the inputs and nothing else. Arm C against arm A then measures something
separate: whether the pre-built components in the feature table leaked across the
cell-blind splits, since C refits them per split on training cells only.

Everything else is unchanged from cdrlite.py -- same branch widths, same dropout,
same Adam at 1e-3, same patience, same early stopping on validation, no tuning. Only
the width of the cell input differs, which is the point.

    python cdrlite_omics.py \\
      --features ~/MSY_Share/Table1/GDSC2/data/svm_training_matrix.csv \\
      --mut  ~/my_first_project/Cellline_feature_mining/fea_rebuilt/mutation_rebuilt.csv \\
      --cnv  ~/my_first_project/Cellline_feature_mining/fea_rebuilt/cnv_rebuilt.csv \\
      --mrna ~/my_first_project/Cellline_feature_mining/fea_rebuilt/mRNA_rebuilt.csv \\
      --meth ~/my_first_project/Cellline_feature_mining/fea_rebuilt/meth_rebuilt.csv \\
      --cells omics4 --protocol lco --seeds 5 --out ~/cdr_paper --dry-run

The dry run reports what the intersection costs and how much variance each layer's
components carry. Nothing is fitted and nothing is written.

Predictions are saved as predictions/seed{N}_test.csv with the same columns
cdrlite.py writes, so compare_runs.py works on them unchanged.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE / "lib", HERE.parent / "scripts" / "lib"):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from features import load as load_features          # noqa: E402
from omics import LayerSet                          # noqa: E402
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


def build(torch, nn, n_drug, n_cell, width=128):
    class Lite(nn.Module):
        def __init__(self):
            super().__init__()
            self.drug_out = nn.Sequential(
                nn.Linear(n_drug, 256), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(256, width), nn.ReLU())
            self.cell_out = nn.Sequential(
                nn.Linear(n_cell, 256), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(256, width), nn.ReLU())
            self.head = nn.Sequential(
                nn.Linear(2 * width, 256), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(256, 64), nn.ReLU(),
                nn.Linear(64, 1))

        def forward(self, xd, xc):
            return self.head(torch.cat([self.drug_out(xd), self.cell_out(xc)],
                                       dim=1)).squeeze(1)

    return Lite()


def metrics(y, p):
    from scipy.stats import rankdata
    yc, pc = y - y.mean(), p - p.mean()
    d = np.sqrt((yc * yc).sum() * (pc * pc).sum())
    pcc = float((yc * pc).sum() / d) if d else np.nan
    ry, rp = rankdata(y), rankdata(p)
    ryc, rpc = ry - ry.mean(), rp - rp.mean()
    d2 = np.sqrt((ryc * ryc).sum() * (rpc * rpc).sum())
    return dict(pcc=round(pcc, 5),
                scc=round(float((ryc * rpc).sum() / d2) if d2 else np.nan, 5),
                rmse=round(float(np.sqrt(np.mean((y - p) ** 2))), 5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True,
                    help="the table holding the fingerprint, the identifiers and "
                         "the response")
    ap.add_argument("--mut", required=True)
    ap.add_argument("--cnv", required=True)
    ap.add_argument("--mrna", required=True)
    ap.add_argument("--meth", default=None,
                    help="omit only if the matrix does not exist; arm B is defined "
                         "as all four layers")
    ap.add_argument("--cells", default="omics4",
                    choices=["omics4", "expr", "prebuilt"],
                    help="omics4 is arm B, expr is arm C, prebuilt is arm A-prime: "
                         "the table's own cell_pc columns on the SAME intersection "
                         "rows, so that A-prime against C isolates where the "
                         "components were fitted with the row set held constant")
    ap.add_argument("--n-comp", type=int, default=100,
                    help="components per layer, fixed in advance")
    ap.add_argument("--protocol", default="lpo",
                    choices=["lpo", "lco", "ldo", "lto"])
    ap.add_argument("--tissue-map", default=None)
    ap.add_argument("--target", default=None)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--report", type=int, default=10)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default="~/cdr_paper")
    a = ap.parse_args()

    import os
    X = os.path.expanduser

    df, lay = load_features(X(a.features), a.target)
    cell_col = next(c for c in df.columns if c.lower() == "sanger_id")
    drug_col = next(c for c in df.columns if c.lower() == "drug_id")
    df[cell_col] = df[cell_col].astype(str)

    print("\nomics layers")
    L = LayerSet(mut=X(a.mut), cnv=X(a.cnv), mrna=X(a.mrna),
                 meth=X(a.meth) if a.meth else None)
    print(L.report())
    if a.cells == "omics4" and not a.meth:
        print("  WARNING: --cells omics4 without --meth is three layers, not four. "
              "Say so wherever the result appears.")

    # the row set is the four-layer intersection for BOTH arms, so that arm B and
    # arm C are scored on exactly the same measurements
    have = set(L.cells())
    before = len(df)
    cells_before = df[cell_col].nunique()
    df = df[df[cell_col].isin(have)].reset_index(drop=True)
    print(f"\nrows   {before:,} -> {len(df):,} "
          f"({before - len(df):,} dropped, {(before-len(df))/before:.1%})")
    print(f"cells  {cells_before:,} -> {df[cell_col].nunique():,} "
          f"(the omics matrices cover {len(have):,})")
    if df.empty:
        raise SystemExit("no row survived the intersection; check the cell "
                         "identifiers in the omics matrices against the table")

    tis = None
    if a.protocol == "lto":
        if not a.tissue_map:
            raise SystemExit("--protocol lto needs --tissue-map")
        tis = load_tissue_map(X(a.tissue_map), df, cell_col)
        keep = tis.notna().to_numpy()
        if not keep.all():
            print(f"dropping {int((~keep).sum()):,} rows with no tissue label")
            df = df[keep].reset_index(drop=True)
            tis = tis[keep].reset_index(drop=True)

    tr, va, te = make_split(df, a.protocol, a.split_seed, cell_col, drug_col, tis)
    split_text = describe(df, a.protocol, tr, va, te, cell_col, drug_col, tis)
    print()
    print(split_text)

    train_cells = sorted(set(df[cell_col].to_numpy()[tr]))
    if a.cells == "prebuilt":
        layers = ["(the table's own cell_pc columns)"]
        print(f"\narm A-prime: using the {len(lay.cell)} pre-built cell_pc columns "
              f"as they are.\n  These were fitted once, outside this script, before "
              f"any split existed. If they\n  were fitted across all cell lines then "
              f"they carry information about the held-out\n  cells, which is what "
              f"comparing this arm with arm C measures.")
        Xc = df[lay.cell].to_numpy(dtype=np.float32)
    else:
        layers = ["mut", "cnv", "mrna"] + (["meth"] if a.meth else []) \
            if a.cells == "omics4" else ["mrna"]
        print(f"\nreduction fitted on the {len(train_cells):,} TRAINING cell lines "
              f"only, layers {layers}")
        red = L.fit(train_cells, n_comp=a.n_comp, layers=layers)
        Xc = red.transform(df[cell_col].to_numpy())
    Xd = df[lay.drug].to_numpy(dtype=np.float32)
    y = df[lay.target].to_numpy(dtype=np.float32)
    print(f"\ncell input {Xc.shape[1]} columns, drug input {Xd.shape[1]} columns")

    if a.dry_run:
        print("\n--dry-run: rows, split and reduction checked. Nothing was fitted "
              "and nothing was written.")
        return

    import torch
    from torch import nn
    from sklearn.preprocessing import StandardScaler

    arm = {"omics4": "B", "expr": "C", "prebuilt": "Aprime"}[a.cells]
    run = start_run(f"cdrlite-arm{arm}-{a.protocol}", config=vars(a), root=a.out)
    (run.dir / "split.txt").write_text(split_text + "\n")
    log(run, f"arm {arm} ({a.cells}), protocol {a.protocol.upper()}, "
             f"{len(df):,} rows, cell input {Xc.shape[1]}, {a.seeds} seed(s)")
    (run.dir / "reduction.txt").write_text(
        f"layers {layers}\ncomponents per layer {a.n_comp}\n"
        f"fitted on {len(train_cells)} training cell lines of this split only\n"
        f"cell input width {Xc.shape[1]}\n")

    sd = StandardScaler().fit(Xd[tr])
    Xd_ = sd.transform(Xd).astype(np.float32)
    dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    Td, Tc, Ty = (torch.tensor(Xd_), torch.tensor(Xc), torch.tensor(y))

    ids = df[[c for c in (drug_col, cell_col) if c in df.columns]]
    rows, t0 = [], time.time()
    for s in range(1, a.seeds + 1):
        torch.manual_seed(s)
        np.random.seed(s)
        model = build(torch, nn, Xd_.shape[1], Xc.shape[1]).to(dev)
        npar = sum(p.numel() for p in model.parameters())
        log(run, f"seed {s}: {npar:,} parameters on {dev}")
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
                for i in range(0, len(va), 4096):
                    b = torch.from_numpy(np.ascontiguousarray(va[i:i + 4096]))
                    pv.append(model(Td[b].to(dev), Tc[b].to(dev)).cpu().numpy())
                pv = np.concatenate(pv)
            vr = float(np.sqrt(np.mean((y[va] - pv) ** 2)))
            if ep % a.report == 0 or ep == 1:
                log(run, f"    epoch {ep:>3}  val RMSE {vr:.4f}")
            if vr < best - 1e-5:
                best, bad, best_state = vr, 0, {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= a.patience:
                    log(run, f"    early stop at epoch {ep}; best val RMSE {best:.4f}")
                    break
        if best_state:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            pt = []
            for i in range(0, len(te), 4096):
                b = torch.from_numpy(np.ascontiguousarray(te[i:i + 4096]))
                pt.append(model(Td[b].to(dev), Tc[b].to(dev)).cpu().numpy())
            pt = np.concatenate(pt)
        m = metrics(y[te], pt)
        outd = run.dir / "predictions"
        outd.mkdir(exist_ok=True)
        o = pd.DataFrame({c: ids.iloc[te][c].values for c in ids.columns})
        o["y_true"], o["y_pred"] = y[te], pt
        o.to_csv(outd / f"seed{s}_test.csv", index=False)
        rows.append(dict(seed=s, val_rmse=round(best, 5), n_params=npar,
                         n_train=len(tr), n_test=len(te), **m))
        log(run, f"  seed {s}: PCC {m['pcc']:.4f}  SCC {m['scc']:.4f}  "
                 f"RMSE {m['rmse']:.4f}")

    T = pd.DataFrame(rows)
    T.to_csv(run.dir / "metrics.csv", index=False)
    text = (f"arm {arm} ({a.cells}), protocol {a.protocol.upper()}\n"
            f"{len(df):,} rows on the four-layer intersection, cell input "
            f"{Xc.shape[1]} columns, layers {layers}\n"
            f"reduction fitted on this split's {len(train_cells)} training cell "
            f"lines only\n\n"
            + "\n".join(f"{k:<6} mean {T[k].mean():.4f}   spread {T[k].min():.4f} "
                        f"to {T[k].max():.4f}" for k in ("pcc", "scc", "rmse"))
            + "\n\n" + T.to_string(index=False) + "\n\n"
            "The spread across seeds is weight-initialisation variation only and is\n"
            "reported beside, never combined with, bootstrap intervals over rows.\n")
    (run.dir / "summary.txt").write_text(text)
    print("\n" + text)
    log(run, f"done in {(time.time()-t0)/60:.1f} min")
    finish_run(run, "ok", f"arm {arm} {a.protocol.upper()} PCC "
                          f"{T['pcc'].mean():.4f}, {a.seeds} seeds")
    print(f"Everything is in {run.dir}")


if __name__ == "__main__":
    main()
