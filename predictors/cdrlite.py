#!/usr/bin/env python3
"""
cdrlite.py -- step 3. CDR-Lite: a deliberately small two-branch network, trained
and reported honestly, on exactly the feature table the five published methods read.

    # check the wiring, fit nothing
    python cdrlite.py --features <svm_training_matrix.csv> --dry-run

    # one seed, few epochs, to see it train
    python cdrlite.py --features <svm_training_matrix.csv> --seeds 1 --epochs 15

    # the real thing: five seeds, early stopping on validation
    python cdrlite.py --features <svm_training_matrix.csv> --seeds 5

Design, and why each piece is the way it is:

  drug branch   256 Morgan fingerprint bits -> 256 -> 128
                An MLP by default. A 1D CNN is available with --drug-encoder cnn,
                but only over SMILES (--smiles), because convolution assumes
                neighbouring positions are related and fingerprint bits are
                independent hash buckets. See the note printed at startup.

  cell branch   100 expression PCA components -> 256 -> 128

  head          concatenate -> 256 -> 64 -> 1

  training      Adam 1e-3, batch 256, early stopping on VALIDATION RMSE with
                patience 10. The checkpoint is never chosen on the test set.
                That is the one thing the published pipeline does and this does not.

About 120k parameters against DeepFusionCDR's transformer. The claim this supports is
"a compact, fully specified model matches a multi-omics transformer", not "a new
architecture wins".

Writes only inside its own run folder under ~/cdr_paper/runs/.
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

from features import load as load_features            # noqa: E402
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

CNN_NOTE = """
  NOTE on --drug-encoder cnn
  A convolution slides a window along a sequence and assumes neighbouring
  positions are related. In a Morgan fingerprint they are not: bit 17 and bit 18
  are separate hash buckets with nothing in common, so a CNN over the fingerprint
  is decoration and a reviewer will say so. The CNN branch therefore runs over
  SMILES characters, where position does mean something. Give it --smiles with a
  CSV holding drug_id and smiles columns. Without that, the MLP branch is used,
  and it is the honest choice.
"""


# ------------------------------------------------------------------ the model
def build(torch, nn, n_drug, n_cell, drug_mode, vocab=0, maxlen=0, width=128):
    class Lite(nn.Module):
        def __init__(self):
            super().__init__()
            if drug_mode == "cnn":
                self.emb = nn.Embedding(vocab, 32, padding_idx=0)
                self.conv = nn.Sequential(
                    nn.Conv1d(32, 48, 7, padding=3), nn.ReLU(),
                    nn.MaxPool1d(2),
                    nn.Conv1d(48, 64, 5, padding=2), nn.ReLU(),
                    nn.MaxPool1d(2),
                    nn.Conv1d(64, 64, 3, padding=1), nn.ReLU(),
                    nn.AdaptiveMaxPool1d(1))
                self.drug_out = nn.Sequential(nn.Flatten(), nn.Linear(64, width),
                                              nn.ReLU())
            else:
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
            if drug_mode == "cnn":
                h = self.emb(xd).transpose(1, 2)
                d = self.drug_out(self.conv(h))
            else:
                d = self.drug_out(xd)
            c = self.cell_out(xc)
            return self.head(torch.cat([d, c], dim=1)).squeeze(1)

    return Lite()


def metrics(y, p):
    from scipy.stats import pearsonr, spearmanr
    y, p = np.asarray(y, float), np.asarray(p, float)
    return dict(pcc=float(pearsonr(y, p)[0]), scc=float(spearmanr(y, p)[0]),
                rmse=float(np.sqrt(np.mean((y - p) ** 2))))


def smiles_tensor(df, smiles_path, maxlen=120):
    sm = pd.read_csv(smiles_path, dtype=str)
    cols = {c.lower(): c for c in sm.columns}
    idc = cols.get("drug_id") or cols.get("drug_name")
    smc = next((cols[c] for c in cols if "smile" in c), None)
    if not idc or not smc:
        raise SystemExit(f"{smiles_path} needs a drug_id (or drug_name) column and "
                         f"a smiles column; it has {list(sm.columns)}")
    table = dict(zip(sm[idc].astype(str), sm[smc].astype(str)))
    key = "drug_id" if "drug_id" in df.columns else "drug_name"
    strings = [table.get(str(k), "") for k in df[key]]
    miss = sum(1 for s in strings if not s)
    chars = sorted({c for s in strings for c in s})
    stoi = {c: i + 1 for i, c in enumerate(chars)}
    X = np.zeros((len(strings), maxlen), dtype=np.int64)
    for i, s in enumerate(strings):
        for j, ch in enumerate(s[:maxlen]):
            X[i, j] = stoi[ch]
    return X, len(stoi) + 1, maxlen, miss


def one_seed(torch, nn, seed, Xd, Xc, y, ids, args, run, drug_mode, vocab, maxlen,
             split):
    from sklearn.preprocessing import StandardScaler

    tr, va, te = split

    Xc_ = Xc.copy()
    sc = StandardScaler().fit(Xc_[tr])
    Xc_ = sc.transform(Xc_).astype(np.float32)
    Xd_ = Xd
    if drug_mode != "cnn":
        sd = StandardScaler().fit(Xd_[tr])
        Xd_ = sd.transform(Xd_).astype(np.float32)

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu
                       else "cpu")
    model = build(torch, nn, Xd_.shape[1], Xc_.shape[1], drug_mode,
                  vocab, maxlen).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    log(run, f"  seed {seed}: {nparam:,} parameters on {dev}")

    dt = torch.long if drug_mode == "cnn" else torch.float32
    Td = torch.tensor(Xd_, dtype=dt)
    Tc = torch.tensor(Xc_, dtype=torch.float32)
    Ty = torch.tensor(y, dtype=torch.float32)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    lossf = nn.MSELoss()
    best, best_state, bad = np.inf, None, 0

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = np.random.permutation(tr)
        tot = 0.0
        for i in range(0, len(perm), args.batch):
            b = torch.from_numpy(np.ascontiguousarray(perm[i:i + args.batch]))
            xb_d, xb_c = Td[b].to(dev), Tc[b].to(dev)
            yb = Ty[b].to(dev)
            opt.zero_grad()
            loss = lossf(model(xb_d, xb_c), yb)
            loss.backward()
            opt.step()
            tot += float(loss) * b.numel()

        model.eval()
        with torch.no_grad():
            pv = []
            for i in range(0, len(va), 4096):
                b = torch.from_numpy(np.ascontiguousarray(va[i:i + 4096]))
                pv.append(model(Td[b].to(dev), Tc[b].to(dev)).cpu().numpy())
            pv = np.concatenate(pv)
        vrmse = float(np.sqrt(np.mean((y[va] - pv) ** 2)))
        if ep % args.report == 0 or ep == 1:
            log(run, f"    epoch {ep:>3}  train MSE {tot/len(perm):.4f}  "
                     f"val RMSE {vrmse:.4f}")
        if vrmse < best - 1e-5:
            best, bad = vrmse, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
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
    out = pd.DataFrame({c: ids.iloc[te][c].values for c in ids.columns})
    out["y_true"] = y[te]
    out["y_pred"] = pt
    out.to_csv(outd / f"seed{seed}_test.csv", index=False)
    return dict(seed=seed, val_rmse=round(best, 5), n_params=nparam,
                n_train=len(tr), n_test=len(te), **m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--target", default=None)
    ap.add_argument("--smiles", default=None,
                    help="CSV with drug_id and smiles, only for --drug-encoder cnn")
    ap.add_argument("--drug-encoder", choices=["mlp", "cnn"], default="mlp")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--protocol", default="lpo",
                    choices=["lpo", "lco", "ldo", "lto"],
                    help="lpo reproduces the published split; lco/ldo/lto hold "
                         "out whole cell lines, drugs or tissues")
    ap.add_argument("--tissue-map", default=None,
                    help="CSV mapping a cell identifier to a tissue, for lto")
    ap.add_argument("--report", type=int, default=5)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--root", default="~/cdr_paper")
    a = ap.parse_args()

    import torch
    from torch import nn

    df, lay = load_features(a.features, a.target)
    y = df[lay.target].to_numpy(dtype=np.float32)
    Xc = df[lay.cell].to_numpy(dtype=np.float32)
    ids = df[lay.ids] if lay.ids else pd.DataFrame(index=df.index)

    drug_mode, vocab, maxlen = a.drug_encoder, 0, 0
    if drug_mode == "cnn":
        if not a.smiles:
            print(CNN_NOTE)
            print("  no --smiles given, so the MLP drug branch is used.\n")
            drug_mode = "mlp"
        else:
            Xd, vocab, maxlen, miss = smiles_tensor(df, a.smiles)
            print(f"SMILES: vocabulary {vocab}, length {maxlen}, "
                  f"{miss:,} rows with no SMILES")
    if drug_mode != "cnn":
        Xd = df[lay.drug].to_numpy(dtype=np.float32)

    cell_col = next((c for c in lay.ids if c.lower() == "sanger_id"),
                    next((c for c in lay.ids
                          if c.lower() in ("model_id", "cosmic_id")), None))
    drug_col = next((c for c in lay.ids if c.lower() == "drug_id"), None)
    tis = None
    if a.protocol == "lto":
        if not a.tissue_map:
            raise SystemExit("--protocol lto needs --tissue-map")
        tis = load_tissue_map(a.tissue_map, df, cell_col)
        keep = tis.notna().to_numpy()
        if not keep.all():
            print(f"  dropping {int((~keep).sum()):,} rows with no tissue label")
            df = df[keep].reset_index(drop=True)
            tis = tis[keep].reset_index(drop=True)
            y, Xc = y[keep], Xc[keep]
            Xd = Xd[keep]
            ids = ids[keep].reset_index(drop=True)
    split = make_split(df, a.protocol, a.split_seed, cell_col, drug_col, tis)
    print()
    print(describe(df, a.protocol, *split, cell_col, drug_col, tis))

    print(f"\nCDR-Lite   drug branch: {drug_mode}   "
          f"drug inputs {Xd.shape[1]}   cell inputs {Xc.shape[1]}")
    print(f"           {len(df):,} pairs, split seed {a.split_seed}")
    print(f"           {a.seeds} training seed(s), up to {a.epochs} epochs, "
          f"early stopping on validation RMSE, patience {a.patience}")
    print(f"           cuda available: {torch.cuda.is_available()}")
    m = build(torch, nn, Xd.shape[1], Xc.shape[1], drug_mode, vocab, maxlen)
    print(f"           {sum(p.numel() for p in m.parameters()):,} parameters")
    if a.drug_encoder == "cnn" and drug_mode == "cnn":
        print(CNN_NOTE)

    if a.dry_run:
        print("\n--dry-run: nothing was fitted and nothing was written.")
        return

    run = start_run(f"cdrlite-{a.protocol}", config=vars(a), root=a.root)
    (run.dir / "split.txt").write_text(
        describe(df, a.protocol, *split, cell_col, drug_col, tis) + "\n")
    rows = []
    t0 = time.time()
    for s in range(1, a.seeds + 1):
        log(run, f"seed {s} of {a.seeds}")
        r = one_seed(torch, nn, s, Xd, Xc, y, ids, a, run, drug_mode, vocab,
                     maxlen, split)
        rows.append(r)
        log(run, f"  PCC {r['pcc']:.4f}  SCC {r['scc']:.4f}  RMSE {r['rmse']:.4f}")
        pd.DataFrame(rows).to_csv(run.dir / "metrics.csv", index=False)

    t = pd.DataFrame(rows)
    summary = []
    for k in ("pcc", "scc", "rmse"):
        v = t[k].to_numpy()
        summary.append(f"{k.upper():<5} mean {v.mean():.4f}   "
                       f"spread {v.min():.4f} to {v.max():.4f}   "
                       f"sd {v.std(ddof=1) if len(v) > 1 else 0:.4f}")
    text = ("\n".join(summary) + "\n\n" + t.to_string(index=False) + "\n\n"
            "The spread across seeds is weight-initialisation variation only. It is\n"
            "reported beside, never combined with, the bootstrap interval over test\n"
            "rows.\n")
    (run.dir / "summary.txt").write_text(text)
    print("\n" + text)
    log(run, f"done in {(time.time()-t0)/60:.1f} min")
    finish_run(run, "ok", f"{a.protocol.upper()}, {a.seeds} seeds, drug branch {drug_mode}")
    print(f"Everything is in {run.dir}")


if __name__ == "__main__":
    main()
