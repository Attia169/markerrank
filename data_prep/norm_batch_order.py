#!/usr/bin/env python3
"""Does a prediction depend on which cell lines share its batch?

In main_regression_cellblind.py the cell-line representation is standardised
inside mymodel.forward:

    mean = torch.mean(cell_line_data, dim=0)
    std  = torch.std(cell_line_data, dim=0)
    cell_line_data = (cell_line_data - mean) / std

dim=0 is the batch axis, and the statistics are recomputed on every forward
pass. model.eval() is called before the test loop but cannot change this,
because the standardisation is written by hand rather than delegated to a
normalisation layer.

So this scores ONE trained checkpoint on the SAME test rows several times,
changing only the order in which those rows are presented, which changes which
rows share a batch. Nothing is retrained. The released code is used unchanged.

It reports:

  * the metrics under each ordering, and their spread
  * per-row prediction spread: for each test pair, the standard deviation of
    its own prediction across orderings, which is the defect's footprint
  * the same under a batch size of 1, where each row is standardised by itself,
    as the limiting case

Reads only. Writes one dated folder, and refuses to run if it already exists.

Run it from the directory you run training from, so that the relative
root_path works:

    cd ~/my_first_project/experiments/noconflict
    python3 norm_batch_order.py \\
        --ckpt  <path to best_regression_model.pth> \\
        --count 70822 \\
        --orderings 8
"""
import argparse
import json
import os
import pickle
import sys
from datetime import date

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

DRUG_MODEL_PARAMS = {
    "d_atom": 26, "d_model": 128, "N": 8, "h": 16, "N_dense": 1,
    "lambda_attention": 0.7, "lambda_distance": 0.8,
    "leaky_relu_slope": 0.2, "dense_output_nonlinearity": "relu",
    "distance_matrix_kernel": "exp", "dropout": 0.1,
    "aggregation_type": "sum",
}


def metrics(y, yhat):
    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    return {
        "PCC": float(pearsonr(y, yhat)[0]),
        "SCC": float(spearmanr(y, yhat)[0]),
        "RMSE": float(np.sqrt(np.mean((y - yhat) ** 2))),
        "MAE": float(np.mean(np.abs(y - yhat))),
    }


def score_once(model, loader, rna_map, celllinefeature, device):
    """One pass over a loader. Returns (pair_key, y_true, y_pred) arrays."""
    ys, ps, idxs = [], [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            adjacency_matrix, node_features, distance_matrix, labels, index = batch
            index = index.cpu().detach().numpy().astype(int)
            adjacency_matrix = adjacency_matrix.to(device)
            node_features = node_features.to(device)
            distance_matrix = distance_matrix.to(device)
            rna = [celllinefeature[rna_map[x]] for x in index]
            rna = torch.Tensor(np.asarray(rna)).float().to(device)
            out, _ = model(rna, node_features, adjacency_matrix, distance_matrix)
            ys.append(labels.cpu().numpy().flatten())
            ps.append(out.cpu().numpy().flatten())
            idxs.append(index.flatten())
    return (np.concatenate(idxs), np.concatenate(ys), np.concatenate(ps))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True,
                    help="a .pth file, or a run folder to find one in")
    ap.add_argument("--root_path", default="mydata/GDSC/")
    ap.add_argument("--ic50", default="IC50_CLEAN.pkl",
                    help="the response file this run was trained on")
    ap.add_argument("--split_seed", type=int, default=42,
                    help="the seed the run drew its cell-blind split with")
    ap.add_argument("--rows", default=None,
                    help="the run's own test_predictions.csv. When given, "
                         "its pairs ARE the test set and no split is "
                         "redrawn, which removes any doubt about row "
                         "identity.")
    ap.add_argument("--expect_pcc", type=float, default=None,
                    help="the run's own recorded PCC. Ordering 0 must "
                         "reproduce it, or the split is wrong.")
    ap.add_argument("--count", type=int, default=None,
                    help="the N in GDSC_N.csv. Worked out from the "
                         "checkpoint if omitted.")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--orderings", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=12345,
                    help="seed for the ORDERINGS, not for the split")
    ap.add_argument("--single", action="store_true",
                    help="also score at batch size 1, the limiting case")
    ap.add_argument("--out", default="results")
    ap.add_argument("--code_dir", default=None,
                    help="directory holding the transformer package and "
                         "main_regression_cellblind.py. Defaults to the "
                         "current directory.")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    code_dir = os.path.abspath(os.path.expanduser(a.code_dir or os.getcwd()))
    if not os.path.isdir(os.path.join(code_dir, "transformer")):
        print(f"no 'transformer' package in {code_dir}")
        print("pass --code_dir pointing at the folder that contains it.")
        return 2
    mod_path = os.path.join(code_dir, "main_regression_cellblind.py")
    if not os.path.exists(mod_path):
        print(f"no main_regression_cellblind.py in {code_dir}")
        return 2
    print(f"  code from  {code_dir}")
    sys.path.insert(0, code_dir)
    from transformer.data_utils import construct_loader
    from transformer.transformer import make_model
    import importlib.util
    spec = importlib.util.spec_from_file_location("cb_mod", mod_path)
    cb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cb)          # safe: the file has a __main__ guard

    _ck0 = os.path.abspath(os.path.expanduser(a.ckpt))
    tag = os.path.basename(_ck0 if os.path.isdir(_ck0)
                           else os.path.dirname(os.path.dirname(_ck0)))
    outdir = os.path.join(a.out, f"NORM_batch_order_{tag}_{date.today()}")
    if os.path.exists(outdir) and not a.dry_run:
        print(f"{outdir} exists. Nothing written.")
        return 1

    print("=" * 72)
    print("batch-order sensitivity of the released normalisation")
    print("=" * 72)

    # --- find the checkpoint, and read the cell branch's input width from it
    ck = os.path.expanduser(a.ckpt)
    if os.path.isdir(ck):
        import glob
        cands = (sorted(glob.glob(os.path.join(ck, "models", "*.pth")))
                 or sorted(glob.glob(os.path.join(ck, "models", "*.pt")))
                 or sorted(glob.glob(os.path.join(ck, "*.pth")))
                 or sorted(glob.glob(os.path.join(ck, "*.pt"))))
        if not cands:
            print(f"no .pth or .pt found under {ck}")
            return 2
        if len(cands) > 1:
            print(f"  {len(cands)} checkpoints found, using the first:")
            for c in cands:
                print(f"      {c}")
        ck = cands[0]
    a.ckpt = ck
    print(f"  checkpoint {ck}")
    _state = torch.load(ck, map_location="cpu")
    _w = [k for k in _state if "cell_line_model" in k and k.endswith("weight")]
    if not _w:
        print("  the checkpoint has no cell_line_model weight; cannot work "
              "out the feature width. Pass --count.")
        if a.count is None:
            return 2
        width = a.count
    else:
        width = int(_state[_w[0]].shape[1])
        print(f"  cell branch input width {width:,}  "
              f"({'contrastive embedding' if width <= 1024 else 'concatenated omics'})")
    if a.count is None:
        a.count = width
        print(f"  using GDSC_{a.count}.csv")

    root = os.path.expanduser(a.root_path)
    with open(os.path.join(root, a.ic50), "rb") as f:
        IC50 = pickle.load(f)
    with open(os.path.join(root, "drug_encoder_CLEAN.pkl"), "rb") as f:
        drug_encoder = pickle.load(f)
    cellfeat = np.array(pd.read_csv(
        os.path.join(root, f"GDSC_{a.count}.csv"), header=None, sep="\t"))
    mlp_dim = cellfeat.shape[1]
    print(f"  cell feature matrix {cellfeat.shape}")
    if mlp_dim != width:
        print(f"  MISMATCH: the checkpoint expects {width:,} cell features, "
              f"this matrix has {mlp_dim:,}. Wrong pairing; nothing scored.")
        return 2

    data_x = [[x[0], x[1]] for x in IC50]
    data_label = [x[2] for x in IC50]

    if a.rows:
        # the run's own rows. No split is redrawn, so row identity is exact.
        rp = os.path.expanduser(a.rows)
        R = pd.read_csv(rp)
        low = {c.lower(): c for c in R.columns}

        def pick(c, what):
            for k in c:
                if k in low:
                    return low[k]
            raise SystemExit(f"no {what} column in {list(R.columns)}")
        dc = pick(["drug", "drug_index", "drug_id"], "drug")
        cc = pick(["cell_line", "cell", "cell_index"], "cell")
        yc = pick(["actual_ic50", "actual", "y_true", "label"], "observed")

        # Do not trust the headers. The drug column is whichever one holds
        # only keys of the drug encoder.
        keys = set(drug_encoder.keys())
        as_named = set(int(v) for v in R[dc]) <= keys
        swapped = set(int(v) for v in R[cc]) <= keys
        if as_named and not swapped:
            pass
        elif swapped and not as_named:
            print(f"  COLUMN SWAP: '{dc}' holds cell indices and '{cc}' holds "
                  f"drug indices. Using them the other way round.")
            dc, cc = cc, dc
        elif as_named and swapped:
            print("  both columns fit the drug encoder; taking the headers "
                  "at face value.")
        else:
            print(f"  neither column fits the drug encoder's {len(keys)} "
                  f"keys. Nothing scored.")
            print(f"    '{dc}': {R[dc].nunique()} distinct, "
                  f"max {int(R[dc].max())}")
            print(f"    '{cc}': {R[cc].nunique()} distinct, "
                  f"max {int(R[cc].max())}")
            return 2

        X_test = [[int(d), int(c)] for d, c in zip(R[dc], R[cc])]
        y_test = [float(v) for v in R[yc]]
        held = {int(c) for c in R[cc]}
        cells = sorted({int(x[1]) for x in data_x})
        lookup = {(int(x[0]), int(x[1])): y
                  for x, y in zip(data_x, data_label)}
        gaps = [abs(lookup[(d, c)] - y)
                for (d, c), y in zip(X_test, y_test) if (d, c) in lookup]
        print(f"  rows taken from {os.path.basename(rp)}")
        print(f"  {len(X_test):,} test pairs over {len(held)} cell lines, "
              f"of {len(cells)} in {a.ic50}")
        print(f"  {len(gaps):,} of them found in the response file, largest "
              f"value disagreement {max(gaps) if gaps else float('nan'):.2e}")
    else:
        # the split, reproduced as the training script draws it
        cells = sorted({int(x[1]) for x in data_x})
        rng = np.random.default_rng(a.split_seed)
        held = set(rng.choice(cells, size=int(round(len(cells) * 0.2)),
                              replace=False).tolist())
        te = [i for i, x in enumerate(data_x) if int(x[1]) in held]
        X_test = [data_x[i] for i in te]
        y_test = [data_label[i] for i in te]
        print(f"  response file {a.ic50}, split seed {a.split_seed}")
        print(f"  split reproduced: {len(held)} of {len(cells)} cells held "
              f"out, {len(X_test):,} test pairs")

    if a.dry_run:
        print("\n  dry run: split and files check out, nothing scored.")
        return 0

    device = a.device if torch.cuda.is_available() else "cpu"
    drug_model = make_model(**DRUG_MODEL_PARAMS)
    gene_model = cb.new_mlp(mlp_dim, 128).to(device)
    model = cb.mymodel(drug_model, gene_model).to(device)
    state = torch.load(a.ckpt, map_location=device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"  checkpoint loaded: {len(state)} tensors, "
          f"{len(missing)} missing, {len(unexpected)} unexpected")
    if missing or unexpected:
        print("  WARNING: the checkpoint does not match the model exactly.")
        for k in list(missing)[:5]:
            print(f"    missing   {k}")
        for k in list(unexpected)[:5]:
            print(f"    unexpected {k}")

    order_rng = np.random.default_rng(a.seed)
    runs = []
    per_row = {}

    for r in range(a.orderings):
        perm = np.arange(len(X_test)) if r == 0 else order_rng.permutation(len(X_test))
        Xp = [X_test[i] for i in perm]
        yp = [y_test[i] for i in perm]
        loader, _, rna_map = construct_loader(Xp, yp, drug_encoder, a.batch_size)
        idx, yt, yp_hat = score_once(model, loader, rna_map, cellfeat, device)
        m = metrics(yt, yp_hat)
        runs.append({"ordering": r, "shuffled": r > 0, **m})
        print(f"  ordering {r}{' (as released)' if r == 0 else ''}:  "
              f"PCC {m['PCC']:.4f}   SCC {m['SCC']:.4f}   RMSE {m['RMSE']:.4f}")
        # key on the pair itself, not the loader's positional index, which
        # refers to a different pair once the list has been permuted
        for k, v in zip(idx, yp_hat):
            pair = Xp[int(k)]
            per_row.setdefault((int(pair[0]), int(pair[1])), []).append(float(v))

        if r == 0 and a.expect_pcc is not None:
            d = abs(m["PCC"] - a.expect_pcc)
            ok = d < 5e-4
            print(f"    ordering 0 against the run's recorded PCC "
                  f"{a.expect_pcc:.4f}: difference {d:.4f}  "
                  f"{'MATCH' if ok else 'MISMATCH'}")
            if not ok:
                print("    the split does not reproduce the run. Nothing "
                      "below this line is about the right rows.")
                return 3

    if a.single:
        loader, _, rna_map = construct_loader(X_test, y_test, drug_encoder, 1)
        idx, yt, yp_hat = score_once(model, loader, rna_map, cellfeat, device)
        m = metrics(yt, yp_hat)
        runs.append({"ordering": "batch_size_1", "shuffled": False, **m})
        print(f"  batch size 1 (each row standardised alone):  "
              f"PCC {m['PCC']:.4f}   SCC {m['SCC']:.4f}   RMSE {m['RMSE']:.4f}")

    shuffled = [r for r in runs if r["ordering"] != "batch_size_1"]
    pccs = np.array([r["PCC"] for r in shuffled])
    rmses = np.array([r["RMSE"] for r in shuffled])
    sds = np.array([np.std(v) for v in per_row.values() if len(v) > 1])

    print("\n  " + "-" * 68)
    print(f"  PCC  across {len(pccs)} orderings: min {pccs.min():.4f}  "
          f"max {pccs.max():.4f}  range {pccs.max()-pccs.min():.4f}  "
          f"sd {pccs.std():.4f}")
    print(f"  RMSE across {len(pccs)} orderings: min {rmses.min():.4f}  "
          f"max {rmses.max():.4f}  range {rmses.max()-rmses.min():.4f}")
    if len(sds):
        print(f"  per-row prediction sd across orderings: "
              f"median {np.median(sds):.4f}  mean {sds.mean():.4f}  "
              f"max {sds.max():.4f}")
    print("  " + "-" * 68)

    os.makedirs(outdir)
    pd.DataFrame(runs).to_csv(os.path.join(outdir, "orderings.csv"), index=False)
    pd.DataFrame({"drug_index": [k[0] for k in per_row],
                  "cell_index": [k[1] for k in per_row],
                  "n_orderings": [len(v) for v in per_row.values()],
                  "pred_sd": [float(np.std(v)) for v in per_row.values()],
                  "pred_mean": [float(np.mean(v)) for v in per_row.values()]}
                 ).to_csv(os.path.join(outdir, "per_row_spread.csv"), index=False)
    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump({
            "date": str(date.today()),
            "checkpoint": os.path.abspath(a.ckpt),
            "root_path": os.path.abspath(root),
            "count": a.count,
            "batch_size": a.batch_size,
            "n_test_pairs": len(X_test),
            "n_held_out_cells": len(held),
            "orderings": a.orderings,
            "ordering_seed": a.seed,
            "runs": runs,
            "pcc_range": float(pccs.max() - pccs.min()),
            "pcc_sd": float(pccs.std()),
            "per_row_pred_sd_median": float(np.median(sds)) if len(sds) else None,
        }, f, indent=2)
    with open(os.path.join(outdir, "status.txt"), "w") as f:
        f.write(f"batch-order sensitivity, {date.today()}\ncomplete\n")
    print(f"\n  written to {outdir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
