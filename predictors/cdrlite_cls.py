#!/usr/bin/env python3
"""
cdrlite_cls.py -- CDR-Lite on the classification task. Same network, one logit out.

    python cdrlite_cls.py --labels <author_labels_1to5.csv> \\
                          --features <Table2/data/svm_training_matrix.csv> --dry-run

    python cdrlite_cls.py --labels <...> --features <...> --seeds 5
    python cdrlite_cls.py --labels <...> --features <...> --protocol lco

The architecture is identical to the regression model: drug branch over the Morgan
fingerprint, cell branch over the expression PCA components, concatenate, two hidden
layers. Only the head changes -- one logit, binary cross-entropy. Nothing is tuned.

Early stopping on validation AUC, patience 10. The checkpoint is never chosen on
test.

Reported per run: AUC, AUPR on the sensitive class, AUPR on the resistant class,
each with its no-skill floor, plus accuracy and balanced accuracy with the
majority-class rate beside them. Accuracy is printed because it is asked for, and
the majority rate is printed beside it because at 1:10 always answering "resistant"
scores 0.91.

Per-pair test predictions are written for every seed, so any comparison can be given
a paired bootstrap interval later.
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

from features import load as load_features              # noqa: E402
from splits import make_split, describe, load_tissue_map  # noqa: E402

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

LAB_HINTS = ("label", "y", "sensitive", "class")


def pick(cols, names):
    low = {c.lower(): c for c in cols}
    for n in names:
        if n in low:
            return low[n]
    for n in names:
        for c in low:
            if n in c:
                return low[c]
    return None


def build(torch, nn, n_drug, n_cell, width=128):
    class LiteCls(nn.Module):
        def __init__(self):
            super().__init__()
            self.drug = nn.Sequential(
                nn.Linear(n_drug, 256), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(256, width), nn.ReLU())
            self.cell = nn.Sequential(
                nn.Linear(n_cell, 256), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(256, width), nn.ReLU())
            self.head = nn.Sequential(
                nn.Linear(2 * width, 256), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(256, 64), nn.ReLU(),
                nn.Linear(64, 1))

        def forward(self, xd, xc):
            return self.head(torch.cat([self.drug(xd), self.cell(xc)],
                                       dim=1)).squeeze(1)

    return LiteCls()


def metrics(y, s, thresh=0.5):
    from sklearn.metrics import (roc_auc_score, average_precision_score,
                                 accuracy_score, balanced_accuracy_score)
    y = np.asarray(y, int)
    s = np.asarray(s, float)
    if len(np.unique(y)) < 2:
        return {}
    pred = (s >= thresh).astype(int)
    maj = max(y.mean(), 1 - y.mean())
    return dict(auc=float(roc_auc_score(y, s)),
                aupr_sens=float(average_precision_score(y, s)),
                aupr_res=float(average_precision_score(1 - y, -s)),
                accuracy=float(accuracy_score(y, pred)),
                bal_accuracy=float(balanced_accuracy_score(y, pred)),
                majority_rate=float(maj),
                no_skill_sens=float(y.mean()))


def one_seed(torch, nn, seed, Xd, Xc, y, ids, args, run, split):
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    tr, va, te = split
    sd = StandardScaler().fit(Xd[tr])
    sc = StandardScaler().fit(Xc[tr])
    Xd_, Xc_ = sd.transform(Xd).astype(np.float32), sc.transform(Xc).astype(np.float32)

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu
                       else "cpu")
    model = build(torch, nn, Xd_.shape[1], Xc_.shape[1]).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    log(run, f"  seed {seed}: {nparam:,} parameters on {dev}")

    Td = torch.tensor(Xd_)
    Tc = torch.tensor(Xc_)
    Ty = torch.tensor(y.astype(np.float32))

    pos = float(y[tr].sum())
    neg = float(len(tr) - pos)
    pw = torch.tensor(neg / max(pos, 1.0), device=dev)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    best, best_state, bad = -np.inf, None, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = np.random.permutation(tr)
        tot = 0.0
        for i in range(0, len(perm), args.batch):
            b = torch.from_numpy(np.ascontiguousarray(perm[i:i + args.batch]))
            opt.zero_grad()
            loss = lossf(model(Td[b].to(dev), Tc[b].to(dev)), Ty[b].to(dev))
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
        vauc = (roc_auc_score(y[va], pv) if len(np.unique(y[va])) > 1 else np.nan)
        if ep % args.report == 0 or ep == 1:
            log(run, f"    epoch {ep:>3}  train loss {tot/len(perm):.4f}  "
                     f"val AUC {vauc:.4f}")
        if np.isfinite(vauc) and vauc > best + 1e-5:
            best, bad = vauc, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                log(run, f"    early stop at epoch {ep}; best val AUC {best:.4f}")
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
    prob = 1.0 / (1.0 + np.exp(-pt))

    m = metrics(y[te], prob)
    outd = run.dir / "predictions"
    outd.mkdir(exist_ok=True)
    out = ids.iloc[te].copy()
    out["y_true"] = y[te]
    out["y_pred"] = prob
    out.to_csv(outd / f"seed{seed}_test.csv", index=False)
    return dict(seed=seed, val_auc=round(best, 5), n_params=nparam,
                n_train=len(tr), n_test=len(te), **m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--label-col", default=None)
    ap.add_argument("--sensitive-value", default=None)
    ap.add_argument("--protocol", default="lpo",
                    choices=["lpo", "lco", "ldo", "lto"])
    ap.add_argument("--tissue-map", default=None)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--report", type=int, default=5)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--root", default="~/cdr_paper")
    a = ap.parse_args()

    from sklearn.model_selection import train_test_split

    feat, lay = load_features(a.features, target=None, verbose=True,
                              require_target=False)
    lab = pd.read_csv(a.labels)
    lcol = a.label_col or pick(lab.columns, LAB_HINTS)
    dl = pick(lab.columns, ("drug_id",))
    cl = pick(lab.columns, ("sanger_id", "model_id", "cosmic_id"))
    df_ = pick(feat.columns, ("drug_id",))
    cf = pick(feat.columns, ("sanger_id", "model_id", "cosmic_id"))
    if not all([lcol, dl, cl, df_, cf]):
        raise SystemExit(f"could not match keys. labels have {list(lab.columns)}; "
                         f"features have {list(feat.columns)[:12]}")

    for d_, k in ((lab, dl), (lab, cl), (feat, df_), (feat, cf)):
        d_[k] = d_[k].astype(str)
    lab = lab.rename(columns={dl: "_d", cl: "_c"})
    feat = feat.rename(columns={df_: "_d", cf: "_c"})
    keep = ["_d", "_c"] + lay.drug + lay.cell
    featd = feat[keep]
    dup_f = int(featd.duplicated(["_d", "_c"]).sum())
    dup_l = int(lab.duplicated(["_d", "_c"]).sum())
    if dup_f:
        print(f"  feature table has {dup_f:,} repeated drug-cell pairs; keeping "
              f"the first of each")
        featd = featd.drop_duplicates(["_d", "_c"], keep="first")
    if dup_l:
        print(f"  label file has {dup_l:,} repeated drug-cell pairs; keeping "
              f"the first of each")
        lab = lab.drop_duplicates(["_d", "_c"], keep="first")

    m = lab[["_d", "_c", lcol]].merge(featd, on=["_d", "_c"], how="inner")
    lost = lab.merge(featd[["_d", "_c"]], on=["_d", "_c"], how="left",
                     indicator=True)
    lost = lost[lost["_merge"] == "left_only"]
    print(f"\nlabels {len(lab):,} rows; matched to features: {len(m):,} "
          f"({len(lost):,} lost)")
    if len(lost):
        no_drug = int((~lost["_d"].isin(set(featd["_d"]))).sum())
        no_cell = int((~lost["_c"].isin(set(featd["_c"]))).sum())
        both = int(((~lost["_d"].isin(set(featd["_d"])))
                    & (~lost["_c"].isin(set(featd["_c"])))).sum())
        print(f"  of those: drug absent from the feature table {no_drug:,}, "
              f"cell line absent {no_cell:,}, both {both:,}, "
              f"pair simply not measured {len(lost)-no_drug-no_cell+both:,}")
    if m.duplicated(["_d", "_c"]).any():
        n = int(m.duplicated(["_d", "_c"]).sum())
        print(f"  dropping {n:,} duplicate pairs created by the join")
        m = m.drop_duplicates(["_d", "_c"], keep="first")
    m = m.reset_index(drop=True)

    vc = m[lcol].value_counts()
    sens = (type(m[lcol].iloc[0])(a.sensitive_value) if a.sensitive_value
            else vc.idxmin())
    y = (m[lcol] == sens).astype(int).to_numpy()
    print(f"label counts {vc.to_dict()}; taking {sens!r} as SENSITIVE "
          f"({y.mean():.1%} of rows)")

    tis = None
    if a.protocol == "lpo":
        idx = np.arange(len(m))
        trv, te = train_test_split(idx, test_size=0.2,
                                   random_state=a.split_seed, stratify=y)
        tr, va = train_test_split(trv, test_size=0.1,
                                  random_state=a.split_seed, stratify=y[trv])
        split = (tr, va, te)
        split_text = (f"protocol LPO (stratified pair split)   train {len(tr):,}  "
                      f"val {len(va):,}  test {len(te):,}")
    else:
        if a.protocol == "lto":
            if not a.tissue_map:
                raise SystemExit("--protocol lto needs --tissue-map")
            tis = load_tissue_map(a.tissue_map, m, "_c")
            k2 = tis.notna().to_numpy()
            m, tis, y = (m[k2].reset_index(drop=True),
                         tis[k2].reset_index(drop=True), y[k2])
        split = make_split(m, a.protocol, a.split_seed, "_c", "_d", tis)
        split_text = describe(m, a.protocol, *split, "_c", "_d", tis)
    print()
    print(split_text)

    Xd = m[lay.drug].to_numpy(dtype=np.float32)
    Xc = m[lay.cell].to_numpy(dtype=np.float32)
    ids = m[["_d", "_c"]].rename(columns={"_d": "drug_id", "_c": "sanger_id"})

    print(f"\nCDR-Lite classifier   drug inputs {Xd.shape[1]}   "
          f"cell inputs {Xc.shape[1]}   {a.seeds} seed(s), early stopping on "
          f"validation AUC")
    tr, va, te = split
    print(f"  test rows {len(te):,}, sensitive {int(y[te].sum()):,} "
          f"({y[te].mean():.1%})")
    if len(np.unique(y[te])) < 2:
        raise SystemExit("the test partition has only one class; AUC undefined.")

    if a.dry_run:
        print("\n--dry-run: the join and the split are checked above. Nothing "
              "was fitted and nothing was written.")
        return

    import torch
    from torch import nn

    print(f"  {sum(p.numel() for p in build(torch, nn, Xd.shape[1], Xc.shape[1]).parameters()):,}"
          f" parameters   cuda {torch.cuda.is_available()}")

    run = start_run(f"cdrlite-cls-{a.protocol}-{Path(a.labels).stem}",
                    config=vars(a), root=a.root)
    (run.dir / "split.txt").write_text(split_text + "\n")

    rows, t0 = [], time.time()
    for s in range(1, a.seeds + 1):
        log(run, f"seed {s} of {a.seeds}")
        r = one_seed(torch, nn, s, Xd, Xc, y, ids, a, run, split)
        rows.append(r)
        log(run, f"  AUC {r['auc']:.4f}  AUPR-sens {r['aupr_sens']:.4f}  "
                 f"acc {r['accuracy']:.4f} (majority {r['majority_rate']:.4f})")
        pd.DataFrame(rows).to_csv(run.dir / "metrics.csv", index=False)

    t = pd.DataFrame(rows)
    lines = []
    for k, floor in (("auc", 0.5), ("aupr_sens", t["no_skill_sens"].iloc[0]),
                     ("aupr_res", 1 - t["no_skill_sens"].iloc[0]),
                     ("accuracy", t["majority_rate"].iloc[0]),
                     ("bal_accuracy", 0.5)):
        v = t[k].to_numpy()
        lines.append(f"{k:<14} mean {v.mean():.4f}   "
                     f"spread {v.min():.4f} to {v.max():.4f}   "
                     f"no-skill {floor:.4f}   above no-skill "
                     f"{v.mean()-floor:+.4f}")
    text = ("\n".join(lines) + "\n\n" + t.to_string(index=False) + "\n\n"
            "Accuracy is reported with the majority-class rate beside it. At high\n"
            "imbalance a model that always answers 'resistant' reaches that rate,\n"
            "so accuracy alone says nothing. AUC and the sensitive-class AUPR are\n"
            "the informative figures.\n\n"
            "The spread across seeds is weight-initialisation variation only, and\n"
            "is reported beside, never combined with, bootstrap intervals over\n"
            "test rows.\n")
    (run.dir / "summary.txt").write_text(text)
    print("\n" + text)
    log(run, f"done in {(time.time()-t0)/60:.1f} min")
    finish_run(run, "ok", f"{a.protocol.upper()} AUC {t['auc'].mean():.4f}, "
                          f"{a.seeds} seeds")
    print(f"Everything is in {run.dir}")


if __name__ == "__main__":
    main()
