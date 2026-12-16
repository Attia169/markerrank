#!/usr/bin/env python3
"""Why each panel row is or is not testable, counted rather than guessed.

`main_recovery.py` reports one sentence for every excluded row,
"no fold with 3+ cells on both sides", and that sentence hides at least four
different causes. This reads nothing but counts and separates them.

It computes no AUC, draws no resamples and writes no run folder. It reproduces
the record loop's filter exactly and reports the numbers the filter saw.

    python3 -I panel_fold_feasibility.py \\
      --pred ~/cdr_paper/runs/R022_2026-10-06_cdrlite-biomarker/cdrlite_phaseA_predictions.csv.gz \\
      --panel ~/ctrp_work/05_plans/panel_v3_frozen_2026-10-10.csv \\
      --mut ~/my_first_project/Cellline_feature_mining/fea_rebuilt/mutation_rebuilt.csv \\
      --cnv ~/my_first_project/Cellline_feature_mining/fea_rebuilt/cnv_rebuilt.csv \\
      --expr ~/my_first_project/Cellline_feature_mining/fea_rebuilt/mRNA_rebuilt.csv \\
      --meth ~/my_first_project/Cellline_feature_mining/fea_rebuilt/meth_rebuilt.csv

Add --out DIR to write panel_fold_feasibility.csv. Without it nothing is
written at all.

The causes it distinguishes:

  drug_absent     the compound has no rows in the predictions file
  no_matrix       that layer's matrix was not supplied
  target_absent   the gene or region is not a column of its matrix
  thin_rows       the compound is scored on too few cells in every fold
  thin_positive   enough rows, but under 3 marker-positive cells in every fold
  thin_comparator enough positives, but under 3 comparator cells in every fold
  testable        clears the threshold in at least one fold
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

CLAUSE = re.compile(
    r"^\s*(MUT|CNV|EXPR|METH):([^<>=!@]+?)\s*"
    r"(?:@(TOP|BOT)(\d+)|(>=|<=|==|!=|>|<)\s*(-?\d+(?:\.\d+)?))\s*$")


def X(p):
    return os.path.expanduser(str(p))


def omics(path):
    M = pd.read_csv(X(path))
    idc = next((c for c in M.columns
                if M[c].astype(str).str.startswith("SIDM").mean() > 0.9), None)
    M = M.set_index(idc) if idc else M.set_index(M.columns[0])
    M.columns = [str(c).upper() for c in M.columns]
    return M


class Unresolvable(Exception):
    def __init__(self, reason, detail):
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


def clause(text, layers, universe):
    m = CLAUSE.match(str(text))
    if not m:
        raise Unresolvable("rule_unparsed", f"cannot parse {text!r}")
    lay, tgt = m.group(1), m.group(2).strip().upper()
    M = layers.get(lay)
    if M is None:
        raise Unresolvable("no_matrix", f"{lay} matrix not supplied")
    if tgt not in M.columns:
        raise Unresolvable("target_absent", f"{tgt} not a column of {lay}")
    v = M[tgt]
    if m.group(3):
        pct = int(m.group(4)) / 100.0
        seen = v.reindex(universe).dropna().astype(float)
        if len(seen) < 3:
            raise Unresolvable("target_absent",
                               f"{tgt}: {len(seen)} scored cells have a value")
        thr = seen.quantile(1.0 - pct) if m.group(3) == "TOP" \
            else seen.quantile(pct)
        return (v >= thr) if m.group(3) == "TOP" else (v <= thr)
    op, num = m.group(5), float(m.group(6))
    return {">": v > num, "<": v < num, ">=": v >= num, "<=": v <= num,
            "==": v == num, "!=": v != num}[op]


def mask(rule, layers, universe):
    out = None
    for part in str(rule).split("|"):
        if not part.strip():
            continue
        got = clause(part, layers, universe)
        out = got if out is None else (out | got)
    if out is None:
        raise Unresolvable("rule_unparsed", "empty rule")
    return out.fillna(False).astype(bool)


def resolve(row, layers, universe):
    pos = mask(row["marker_rule"], layers, universe)
    comp = row.get("comparator_rule")
    if comp is None or str(comp).strip().lower() in ("", "nan", "none"):
        return pos, False
    neg = mask(comp, layers, universe)
    both = pos & neg
    if bool(both.any()):
        raise Unresolvable("rule_overlap",
                           f"{int(both.sum())} cells match both rules")
    keep = pos | neg
    return pos[keep], True


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--panel", required=True)
    ap.add_argument("--mut", required=True)
    ap.add_argument("--cnv", required=True)
    ap.add_argument("--expr", default=None)
    ap.add_argument("--meth", default=None)
    ap.add_argument("--min_pos", type=int, default=3)
    ap.add_argument("--out", default=None,
                    help="directory for panel_fold_feasibility.csv; omit and "
                         "nothing is written")
    a = ap.parse_args(argv)

    W = pd.read_csv(X(a.pred), usecols=["fold", "sid", "dn"])
    W["sid"] = W.sid.astype(str)
    W["dn"] = W.dn.astype(str).str.strip().str.lower()
    folds = sorted(W.fold.unique())
    universe = pd.Index(sorted(W.sid.unique()))
    print(f"[pred ] {len(W):,} rows, {W.sid.nunique()} cells, "
          f"{W.dn.nunique()} drugs, folds {folds}")
    per_fold_cells = {f: int(W.loc[W.fold == f, 'sid'].nunique()) for f in folds}
    print(f"[pred ] cells per fold {per_fold_cells}")

    layers = {"MUT": omics(a.mut), "CNV": omics(a.cnv)}
    if a.expr:
        layers["EXPR"] = omics(a.expr)
    if a.meth:
        layers["METH"] = omics(a.meth)
    print(f"[layer] supplied {sorted(layers)}")
    for k, M in layers.items():
        print(f"[layer]   {k} {M.shape[0]} cells x {M.shape[1]} columns, "
              f"{len(universe.intersection(M.index))} of "
              f"{len(universe)} scored cells present")

    P = pd.read_csv(X(a.panel))
    if "comparator_rule" not in P.columns:
        P["comparator_rule"] = ""
    for c in ("association_id", "core", "expected_direction"):
        if c not in P.columns:
            P[c] = ""
    print(f"[panel] {len(P)} rows; by layer "
          + ", ".join(f"{k} {v}" for k, v in P.layer.value_counts().items()))

    drugs_in_W = set(W.dn.unique())
    rows = []
    for _, r in P.iterrows():
        dn = str(r["drug"]).strip().lower()
        rec = dict(association_id=r["association_id"], layer=r["layer"],
                   marker=r["marker"], drug=dn, core=r["core"],
                   expected_direction=r["expected_direction"],
                   max_rows=0, max_pos=0, max_neg=0, folds_ok=0,
                   reason="", detail="")

        if dn not in drugs_in_W:
            rec["reason"] = "drug_absent"
            rec["detail"] = "no rows in the predictions file"
            rows.append(rec)
            continue

        try:
            m, excl = resolve(r, layers, universe)
        except Unresolvable as e:
            rec["reason"] = e.reason
            rec["detail"] = e.detail
            rows.append(rec)
            continue
        rec["middle_excluded"] = bool(excl)

        for f in folds:
            g = W[(W.fold == f) & (W.dn == dn)]
            if g.empty:
                continue
            pos = g.sid.map(m).dropna().astype(bool)
            rec["max_rows"] = max(rec["max_rows"], int(len(pos)))
            npos, nneg = int(pos.sum()), int((~pos).sum())
            rec["max_pos"] = max(rec["max_pos"], npos)
            rec["max_neg"] = max(rec["max_neg"], nneg)
            if npos >= a.min_pos and nneg >= a.min_pos:
                rec["folds_ok"] += 1

        if rec["folds_ok"]:
            rec["reason"] = "testable"
        elif rec["max_rows"] < 2 * a.min_pos:
            rec["reason"] = "thin_rows"
            rec["detail"] = (f"best fold scored {rec['max_rows']} cells with a "
                             f"value, needs {2 * a.min_pos}")
        elif rec["max_pos"] < a.min_pos:
            rec["reason"] = "thin_positive"
            rec["detail"] = (f"best fold had {rec['max_pos']} marker-positive "
                             f"cells, needs {a.min_pos}")
        else:
            rec["reason"] = "thin_comparator"
            rec["detail"] = (f"best fold had {rec['max_neg']} comparator "
                             f"cells, needs {a.min_pos}")
        rows.append(rec)

    D = pd.DataFrame(rows)

    print("\n" + "=" * 78)
    print("why each row is or is not testable")
    print("=" * 78)
    order = ["testable", "thin_positive", "thin_comparator", "thin_rows",
             "no_matrix", "target_absent", "drug_absent", "rule_overlap",
             "rule_unparsed"]
    counts = D.reason.value_counts()
    for k in order:
        if k in counts:
            print(f"  {k:<16} {counts[k]:>3}")
    for k in counts.index:
        if k not in order:
            print(f"  {k:<16} {counts[k]:>3}")

    print("\n  by layer and verdict")
    pv = (D.pivot_table(index="layer", columns="reason", values="marker",
                        aggfunc="count", fill_value=0))
    print("    " + pv.to_string().replace("\n", "\n    "))

    tst = D[D.reason == "testable"]
    print(f"\n  testable rows: {len(tst)} of {len(D)}, "
          f"{int(tst.folds_ok.sum())} row-fold cells")
    if len(tst):
        print("    " + tst[["layer", "marker", "drug", "max_pos", "max_neg",
                            "folds_ok"]].to_string(index=False)
              .replace("\n", "\n    "))

    bad = D[~D.reason.isin(["testable"])]
    if len(bad):
        print(f"\n  excluded rows: {len(bad)}")
        print("    " + bad[["layer", "marker", "drug", "max_rows", "max_pos",
                            "max_neg", "reason", "detail"]]
              .to_string(index=False).replace("\n", "\n    "))

    print("\n  Read it this way. thin_positive means the marker is too rare "
          "among the\n  held-out cells of a fold, which is a property of "
          "cell-line panels and not\n  a fault. thin_rows means the compound "
          "is scored on too few cells. Those\n  are different exclusions and "
          "the paper should count them separately.")

    if a.out:
        d = X(a.out)
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, "panel_fold_feasibility.csv")
        if os.path.exists(p):
            print(f"\n  {p} exists; printed above, nothing written.")
        else:
            D.to_csv(p, index=False)
            print(f"\n  written {p}")
    else:
        print("\n  nothing written; pass --out DIR to save the table.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
