#!/usr/bin/env python
"""
main_recovery.py -- intervals on every recovery number, paired.

The recovery chain currently reports four numbers side by side with no interval on
any of them: the measured data, the per-drug probe, CDR-Lite, DeepFusionCDR. The
project's own rule forbids putting two numbers next to each other that way. This
closes that.

    python main_recovery.py \\
      --pred ~/cdr_paper/runs/R022_2026-10-06_cdrlite-biomarker/cdrlite_phaseA_predictions.csv.gz \\
      --mut  ~/my_first_project/Cellline_feature_mining/fea_rebuilt/mutation_rebuilt.csv \\
      --cnv  ~/my_first_project/Cellline_feature_mining/fea_rebuilt/cnv_rebuilt.csv \\
      --out  ~/cdr_paper

Add --probe-pred <probe_predictions.csv.gz> to bring the per-drug probe into the
same resamples. That file is written by probe.py once it is re-run with
the patched version; without it the probe is simply absent from the table rather
than compared across different resamples, which would be meaningless.

HOW THE RESAMPLING WORKS, and why it is done this way.

The reported quantity is a mean of within-tissue AUCs over drug-marker pairs. Two
things make it uncertain: which cell lines happened to be held out, and which pairs
happen to be in the panel. The first is what this bootstrap addresses, because it is
the one that applies to a fixed, pre-specified panel.

CELL LINES are resampled with replacement inside each fold, and the SAME resample is
used for every pair and every predictor. That matters twice over. A cell line appears
in many pairs, so resampling cells rather than rows keeps the correlation between
pairs that really exists. And because all four predictors are scored on identical
resampled cells, the shared movement cancels in the difference, exactly as in
compare_runs.py -- so the interval on a difference is much tighter than the two
separate intervals would suggest, and a difference is called resolved only when its
own interval excludes zero.

The weighted form is exact rather than approximate. Within one tissue stratum the AUC
is the fraction of (marker-positive, marker-negative) cell pairs the predictor orders
correctly. With cell multiplicities w from the resample that becomes

    AUC = (w_pos^T C w_neg) / (w_pos^T T w_neg)

where C holds 1 where the negative cell is predicted more resistant, 0.5 on a tie,
and T marks the cell pairs that share a tissue. C and T do not depend on the
resample, so they are built once and every resample is one matrix product. That is
what makes 2,000 resamples over 21 pairs, 4 folds and up to 6 predictors take
seconds instead of an hour.

B = 2,000 and seed 12345, the same values fixed in advance everywhere else in this
project. Read-only on its inputs.
"""
import argparse
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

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
        print("[runlog not found - writing to the current folder]")
        return R()

    def finish_run(*a, **k):
        pass

    def log(run, m):
        print(m, flush=True)

ap = argparse.ArgumentParser()
ap.add_argument("--pred", required=True,
                help="cdrlite_phaseA_predictions.csv.gz from the CDR-Lite "
                     "recovery run")
ap.add_argument("--mut", required=True)
ap.add_argument("--cnv", required=True)
ap.add_argument("--probe-pred", default=None,
                help="optional probe_predictions.csv.gz from probe.py")
ap.add_argument("--B", type=int, default=2000)
ap.add_argument("--seed", type=int, default=12345)
ap.add_argument("--min_pos", type=int, default=3)
ap.add_argument("--out", default="~/cdr_paper")
ap.add_argument("--panel", default=None,
                help="panel CSV with layer, marker, marker_rule, "
                     "comparator_rule and drug columns. Omit to use the "
                     "built-in 21-pair list, which reproduces R036.")
ap.add_argument("--expr", default=None,
                help="expression matrix, required only for EXPR: rules")
ap.add_argument("--meth", default=None,
                help="methylation matrix, required only for METH: rules")
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()

X = os.path.expanduser
norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())

# ------------------------------------------------- the panel, copied unchanged
BRAFi = ["dabrafenib", "plx4720", "sb590885", "az628"]
MEKi = ["trametinib", "selumetinib", "pd0325901", "refametinib", "binimetinib",
        "cobimetinib"]
ERKi = ["sch772984", "ulixertinib", "vx11e"]
# The built-in list, unchanged in content from R036, with its rules written out
# so that the built-in path and the --panel path go through one resolver. Omit
# --panel and this is what runs, which is why R036 stays reproducible.
def _row(layer, marker, rule, drug, direction, comparator=""):
    return dict(association_id="", core="yes", layer=layer, marker=marker,
                marker_rule=rule, comparator_rule=comparator, drug=drug,
                expected_direction=direction)


PANEL_DEFAULT = (
    [_row("mutation", "BRAF mut", "MUT:BRAF>0", d, "sensitive")
     for d in BRAFi + MEKi + ERKi] +
    [_row("mutation", "KRAS/NRAS mut", "MUT:KRAS>0|MUT:NRAS>0", d, "sensitive")
     for d in MEKi] +
    [_row("copy_number", "ERBB2 gain", "CNV:ERBB2>0", d, "sensitive")
     for d in ["lapatinib", "afatinib"]] +
    [_row("mutation", "EGFR mut", "MUT:EGFR>0", d, "sensitive")
     for d in ["gefitinib", "erlotinib", "afatinib"]] +
    [_row("mutation", "PIK3CA mut", "MUT:PIK3CA>0", d, "sensitive")
     for d in ["alpelisib", "taselisib"]] +
    [_row("mutation", "TP53 wild-type", "MUT:TP53==0", "nutlin3a", "sensitive")]
)


def omics(path):
    M = pd.read_csv(X(path))
    idc = next((c for c in M.columns
                if M[c].astype(str).str.startswith("SIDM").mean() > 0.9), None)
    M = M.set_index(idc) if idc else M.set_index(M.columns[0])
    M.columns = [str(c).upper() for c in M.columns]
    return M


MUT, CNV = omics(a.mut), omics(a.cnv)
LAYERS = {"MUT": MUT, "CNV": CNV}
if a.expr:
    LAYERS["EXPR"] = omics(a.expr)
    print(f"[layer] expression matrix {LAYERS['EXPR'].shape}")
if a.meth:
    LAYERS["METH"] = omics(a.meth)
    print(f"[layer] methylation matrix {LAYERS['METH'].shape}")

_CLAUSE = re.compile(
    r"^\s*(MUT|CNV|EXPR|METH):([^<>=!@]+?)\s*"
    r"(?:@(TOP|BOT)(\d+)|(>=|<=|==|!=|>|<)\s*(-?\d+(?:\.\d+)?))\s*$")


def _clause(text, universe):
    m = _CLAUSE.match(str(text))
    if not m:
        raise KeyError(f"cannot parse rule clause {text!r}")
    lay, tgt = m.group(1), m.group(2).strip().upper()
    M = LAYERS.get(lay)
    if M is None:
        raise KeyError(f"no matrix supplied for {lay}: rules; "
                       f"pass --expr or --meth")
    if tgt not in M.columns:
        raise KeyError(f"{tgt} absent from the {lay} matrix")
    v = M[tgt]
    if m.group(3):
        pct = int(m.group(4)) / 100.0
        if not 0.0 < pct < 1.0:
            raise KeyError(f"quantile {m.group(4)} out of range in {text!r}")
        seen = v.reindex(universe).dropna().astype(float)
        if len(seen) < 3:
            raise KeyError(f"{tgt}: only {len(seen)} scored cells have a value")
        thr = seen.quantile(1.0 - pct) if m.group(3) == "TOP" \
            else seen.quantile(pct)
        return (v >= thr) if m.group(3) == "TOP" else (v <= thr)
    op, num = m.group(5), float(m.group(6))
    return {">": v > num, "<": v < num, ">=": v >= num, "<=": v <= num,
            "==": v == num, "!=": v != num}[op]


def _mask(rule, universe):
    out = None
    for part in str(rule).split("|"):
        if not part.strip():
            continue
        got = _clause(part, universe)
        out = got if out is None else (out | got)
    if out is None:
        raise KeyError("empty rule")
    return out.fillna(False).astype(bool)


def resolve(row, universe):
    """True on positive cells, False on comparator cells, others absent.

    g.sid.map(m) followed by dropna in the record loop turns an absent cell
    into a dropped row, so excluding the middle tertile needs no new branch.
    """
    pos = _mask(row["marker_rule"], universe)
    comp = row.get("comparator_rule")
    if comp is None or str(comp).strip().lower() in ("", "nan", "none"):
        return pos
    neg = _mask(comp, universe)
    both = pos & neg
    if bool(both.any()):
        raise KeyError(f"{int(both.sum())} cells satisfy the marker rule and "
                       f"the comparator rule at once")
    keep = pos | neg
    return pos[keep]


if a.panel:
    _P = pd.read_csv(X(a.panel))
    _need = {"layer", "marker", "marker_rule", "drug"}
    _miss = _need - set(_P.columns)
    if _miss:
        raise SystemExit(f"{a.panel} is missing columns {sorted(_miss)}")
    if "comparator_rule" not in _P.columns:
        _P["comparator_rule"] = ""
    for _c in ("association_id", "core", "expected_direction"):
        if _c not in _P.columns:
            _P[_c] = ""
    PANEL_ROWS = _P.to_dict("records")
    print(f"[panel] {a.panel}")
    print(f"[panel] {len(PANEL_ROWS)} rows; by layer "
          + ", ".join(f"{k} {v}" for k, v in _P.layer.value_counts().items()))
else:
    PANEL_ROWS = PANEL_DEFAULT
    print(f"[panel] built-in list, {len(PANEL_ROWS)} rows, reproduces R036")


W = pd.read_csv(X(a.pred))
need = {"fold", "sid", "dn", "y", "TissueMean"}
missing = need - set(W.columns)
if missing:
    raise SystemExit(f"{a.pred} is missing {sorted(missing)}. This script expects "
                     f"the predictions file written by cdrlite_recovery.py.")
W["sid"] = W.sid.astype(str)
W["dn"] = W.dn.astype(str)

seed_cols = sorted([c for c in W.columns if re.fullmatch(r"CDR-Lite_seed\d+", c)],
                   key=lambda c: int(c.rsplit("seed", 1)[1]))
HAS_CDRLITE = bool(seed_cols)
if not HAS_CDRLITE:
    print("[variant] no CDR-Lite seeds in this file; that predictor is omitted")

# every predictor that will carry an interval; CDR-Lite's seeds are averaged at
# the END, after each seed has its own AUC, so the number compared with the single
# published DeepFusionCDR run is a single model's performance
PRED = {"OBSERVED": "y"}
if "DeepFusionCDR" in W.columns:
    PRED["DFC"] = "DeepFusionCDR"
EXTRA = [c for c in ["TissueMean", "DrugMean", "Ridge", "ElasticNet",
                     "RandomForest", "GradBoost", "DeepTTA", "MLP",
                     "LinearSVR", "RBFSVR"] if c in W.columns]
for c in EXTRA:
    PRED[c] = c
for c in seed_cols:
    PRED[c] = c

print(f"[pred ] {len(W):,} rows, folds {sorted(W.fold.unique())}, "
      f"{W.sid.nunique()} cells, {len(seed_cols)} CDR-Lite seeds")

# ------------------------------------------------------------------ the probe
probe = None
if a.probe_pred:
    probe = pd.read_csv(X(a.probe_pred))
    pl = {c.lower(): c for c in probe.columns}
    pc = pl.get("probe") or pl.get("pred") or pl.get("y_pred")
    if not pc or "sid" not in pl or "fold" not in pl:
        raise SystemExit(f"{a.probe_pred}: need sid, fold and a probe prediction "
                         f"column; found {list(probe.columns)}")
    dcol = pl.get("drug") or pl.get("drug_name")
    probe = probe.rename(columns={pc: "PROBE", pl["sid"]: "sid",
                                  pl["fold"]: "fold", dcol: "dn"})
    probe["sid"] = probe.sid.astype(str)
    probe["dn"] = probe.dn.map(norm)
    # one drug name can carry two GDSC drug ids, and the prediction file then holds
    # two ridge fits for the same cell. The CDR-Lite file groups those ids under one
    # name, so the probe is averaged over them rather than one being dropped -- a
    # silent drop would compare the two sides on different measurements.
    dups = int(probe.duplicated(["dn", "fold", "sid"]).sum())
    if dups:
        print(f"[probe] {dups:,} rows share a (drug name, fold, cell) because the "
              f"drug has more than one id; averaging them")
        probe = (probe.groupby(["dn", "fold", "sid"], as_index=False)
                      .PROBE.mean())
    PRED["PROBE"] = "PROBE"
    print(f"[probe] {len(probe):,} probe predictions joined on (drug, fold, cell)")

# ------------------------------------------------------- build the pair records
records = []
skipped = []
UNIVERSE = pd.Index(sorted(W.sid.unique()))
_seen_rows = set()
_inverted = 0
_wrongdir = 0
for row in PANEL_ROWS:
    mk = str(row["marker"])
    dn = norm(str(row["drug"]))
    _key = (str(row["marker_rule"]), str(row.get("comparator_rule", "")), dn)
    if _key in _seen_rows:
        continue
    _seen_rows.add(_key)
    try:
        m = resolve(row, UNIVERSE)
    except KeyError as e:
        skipped.append(f"{mk}/{dn}: {e}")
        continue
    # expected_direction, frozen in the panel on 10 October. The AUC counts how
    # often a marker-positive cell is ordered as the more sensitive of a pair,
    # so a resistance marker is recovered correctly when that value falls below
    # 0.5. Swapping the labels gives exactly 1 minus the AUC, which is the
    # quantity to pool. Anything other than sensitive or resistant is refused
    # rather than assumed.
    _dir = str(row.get("expected_direction", "")).strip().lower()
    if _dir.startswith("resist"):
        m = ~m
        _inverted += 1
    elif not _dir.startswith("sensit"):
        _wrongdir += 1
        skipped.append(f"{mk}/{dn}: expected_direction {_dir!r} is neither "
                       f"sensitive nor resistant; not scored")
        continue
    folds_used = 0
    for f in sorted(W.fold.unique()):
        g = W[(W.fold == f) & (W.dn == dn)].copy()
        if g.empty:
            continue
        g["pos"] = g.sid.map(m)
        g = g.dropna(subset=["pos"])
        if g.empty:
            continue
        if probe is not None:
            g = g.merge(probe.loc[probe.dn == dn, ["fold", "sid", "PROBE"]],
                        on=["fold", "sid"], how="left")
            # a pair the probe never scored cannot enter a PAIRED comparison
            if g.PROBE.isna().any():
                g = g.dropna(subset=["PROBE"])
        pos = g.pos.astype(bool).to_numpy()
        if pos.sum() < a.min_pos or (~pos).sum() < a.min_pos:
            continue
        records.append(dict(marker=mk, drug=dn, fold=int(f), g=g, pos=pos,
                            layer=str(row.get("layer", "")),
                            association_id=str(row.get("association_id", "")),
                            core=str(row.get("core", "")),
                            expected_direction=str(
                                row.get("expected_direction", ""))))
        folds_used += 1
    if folds_used == 0:
        skipped.append(f"{mk}/{dn}: no fold with {a.min_pos}+ cells on both sides")

print(f"[panel] {_inverted} resistance row(s) inverted so that a recovered "
      f"association reads above 0.5")
if _wrongdir:
    print(f"[panel] {_wrongdir} row(s) refused for an unrecognised "
          f"expected_direction")
pairs = sorted({(r["marker"], r["drug"]) for r in records})
print(f"[panel] {len(pairs)} drug-marker pairs, {len(records)} pair-fold records")
_bylayer = {}
for _r in records:
    _bylayer.setdefault(_r.get("layer", ""), set()).add((_r["marker"], _r["drug"]))
if len(_bylayer) > 1 or "" not in _bylayer:
    print("[panel] testable pairs by layer: "
          + ", ".join(f"{k or 'unlabelled'} {len(v)}"
                      for k, v in sorted(_bylayer.items())))
for s in skipped:
    print(f"[skip ] {s}")
if not pairs:
    raise SystemExit("[stop] nothing testable")

if a.dry_run:
    print("\n--dry-run: records built, nothing resampled, nothing written.")
    raise SystemExit(0)

run = start_run("recovery-intervals", config=vars(a), root=a.out)
log(run, f"{len(pairs)} pairs, {len(records)} pair-fold records, "
         f"{a.B:,} resamples, seed {a.seed}")

# --------------------------------------------- one resample of cells per fold
# The four folds are not a partition: 104 of the 319 cell lines appear in more
# than one fold. Drawing each fold separately counts those cells as independent
# twice over and narrows every interval. With MARKERRANK_CLUSTER_CELLS=1 the
# draw is made once over the distinct cell lines and the SAME multiplicity is
# carried into every fold that cell appears in, which is the cluster bootstrap.
import os as _os
_CLUSTER = _os.environ.get("MARKERRANK_CLUSTER_CELLS", "") == "1"
rng = np.random.default_rng(a.seed)
fold_cells, fold_draw = {}, {}
if _CLUSTER:
    allc = np.array(sorted(W.sid.unique()))
    at = {c: i for i, c in enumerate(allc)}
    gidx = rng.integers(0, len(allc), size=(a.B, len(allc)))
    gmult = np.zeros((a.B, len(allc)), dtype=np.float32)
    np.add.at(gmult, (np.repeat(np.arange(a.B), len(allc)), gidx.ravel()), 1.0)
for f in sorted(W.fold.unique()):
    cells = np.array(sorted(W.sid[W.fold == f].unique()))
    fold_cells[f] = {c: i for i, c in enumerate(cells)}
    if _CLUSTER:
        fold_draw[f] = gmult[:, np.array([at[c] for c in cells])]
        continue
    idx = rng.integers(0, len(cells), size=(a.B, len(cells)))
    # multiplicity of each cell in each resample: the same draw serves every pair
    # and every predictor in that fold
    mult = np.zeros((a.B, len(cells)), dtype=np.float32)
    np.add.at(mult, (np.repeat(np.arange(a.B), len(cells)), idx.ravel()), 1.0)
    fold_draw[f] = mult
log(run, "cell resamples drawn: " +
         ", ".join(f"fold {f} {len(fold_cells[f])} cells" for f in fold_cells))

# ------------------------------------- precompute C and T, then one product each
t0 = time.time()
# per pair: point estimate and B resampled values, for every predictor
point = {p: {} for p in PRED}
boot = {p: {} for p in PRED}
# the pooled estimand: concordant cell-pairs and total cell-pairs kept separately,
# so they can be summed across drug-marker pairs before dividing
numB = {p: {} for p in PRED}
num1 = {p: {} for p in PRED}
denB, den1 = {}, {}

for rec in records:
    g, pos = rec["g"], rec["pos"]
    key = (rec["marker"], rec["drug"])
    f = rec["fold"]
    strata = np.round(g["TissueMean"].to_numpy(float), 6)
    ip = np.where(pos)[0]
    ineg = np.where(~pos)[0]

    # T marks the (positive, negative) cell pairs that share a tissue
    T = (strata[ip][:, None] == strata[ineg][None, :]).astype(np.float32)
    if T.sum() == 0:
        continue

    cmap = fold_cells[f]
    col = np.array([cmap[s] for s in g.sid.to_numpy()])
    Wm = fold_draw[f]
    Wp = Wm[:, col[ip]]
    Wn = Wm[:, col[ineg]]
    den_b = np.einsum("bp,pn,bn->b", Wp, T, Wn, optimize=True)
    den_1 = T.sum()
    denB.setdefault(key, []).append(den_b)
    den1.setdefault(key, []).append(den_1)

    for name, src in PRED.items():
        s = g[src].to_numpy(float)
        # higher predicted ln_IC50 means more resistant, so a correctly ordered
        # cell pair is one where the marker-negative cell scores higher
        d = s[ineg][None, :] - s[ip][:, None]
        C = ((d > 0).astype(np.float32) + 0.5 * (d == 0)) * T
        num_b = np.einsum("bp,pn,bn->b", Wp, C, Wn, optimize=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            auc_b = np.where(den_b > 0, num_b / np.maximum(den_b, 1e-12), np.nan)
        point[name].setdefault(key, []).append(float(C.sum() / den_1))
        boot[name].setdefault(key, []).append(auc_b)
        numB[name].setdefault(key, []).append(num_b)
        num1[name].setdefault(key, []).append(float(C.sum()))

log(run, f"comparison matrices built and multiplied in {time.time()-t0:.1f}s")


def collapse(d_point, d_boot):
    """fold-average within a pair, then pair-average -- the run's own convention"""
    per_pair_pt, per_pair_b = {}, {}
    for key in d_point:
        per_pair_pt[key] = float(np.nanmean(d_point[key]))
        per_pair_b[key] = np.nanmean(np.vstack(d_boot[key]), axis=0)
    return per_pair_pt, per_pair_b


PP_pt, PP_b = {}, {}
for name in PRED:
    PP_pt[name], PP_b[name] = collapse(point[name], boot[name])

# CDR-Lite: average the SEEDS' AUCs, not their predictions
keys = sorted(PP_pt["OBSERVED"])
if HAS_CDRLITE:
    PP_pt["CDR-Lite"] = {k: float(np.mean([PP_pt[c][k] for c in seed_cols]))
                         for k in keys}
    PP_b["CDR-Lite"] = {k: np.mean([PP_b[c][k] for c in seed_cols], axis=0)
                        for k in keys}

REPORT = ["OBSERVED"] + (["PROBE"] if "PROBE" in PRED else []) + \
         (["CDR-Lite"] if HAS_CDRLITE else []) + \
         (["DFC"] if "DFC" in PRED else []) + EXTRA


def over(names, subset):
    """mean over a subset of pairs, point estimate and B resampled values"""
    out = {}
    for n in names:
        pt = float(np.mean([PP_pt[n][k] for k in subset]))
        bb = np.mean([PP_b[n][k] for k in subset], axis=0)
        out[n] = (pt, bb)
    return out


def ci(v):
    return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


lines = []


def say(s=""):
    print(s)
    lines.append(s)


allk = keys
main = over(REPORT + seed_cols, allk)

say(f"Within-tissue AUC over {len(allk)} drug-marker pairs, "
    f"{a.B:,} resamples of the held-out cell lines, seed {a.seed}")
say()
say(f"{'predictor':<12}{'AUC':>8}{'95% interval':>22}"
    f"{'above chance':>14}{'signal recovered':>20}")
say("-" * 76)
obs_pt = main["OBSERVED"][0]
for n in REPORT:
    pt, bb = main[n]
    lo, hi = ci(bb)
    share = ((pt - 0.5) / (obs_pt - 0.5) * 100) if obs_pt > 0.5 else np.nan
    say(f"{n:<12}{pt:>8.4f}   [{lo:.4f}, {hi:.4f}]"
        f"{pt-0.5:>+14.4f}{share:>19.0f}%")
if HAS_CDRLITE:
    say()
    say("Each CDR-Lite seed on its own:")
    for c in seed_cols:
        pt, bb = main[c]
        lo, hi = ci(bb)
        say(f"  {c:<18}{pt:.4f}   [{lo:.4f}, {hi:.4f}]")

for n in REPORT:
    pt, bb = main[n]
    lo, hi = ci(bb)
    if lo <= 0.5 <= hi:
        say(f"  note: {n}'s own interval contains 0.5, so it is not shown to be "
            f"above chance on this panel.")


# ------------------------------------------------------- the pooled estimand
def pooled(names, subset):
    """one AUC over all concordant cell-pairs in the subset, not a mean of AUCs.

    The mean over pairs gives each of the 21 drug-marker pairs equal weight, and 10
    of them are BRAF. Pooling instead weights by how many cell comparisons a pair
    actually contributes, which is the more natural estimand for 'across this panel,
    how often is a marker-positive cell ranked more sensitive than a marker-negative
    one in the same tissue for the same drug'. Both are reported; neither replaces
    the other, and both were specified before this script was run.
    """
    d_pt = float(sum(sum(den1[k]) for k in subset))
    d_bb = sum(np.vstack(denB[k]).sum(axis=0) for k in subset)
    out = {}
    for n in names:
        if n == "CDR-Lite":
            continue
        n_pt = float(sum(sum(num1[n][k]) for k in subset))
        n_bb = sum(np.vstack(numB[n][k]).sum(axis=0) for k in subset)
        out[n] = (n_pt / d_pt, n_bb / np.maximum(d_bb, 1e-12))
    if "CDR-Lite" in names:
        out["CDR-Lite"] = (float(np.mean([out[c][0] for c in seed_cols])),
                           np.mean([out[c][1] for c in seed_cols], axis=0))
    return out


pool = pooled(REPORT + seed_cols, allk)
say()
say(f"POOLED over all cell comparisons in the panel "
    f"({int(sum(sum(den1[k]) for k in allk)):,} within-tissue cell pairs)")
say()
say(f"{'predictor':<12}{'AUC':>8}{'95% interval':>22}{'above chance':>14}")
say("-" * 56)
for n in REPORT:
    pt, bb = pool[n]
    lo, hi = ci(bb)
    say(f"{n:<12}{pt:>8.4f}   [{lo:.4f}, {hi:.4f}]{pt-0.5:>+14.4f}")

# ------------------------------------------------------------ paired differences
say()
say("PAIRED differences. Identical resampled cells for both sides, so the shared")
say("movement cancels. Resolved means the difference's own interval excludes zero.")
say()
say(f"{'difference':<34}{'value':>9}{'95% interval':>22}   verdict")
say("-" * 80)
comparisons = []
if "DFC" in REPORT and HAS_CDRLITE:
    comparisons.append(("CDR-Lite", "DFC"))
if "PROBE" in REPORT:
    comparisons += [("PROBE", "DFC")]
    if HAS_CDRLITE:
        comparisons += [("PROBE", "CDR-Lite")]
if HAS_CDRLITE:
    comparisons += [("OBSERVED", "CDR-Lite")]
if "DFC" in REPORT:
    comparisons.append(("OBSERVED", "DFC"))

diff_rows = []
for label, src in (("mean over pairs", main), ("pooled", pool)):
    say(f"  -- {label}")
    for x, y in comparisons:
        dv = src[x][0] - src[y][0]
        db = src[x][1] - src[y][1]
        lo, hi = ci(db)
        res = (lo > 0) or (hi < 0)
        say(f"{x + ' minus ' + y:<34}{dv:>+9.4f}   [{lo:+.4f}, {hi:+.4f}]   "
            f"{'resolved' if res else 'NOT resolved'}")
        diff_rows.append(dict(estimand=label, comparison=f"{x} minus {y}",
                              value=round(dv, 4), lo=round(lo, 4),
                              hi=round(hi, 4), resolved=bool(res)))

# ------------------------------------------------------------- per marker
say()
say("By marker. Fewer pairs means a wider interval; the two-pair rows cannot")
say("resolve anything on their own and are shown for the pattern, not as claims.")
say()
hdr = f"{'marker':<16}{'pairs':>6}" + "".join(f"{n:>24}" for n in REPORT)
say(hdr)
say("-" * len(hdr))
marker_rows = []
for mk in dict.fromkeys(m for m, _ in pairs):
    sub = [k for k in allk if k[0] == mk]
    if not sub:
        continue
    o = over(REPORT, sub)
    row = f"{mk:<16}{len(sub):>6}"
    rec = dict(marker=mk, pairs=len(sub))
    for n in REPORT:
        pt, bb = o[n]
        lo, hi = ci(bb)
        row += f"{pt:>10.3f} [{lo:.2f},{hi:.2f}]"
        rec[n] = round(pt, 4)
        rec[n + "_lo"], rec[n + "_hi"] = round(lo, 4), round(hi, 4)
    say(row)
    marker_rows.append(rec)

    if "DFC" in REPORT and HAS_CDRLITE:
        db = o["CDR-Lite"][1] - o["DFC"][1]
        lo, hi = ci(db)
        dv = o["CDR-Lite"][0] - o["DFC"][0]
        tag = "resolved" if (lo > 0 or hi < 0) else "not resolved"
        say(f"{'':<16}{'':>6}   CDR-Lite minus DeepFusionCDR {dv:+.3f} "
            f"[{lo:+.3f}, {hi:+.3f}]  {tag}")
        marker_rows[-1].update(cdrlite_minus_dfc=round(dv, 4),
                               cmd_lo=round(lo, 4), cmd_hi=round(hi, 4),
                               cmd_resolved=bool(lo > 0 or hi < 0))

# -------------------------------------------------------------- per pair table
pair_rows = []
for k in allk:
    rec = dict(marker=k[0], drug=k[1])
    for n in REPORT:
        lo, hi = ci(PP_b[n][k])
        rec[n] = round(PP_pt[n][k], 4)
        rec[n + "_lo"], rec[n + "_hi"] = round(lo, 4), round(hi, 4)
    pair_rows.append(rec)

say()
say("What the resampling does and does not cover: it resamples the held-out cell")
say("lines, so it answers 'how much of this depends on which cells were held out'.")
say("The panel itself is fixed and pre-specified, so no interval is placed on the")
say(f"choice of {len(allk)} pairs. Fold assignment, weight initialisation and the published")
say("model's single run are reported separately and never folded into these")
say("intervals.")

pd.DataFrame(diff_rows).to_csv(run.dir / "paired_differences.csv", index=False)
pd.DataFrame(marker_rows).to_csv(run.dir / "by_marker.csv", index=False)
pd.DataFrame(pair_rows).to_csv(run.dir / "by_pair.csv", index=False)
(run.dir / "summary.txt").write_text("\n".join(lines) + "\n")
log(run, f"done in {(time.time()-t0)/60:.1f} min")
finish_run(run, "ok", f"{len(allk)} pairs, {len(REPORT)} predictors")
print(f"\nEverything is in {run.dir}")
