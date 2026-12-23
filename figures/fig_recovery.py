"""Recovery figure, built from a real recovery-intervals run.

Usage:
    python fig_recovery.py ~/cdr_paper/runs/R084_2026-12-21_recovery-intervals

Writes figure_recovery.png and figure_recovery.pdf beside this script.

Panel (a)  markers by predictors, cell colour is within-tissue AUC.
           A dark outline means the cell's own 95% interval excludes 0.500.
Panel (b)  each predictor's AUC over all pairs, with its 95% interval.
Panel (c)  how many markers each predictor recovers.
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

# ----------------------------------------------------------------- style
INK, CRIMSON, OCHRE, GREY = "#384860", "#983040", "#D9A441", "#8E9BAA"
CMAP = LinearSegmentedColormap.from_list(
    "rec", ["#13596B", "#5E9AA6", "#B7CDD2", "#EDEDEC",
            "#DCB9BC", "#BE7A82", "#983040"])

# predictors that read no molecular features, drawn in ochre
NO_FEATURES = {"TissueMean", "DrugMean"}
# pretty names for the axis
PRETTY = {"DFC": "DeepFusionCDR", "RBFSVR": "RBF SVR",
          "TissueMean": "drug-by-tissue mean", "DrugMean": "drug mean",
          "OBSERVED": "measured response"}

RUN = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else
                         "~/cdr_paper/runs/R084_2026-12-21_recovery-intervals")

# ----------------------------------------------------------------- inputs
bm = pd.read_csv(os.path.join(RUN, "by_marker.csv"))

summary = open(os.path.join(RUN, "summary.txt")).read()
block = summary.split("Each ")[0]
ROW = re.compile(r"^(\S+)\s+([01]\.\d+)\s+\[([01]\.\d+),\s*([01]\.\d+)\]"
                 r"\s+([+-][01]?\.\d+)\s+(-?\d+)%", re.M)
hits = ROW.findall(block)
if not hits:
    raise SystemExit("could not parse the summary table; check summary.txt")
main = {h[0]: (float(h[1]), float(h[2]), float(h[3]), int(h[5])) for h in hits}

# predictors, best first, measured response held out as the reference
preds = [p for p in main if p != "OBSERVED"]
preds.sort(key=lambda p: -main[p][0])
cols = ["OBSERVED"] + preds
missing = [c for c in cols if c not in bm.columns]
if missing:
    raise SystemExit(f"by_marker.csv has no column for {missing}")

A = bm[cols].to_numpy(float)
LO = bm[[c + "_lo" for c in cols]].to_numpy(float)
HI = bm[[c + "_hi" for c in cols]].to_numpy(float)
SIG = (LO > 0.5) | (HI < 0.5)
ROWS = bm["marker"].tolist()

# ------------------------------------------- sensitivity / resistance split
panel_path = os.path.expanduser(
    "~/ctrp_work/05_plans/panel_v4_cut-median_2026-11-11.csv")
is_res = np.zeros(len(ROWS), dtype=bool)
if os.path.exists(panel_path):
    P = pd.read_csv(panel_path)
    dcol = next((c for c in P.columns if "direction" in c.lower()), None)
    mcol = next((c for c in P.columns if c.lower() == "marker"), None)
    if dcol and mcol:
        d = (P.groupby(mcol)[dcol]
               .agg(lambda s: s.astype(str).str.lower().str.contains("resist").mean()))
        is_res = np.array([d.get(m, 0.0) > 0.5 for m in ROWS])

nrec_row = (LO[:, 1:] > 0.5).sum(axis=1)
idx_sens = [i for i in range(len(ROWS)) if not is_res[i]]
idx_res = [i for i in range(len(ROWS)) if is_res[i]]
idx_sens.sort(key=lambda i: -nrec_row[i])
idx_res.sort(key=lambda i: -nrec_row[i])
oi = idx_sens + idx_res

A, LO, HI, SIG = A[oi], LO[oi], HI[oi], SIG[oi]
ROWS = [ROWS[i] for i in oi]
NS, NA, NP = len(idx_sens), len(ROWS), len(cols)

auc = np.array([main[c][0] for c in cols])
lo = np.array([main[c][1] for c in cols])
hi = np.array([main[c][2] for c in cols])
up = (LO > 0.5).sum(axis=0)      # markers ordered correctly, interval clear of 0.5
dn = (HI < 0.5).sum(axis=0)      # markers ordered backwards, interval clear of 0.5
labels = [PRETTY.get(c, c) for c in cols]

# ----------------------------------------------------------------- canvas
fig = plt.figure(figsize=(7.4, 8.4), dpi=400)
L, B, W, H = 0.280, 0.400, 0.500, 0.500
ax = fig.add_axes([L, B, W, H])
axb = fig.add_axes([L, 0.228, W, 0.130], sharex=ax)   # AUC with interval
axd = fig.add_axes([L, 0.108, W, 0.088], sharex=ax)   # markers resolved
axc = fig.add_axes([L + W + 0.026, B, 0.019, H])

# ----------------------------------------------------------------- (a) grid
vmin, vmax = 0.30, 0.70
im = ax.imshow(np.clip(A, vmin, vmax), aspect="auto", cmap=CMAP,
               norm=TwoSlopeNorm(vmin=vmin, vcenter=0.5, vmax=vmax))
for i in range(NA):
    for j in range(NP):
        if SIG[i, j]:
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                   lw=0.9, ec=INK, zorder=3))
ax.set_xticks(range(NP))
ax.set_xticklabels(labels, rotation=45, ha="left", fontsize=7.4, color=INK)
ax.xaxis.set_ticks_position("top")
ax.set_yticks(range(NA))
ax.set_yticklabels(ROWS, fontsize=7.0, color=INK)
ax.tick_params(length=0)
ax.set_xticks(np.arange(-0.5, NP, 1), minor=True)
ax.set_yticks(np.arange(-0.5, NA, 1), minor=True)
ax.grid(which="minor", color="white", lw=1.0)
# the measured response is the reference, not a predictor
ax.axvline(0.5, color="white", lw=3.2, zorder=4)
for s in ax.spines.values():
    s.set_visible(False)

if NS and NS < NA:
    XB = -0.470
    for a0, a1, lab in ((0, NS, "Sensitivity"), (NS, NA, "Resistance")):
        y0, y1 = a0 - 0.35, a1 - 0.65
        ax.add_artist(Line2D([XB, XB], [y0, y1], lw=0.9, color=INK,
                             transform=ax.get_yaxis_transform(), clip_on=False))
        ax.text(XB - 0.012, (y0 + y1) / 2, lab, rotation=90, fontsize=8.2,
                color=INK, fontweight="bold", ha="right", va="center",
                transform=ax.get_yaxis_transform())

# ----------------------------------------------------------------- (b) AUC
axb.axhline(0.5, lw=0.8, ls=(0, (3, 2)), color=GREY, zorder=1)
for i, c in enumerate(cols):
    solid = (lo[i] > 0.5) or (hi[i] < 0.5)
    face = CRIMSON if c == "DFC" else (OCHRE if c in NO_FEATURES else INK)
    axb.plot([i, i], [lo[i], hi[i]], lw=1.4, color=GREY,
             solid_capstyle="round", zorder=2)
    axb.plot(i, auc[i], "o", ms=5.0, zorder=4,
             color=face if solid else "white",
             mec=face, mew=1.2)
axb.xaxis.set_visible(False)
pad = 0.012
axb.set_ylim(min(lo.min(), 0.49) - pad, max(hi.max(), 0.51) + pad)
axb.set_yticks([0.45, 0.50, 0.55, 0.60])
axb.tick_params(labelsize=6.9, colors=INK, length=3)
axb.set_ylabel("AUC over\nall pairs, 95% CI", fontsize=6.9, color=INK,
               linespacing=1.3)
for nm, sp in axb.spines.items():
    sp.set_visible(nm == "left")
axb.spines["left"].set_color(INK)
axb.spines["left"].set_linewidth(0.8)
axb.grid(axis="y", lw=0.4, color=GREY, alpha=0.30)
axb.set_axisbelow(True)

# ----------------------------------------------------------- (c) recovered
bar_col = [CRIMSON if c == "DFC" else (OCHRE if c in NO_FEATURES else INK)
           for c in cols]
axd.bar(range(NP), up, width=0.62, color=bar_col, alpha=0.85)
axd.bar(range(NP), -dn, width=0.62, color=bar_col, alpha=0.35)
axd.axhline(0, lw=0.8, color=INK, zorder=3)
axd.xaxis.set_visible(False)
m = max(up.max(), dn.max(), 1)
axd.set_ylim(-m * 1.25, m * 1.25)
axd.set_yticks([-m, 0, m])
axd.set_yticklabels([str(m), "0", str(m)])
axd.tick_params(labelsize=6.9, colors=INK, length=3)
axd.set_ylabel("markers\nresolved", fontsize=6.9, color=INK, linespacing=1.3)
for nm, sp in axd.spines.items():
    sp.set_visible(nm == "left")
axd.spines["left"].set_color(INK)
axd.spines["left"].set_linewidth(0.8)
axd.grid(axis="y", lw=0.4, color=GREY, alpha=0.30)
axd.set_axisbelow(True)

# ----------------------------------------------------------------- scale
cb = fig.colorbar(im, cax=axc, orientation="vertical")
cb.set_ticks([0.3, 0.4, 0.5, 0.6, 0.7])
cb.ax.tick_params(labelsize=6.9, colors=INK, length=2)
cb.outline.set_visible(False)
axc.text(6.4, 0.5, "within-tissue AUC", rotation=90, fontsize=7.4, color=INK,
         ha="center", va="center", transform=axc.transAxes)
axc.text(4.1, 0.99, "ordered correctly", rotation=90, fontsize=6.6, color=GREY,
         ha="center", va="top", transform=axc.transAxes)
axc.text(4.1, 0.01, "ordered wrongly", rotation=90, fontsize=6.6, color=GREY,
         ha="center", va="bottom", transform=axc.transAxes)

PX = 0.055
for y, lab in ((B + H + 0.090, "(a)"), (0.228 + 0.130 + 0.006, "(b)"),
               (0.108 + 0.088 + 0.006, "(c)")):
    fig.text(PX, y, lab, fontsize=9.2, color=INK, fontweight="bold",
             ha="left", va="bottom")

for ext in ("png", "pdf"):
    plt.savefig(f"figure_recovery.{ext}", bbox_inches="tight",
                facecolor="white")

# ------------------------------------------- standalone forest plot, for the paper
# house style: 3.30 in single column (as figure4), 7.08 in full width, 600 dpi
FW = 3.30
f2 = plt.figure(figsize=(FW, 4.10), dpi=600)
a2 = f2.add_axes([0.42, 0.11, 0.55, 0.86])
y = np.arange(NP)[::-1]
a2.axvline(0.5, lw=0.8, ls=(0, (3, 2)), color=GREY, zorder=1)
for i, c in enumerate(cols):
    solid = (lo[i] > 0.5) or (hi[i] < 0.5)
    face = CRIMSON if c == "DFC" else (OCHRE if c in NO_FEATURES else INK)
    a2.plot([lo[i], hi[i]], [y[i], y[i]], lw=1.2, color=GREY,
            solid_capstyle="round", zorder=2)
    a2.plot(auc[i], y[i], "o", ms=4.4, zorder=4,
            color=face if solid else "white", mec=face, mew=1.0)
a2.axhline(y[0] - 0.5, lw=0.7, color=INK, zorder=3)
a2.set_yticks(y)
a2.set_yticklabels(labels, fontsize=6.8, color=INK)
a2.set_ylim(-0.7, NP - 0.3)
a2.set_xlabel("within-tissue AUC, 95% CI", fontsize=7.2, color=INK)
a2.set_xticks([0.40, 0.45, 0.50, 0.55, 0.60])
a2.set_xlim(min(lo.min(), 0.40) - 0.012, max(hi.max(), 0.60) + 0.012)
a2.text(0.5, -0.45, "chance", ha="center", va="center", fontsize=6.2,
        color=GREY, bbox=dict(fc="white", ec="none", pad=1.2))
a2.tick_params(labelsize=6.4, colors=INK, length=2.5)
for nm, sp in a2.spines.items():
    sp.set_visible(nm in ("left", "bottom"))
for nm in ("left", "bottom"):
    a2.spines[nm].set_color(INK)
    a2.spines[nm].set_linewidth(0.8)
a2.set_axisbelow(True)
for ext in ("png", "pdf"):
    f2.savefig(f"figure_recovery_forest.{ext}", bbox_inches="tight",
               facecolor="white")
print("predictors, best first:", ", ".join(labels))
print("markers ordered right :", dict(zip(labels, up.tolist())))
print("markers ordered wrong :", dict(zip(labels, dn.tolist())))
print("saved figure_recovery.png and .pdf")
