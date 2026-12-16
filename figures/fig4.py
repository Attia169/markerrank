"""Figure 4. Share of the attainable correlation, with intervals.

Every value and every interval is read from
runs/R075_2026-10-19_ceiling-bootstrap/ceiling_intervals.csv, rows
"share of ceiling, <predictor> (sigma=1.1698)". Nothing is derived. The
point estimates agree to three decimals with Supplementary Table S5, which
is the check that the two were built from the same run.

The crimson rule at 1.0 is the ceiling itself, 0.6418 in correlation units
with its own interval 0.6020 to 0.6643, which the caption gives.

Two rows of the file are not drawn. DrugMean returns a per-drug correlation
of zero by construction, so its share is zero and it would flatten the
axis. The DeepFusionCDR with ElasticNet ensemble was dropped from the paper
on 14 October and is not among the twelve predictors of Table I.

Single column, which saves page space against the eight-page limit.
"""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig_style as S
import matplotlib.pyplot as plt
import numpy as np

S.apply()

FEAT = S.NAVY
FREE = "#c07a2c"
REF = S.CRIMSON
GRID = "#dcdcdc"

# name, share, lo, hi, colour
ROWS = [
    ("DeepTTA",       0.8076, 0.7716, 0.8566, FEAT),
    ("LinearSVR",     0.7675, 0.7256, 0.8160, FEAT),
    ("MLP",           0.7647, 0.7290, 0.8140, FEAT),
    ("RBF SVR",       0.7435, 0.7087, 0.7919, FEAT),
    ("TissueMean",    0.7098, 0.6660, 0.7628, FREE),
    ("ElasticNet",    0.6929, 0.6446, 0.7466, FEAT),
    ("CDR-Lite",      0.6886, 0.6348, 0.7558, FEAT),
    ("DeepFusionCDR", 0.6851, 0.6347, 0.7400, REF),
    ("GradBoost",     0.6746, 0.6286, 0.7305, FEAT),
    ("RandomForest",  0.6577, 0.6143, 0.7111, FEAT),
    ("Ridge",         0.6084, 0.5468, 0.6708, FEAT),
]

W, H = S.COL1, 2.72
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0.86 / W, 0.40 / H, 1.52 / W, 2.14 / H])

for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color("#8c8c8c")
ax.set_axisbelow(True)
ax.grid(False)
ax.tick_params(axis="both", length=2.0, pad=2.5, color="#8c8c8c")

n = len(ROWS)
y = np.arange(n)[::-1]
for (name, v, lo, hi, col), yi in zip(ROWS, y):
    ax.plot([lo, hi], [yi, yi], color=col, lw=1.5, zorder=3,
            solid_capstyle="butt")
    for bnd in (lo, hi):
        ax.plot([bnd, bnd], [yi - 0.17, yi + 0.17], color=col, lw=1.0,
                zorder=3)
    ax.plot([v], [yi], marker="o", markersize=4.4, color=col,
            markeredgecolor=col, linestyle="none", zorder=5)

ax.axvline(1.0, color=REF, lw=1.2, zorder=6)
ax.annotate("ceiling", (1.0, n - 0.42), xytext=(-3, 0),
            textcoords="offset points", fontsize=6.2, color=REF,
            va="center", ha="right")
ax.set_yticks(y)
ax.set_yticklabels([r[0] for r in ROWS], fontsize=6.3)
ax.set_ylim(-0.75, n - 0.25)
ax.set_xlim(0.52, 1.02)
ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
ax.set_xlabel("Share of the per-drug ceiling", labelpad=2.5)

handles = [
    plt.Line2D([0], [0], marker="o", color=REF, lw=1.5, markersize=4.4,
               markeredgecolor=REF, label="DeepFusionCDR"),
    plt.Line2D([0], [0], marker="o", color=FREE, lw=1.5, markersize=4.4,
               markeredgecolor=FREE, label="no molecular features"),
    plt.Line2D([0], [0], marker="o", color=FEAT, lw=1.5, markersize=4.4,
               markeredgecolor=FEAT, label="other predictors"),
]
fig.legend(handles=handles, loc="upper left", ncol=1,
           bbox_to_anchor=(2.46 / W, (0.40 + 2.14) / H), handlelength=1.2,
           handletextpad=0.45, labelspacing=0.42, borderaxespad=0.0,
           fontsize=6.4)

S.save(fig, os.path.join(HERE, "figure4_2026-10-22"))
