"""Figure 3, second build. Cell-blind protocol, paired differences.

What this figure is for, in one sentence: four predictors sit above
DeepFusionCDR with intervals that exclude zero, and two of them read no
molecular data at all.

Changes against figure3_v1
--------------------------
1. ElasticNet is out of the figure. At six times the next largest
   difference it either flattened the other ten or sat as an empty row with
   an arrow, and an empty row shows nothing. It stays in Table I with its
   value and interval, and the text keeps the sentence that uses it. The
   caption says the figure is drawn without it.
2. The zero line is drawn in crimson and labelled DeepFusionCDR inside the
   panel, so a reader knows what zero is without going to the caption.
   This follows the dashed no-skill line in the progress report figures.
3. Crimson now means DeepFusionCDR in this figure as it does in Figure 2,
   which it did not before. The two predictors that read no molecular
   features take ochre instead, which is the colour the progress report
   used for the tissue baseline.

Values and intervals: Table I, as carried in build_results_B.js.

Tick labels are mapped for display only, through DISPLAY. The keys in ROWS
are the data keys and are never rewritten.
"""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig_style as S
import matplotlib.pyplot as plt
import numpy as np

S.apply()

FEAT = S.NAVY          # reads molecular features
FREE = "#c07a2c"       # reads no molecular features
REF = S.CRIMSON        # DeepFusionCDR, the comparator
GRID = "#dcdcdc"

# name, reads molecular features,
#   pcc diff, lo, hi,  rmse diff, lo, hi
ROWS = [
    ("DeepTTA",      True,  +0.0172, +0.0120, +0.0223,
                            -0.1041, -0.1335, -0.0740),
    ("TissueMean",   False, +0.0088, +0.0035, +0.0141,
                            -0.0593, -0.0890, -0.0291),
    ("MLP",          True,  +0.0086, +0.0028, +0.0142,
                            -0.0560, -0.0872, -0.0232),
    ("LinearSVR",    True,  +0.0051, +0.0006, +0.0097,
                            -0.0425, -0.0675, -0.0164),
    ("GradBoost",    True,  +0.0020, -0.0023, +0.0063,
                            -0.0255, -0.0500, -0.0006),
    ("RBF SVR",      True,  +0.0012, -0.0040, +0.0062,
                            -0.0209, -0.0487, +0.0071),
    ("CDR-Lite",     True,  -0.0024, -0.0102, +0.0049,
                            +0.0061, -0.0346, +0.0475),
    ("Ridge",        True,  -0.0096, -0.0134, -0.0059,
                            +0.0276, +0.0087, +0.0482),
    ("RandomForest", True,  -0.0120, -0.0164, -0.0075,
                            +0.0391, +0.0162, +0.0625),
    ("DrugMean",     False, -0.0327, -0.0419, -0.0233,
                            +0.1315, +0.0865, +0.1796),
]

# display only; the data keys in ROWS are untouched
DISPLAY = {"TissueMean": "Drug-by-tissue mean"}

W, H = S.COL2, 3.15


def ax_at(fig, x, y, w, h):
    return fig.add_axes([x / W, y / H, w / W, h / H])


def plain(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#8c8c8c")
    ax.set_axisbelow(True)
    ax.grid(False)
    ax.tick_params(axis="both", length=2.0, pad=2.5, color="#8c8c8c")


def panel(ax, i_d, i_lo, i_hi, xlim, xticks, xlabel, tag_side):
    y = np.arange(len(ROWS))[::-1]
    h = 0.54
    plain(ax)
    for r, yi in zip(ROWS, y):
        col = FEAT if r[1] else FREE
        d, lo, hi = r[i_d], r[i_lo], r[i_hi]
        res = not (lo < 0 < hi)

        ax.plot([lo, hi], [yi, yi], color=col, lw=1.5, zorder=3,
                solid_capstyle="butt")
        for bnd in (lo, hi):
            ax.plot([bnd, bnd], [yi - 0.16, yi + 0.16], color=col, lw=1.0,
                    zorder=3)
        ax.plot([d], [yi], marker="o", markersize=4.6, zorder=5,
                color=col if res else "#ffffff",
                markeredgecolor=col, markeredgewidth=1.0, linestyle="none")
    ax.axvline(0, color=REF, lw=1.1, zorder=5)
    ax.annotate("DeepFusionCDR", (0, len(ROWS) - 0.30),
                xytext=(3 if tag_side == "r" else -3, 0),
                textcoords="offset points", fontsize=6.2, color=REF,
                va="center", ha="left" if tag_side == "r" else "right")
    ax.set_yticks(y)
    ax.set_yticklabels([DISPLAY.get(r[0], r[0]) for r in ROWS], fontsize=6.3)

    ax.set_ylim(-0.7, len(ROWS) - 0.05)
    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_xlabel(xlabel, labelpad=2.5)


def letter(ax, t, dx):
    ax.text(dx, 1.035, t, transform=ax.transAxes, fontsize=7.8,
            fontweight="bold", va="bottom", ha="right", color=S.INK)


fig = plt.figure(figsize=(W, H))
PY, PH = 0.52, 2.18
a = ax_at(fig, 0.95, PY, 2.42, PH)
panel(a, 2, 3, 4, (-0.048, 0.028), [-0.04, -0.02, 0.0, 0.02],
      "Difference in Pearson correlation", "r")
letter(a, "(a)", dx=-0.40)

b = ax_at(fig, 4.42, PY, 2.46, PH)
panel(b, 5, 6, 7, (-0.150, 0.200), [-0.1, 0.0, 0.1, 0.2],
      "Difference in RMSE", "l")
letter(b, "(b)", dx=-0.39)

handles = [
    plt.Line2D([0], [0], marker="o", color=FEAT, lw=1.5, markersize=4.6,
               markeredgecolor=FEAT, label="reads molecular features"),
    plt.Line2D([0], [0], marker="o", color=FREE, lw=1.5, markersize=4.6,
               markeredgecolor=FREE, label="reads no molecular features"),
    plt.Line2D([0], [0], marker="o", color="#6f6f6f", lw=1.5, markersize=4.6,
               markerfacecolor="#ffffff", markeredgecolor="#6f6f6f",
               label="interval contains zero"),
]
fig.legend(handles=handles, loc="upper center", ncol=3,
           bbox_to_anchor=(0.5, 0.999), handlelength=1.5,
           handletextpad=0.5, columnspacing=1.8, borderaxespad=0.0)

S.save(fig, os.path.join(HERE, "figure3_v3_2026-10-22"))
