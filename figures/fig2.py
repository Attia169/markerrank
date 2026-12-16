"""Figure 2, built on the horizontal form. Third pass.

Changes in this pass, against figure2_v2
----------------------------------------
1. No value is printed beside any bar. The previous pass printed them on the
   regression bars and not on the classification bars, because thirty bars
   in a panel cannot carry labels at a readable size. One figure should not
   encode the same thing two ways, so the labels come off everywhere and
   Supplementary Tables S3 and S4 carry the exact values. With the labels
   gone the axes no longer need the slack that held them, so the bars run
   the full width of each panel.
2. The colour key is one row, centred across the top of the figure.

Carried over from the second pass
---------------------------------
3. All three class ratios are drawn, not only 1:1.
4. Nothing on an axis explains itself. "bars from chance 0.5", "lower is
   better", "higher is better" and the two bold section headings are gone.
   Every one of those facts belongs in the caption.
5. Model names appear on every panel, not only the leftmost of each row.

Two things the caption must now carry, because the figure no longer says
them:
  * panels (a) to (c) are the random pair split, (d) and (e) the released
    label files at three class ratios;
  * RMSE in (c) is the one metric where a lower value is better;
  * the axes in (d) and (e) start at 0.70, not at 0.

Axes are placed in inches rather than by gridspec, because the two rows need
different left gutters: row two carries a ratio label and a model name, row
one carries only a model name.

Values: Supplementary Tables S3 and S4, every cell of both. All ninety were
checked against build_supplement_repro_v2.js before this was drawn.
"""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig_style as S
import fig2_data as D
import matplotlib.pyplot as plt
import numpy as np

S.apply()

PUB = "#b9bcc0"
OUR = S.NAVY
LEAD = S.CRIMSON
GRID = "#dcdcdc"
RULE = "#e8e8e8"

COLS = [LEAD if m == "DeepFusionCDR" else OUR for m in D.MODELS]

W, H = S.COL2, 5.40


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


def letter(ax, t, dx=-0.055):
    ax.text(dx, 1.045, t, transform=ax.transAxes, fontsize=7.8,
            fontweight="bold", va="bottom", ha="right", color=S.INK)


fig = plt.figure(figsize=(W, H))

# ------------------------------------------------- row one, regression
R1_Y, R1_H, R1_W, R1_GAP = 3.78, 1.14, 1.58, 0.72
R1_X0 = 0.84


def row1(ax, pub, our, xlim, xticks, xlabel):
    y = np.arange(5)[::-1]
    h = 0.36
    plain(ax)
    ax.barh(y + h / 2, pub, h, color=PUB, edgecolor="none", zorder=3)
    ax.barh(y - h / 2, our, h, color=COLS, edgecolor="none", zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(D.MODELS, fontsize=6.0)

    ax.set_ylim(-0.62, 4.62)
    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_xlabel(xlabel, labelpad=2.5)


a = ax_at(fig, R1_X0, R1_Y, R1_W, R1_H)
row1(a, D.PCC_PUB, D.PCC_OUR, (0, 1.0), [0, 0.25, 0.5, 0.75, 1.0],
     "Pearson correlation")
letter(a, "(a)", dx=-0.42)

b = ax_at(fig, R1_X0 + R1_W + R1_GAP, R1_Y, R1_W, R1_H)
row1(b, D.SCC_PUB, D.SCC_OUR, (0, 1.0), [0, 0.25, 0.5, 0.75, 1.0],
     "Spearman correlation")
letter(b, "(b)", dx=-0.42)

c = ax_at(fig, R1_X0 + 2 * (R1_W + R1_GAP), R1_Y, R1_W, R1_H)
row1(c, D.RMSE_PUB, D.RMSE_OUR, (0, 3.0), [0, 1, 2, 3], "RMSE")
letter(c, "(c)", dx=-0.42)

# --------------------------------------------- row two, classification
R2_Y, R2_H, R2_W, R2_GAP = 0.54, 2.42, 2.52, 0.98
R2_X0 = 1.00

STEP = 3.0 + 0.9            # three ratios plus a gap between models
SPAN = 4 * STEP + 2.0


def row2(ax, pub, our, xlim, xticks, xlabel):
    plain(ax)
    h = 0.40
    for mi in range(5):
        for j, r in enumerate(D.RATIOS):
            yv = -(mi * STEP + j)
            ax.barh(yv + h / 2, pub[r][mi], h, color=PUB, edgecolor="none",
                    zorder=3)
            ax.barh(yv - h / 2, our[r][mi], h, color=COLS[mi],
                    edgecolor="none", zorder=3)
    for mi in range(4):
        ax.axhline(-(mi * STEP + 2.45), color=RULE, lw=0.6, zorder=1)
    ax.set_yticks([-(mi * STEP + j) for mi in range(5)
                   for j in range(3)])
    ax.set_yticklabels(D.RATIOS * 5, fontsize=6.0)
    ax.set_ylim(-(SPAN + 0.75), 0.75)
    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_xlabel(xlabel, labelpad=2.5)
    for mi, m in enumerate(D.MODELS):
        ax.text(-0.125, -(mi * STEP + 1.0), m,
                transform=ax.get_yaxis_transform(), fontsize=6.0,
                va="center", ha="right", color=S.INK)


d = ax_at(fig, R2_X0, R2_Y, R2_W, R2_H)
row2(d, D.AUC_PUB, D.AUC_OUR, (0.70, 0.90),
     [0.70, 0.75, 0.80, 0.85, 0.90], "AUC")
letter(d, "(d)", dx=-0.165)

e = ax_at(fig, R2_X0 + R2_W + R2_GAP, R2_Y, R2_W, R2_H)
row2(e, D.AUPR_PUB, D.AUPR_OUR, (0.70, 1.00), [0.70, 0.80, 0.90, 1.00],
     "AUPR")
letter(e, "(e)", dx=-0.165)

# --------------------------------------- key, one row, centred on top
handles = [plt.Rectangle((0, 0), 1, 1, fc=PUB, ec="none", label="original"),
           plt.Rectangle((0, 0), 1, 1, fc=OUR, ec="none",
                         label="reproduced here"),
           plt.Rectangle((0, 0), 1, 1, fc=LEAD, ec="none",
                         label="DeepFusionCDR, reproduced here")]
fig.legend(handles=handles, loc="upper center", ncol=3,
           bbox_to_anchor=(0.5, 0.999), handlelength=1.0,
           handleheight=0.85, handletextpad=0.5, columnspacing=1.8,
           borderaxespad=0.0)

S.save(fig, os.path.join(HERE, "figure2_v5_2026-10-22"))
