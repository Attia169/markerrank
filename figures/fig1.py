#!/usr/bin/env python3
"""Figure 1, study design and data flow.

v22. Rebuilt to the convention used by overview figures in this literature:
the figure carries the flow, and nothing else. Every count, setting and
threshold has moved to the caption and to Methods, which is where AGMI and
drGAT put theirs. No panel numbers; the caption names the parts in words.

Layout rules, enforced rather than eyeballed:
  - one left margin per block. Headings, drawings and labels all start there.
  - one line step for stacked text.
  - four type sizes only: heading, body, glyph label, grid tick.
  - before the file is written, every label is tested against its block and
    against every other label in that block. The script prints what fails.

    python3 -I make_fig1_v22.py
"""
import argparse
import math
import os
import sys

FIGW, DPI = 7.16, 600
FIGH = float(os.environ.get("FIGH", "5.92"))   # keeps x and y to scale

FS_HEAD = 10.0
FS_BODY = 9.0
FS_GLYPH = 8.5
FS_TICK = 8.0

INK = "#1a1a1a"
SOFT = "#7a7a7a"
RULE = "#c4c4c4"
SURF = "#ffffff"
NAVY = "#3d4f63"
CRIMSON = "#9c3141"
BLUE = "#8fabd4"
RUST = "#8c2f2f"
T_GREY = "#f0f0f0"
T_BLUE = "#dde5ee"
T_PINK = "#f9ebeb"
OMIC = ["#c3e3c9", "#9ed4ae", "#4cb3ab", "#2e8bbf"]

BLOCKS = {
    "data":  (2.0, 55.0, 35.0, 97.5),
    "model": (37.0, 77.5, 108.0, 97.5),
    "free":  (37.0, 55.0, 108.0, 75.5),
    "band1": (2.0, 46.0, 108.0, 52.5),
    "des":   (2.0, 8.0, 35.0, 43.5),
    "boot":  (37.0, 8.0, 71.0, 43.5),
    "ceil":  (73.0, 8.0, 108.0, 43.5),
}
M = 2.8
STEP = 1.60


def build(out):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    matplotlib.rcParams["svg.fonttype"] = "path"
    matplotlib.rcParams["font.family"] = "serif"
    # Liberation Serif leads the list. It is metrically a Times face, and it
    # is the one this layout was measured and checked against, so the figure
    # comes out the same on every machine instead of shifting with whichever
    # Times-like face happens to be installed.
    matplotlib.rcParams["font.serif"] = ["Liberation Serif",
                                        "Times New Roman",
                                        "Nimbus Roman",
                                        "DejaVu Serif"]
    # the formula in (c) must be set in the same face as the labels
    matplotlib.rcParams["mathtext.fontset"] = "custom"
    for key, sty in (("mathtext.rm", "normal"), ("mathtext.it", "italic"),
                     ("mathtext.bf", "bold"), ("mathtext.cal", "italic"),
                     ("mathtext.sf", "normal"), ("mathtext.tt", "normal")):
        matplotlib.rcParams[key] = "serif:" + sty
    # say which face actually resolved, so a silent fallback cannot ship
    from matplotlib import font_manager as _fm
    _got = _fm.FontProperties(family="serif").get_name()
    print("  type face: " + _got)
    if "DejaVu" in _got:
        print("  WARNING: DejaVu is not on the IEEE font list. Install "
              "Times New Roman, Nimbus Roman or Liberation Serif.")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Ellipse
    from matplotlib.lines import Line2D
    import numpy as np

    fig = plt.figure(figsize=(FIGW, FIGH), dpi=DPI)
    fig.patch.set_facecolor(SURF)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 110)
    ax.set_ylim(7.3, 98.2)
    ax.axis("off")
    fig.canvas.draw()
    REND = fig.canvas.get_renderer()
    INV = ax.transData.inverted()
    T = []

    def bb(t):
        b = t.get_window_extent(REND)
        (x0, y0), (x1, y1) = INV.transform([[b.x0, b.y0], [b.x1, b.y1]])
        return x0, y0, x1, y1

    def width_of(s, size, **kw):
        t = ax.text(0, -50, s, fontsize=size, **kw)
        w = bb(t)
        t.remove()
        return w[2] - w[0]

    def lab(x, y, s, size=FS_BODY, color=INK, ha="left", style="normal",
            weight="normal", rot=0, blk=None, grp=None):
        t = ax.text(x, y, s, ha=ha, va="center", fontsize=size, color=color,
                    style=style, weight=weight, zorder=5, rotation=rot)
        T.append((t, blk, grp))
        return t

    def para(blk, x, y, s, size=FS_GLYPH, color=INK, style="normal",
             limit=None, gid="p"):
        x0, y0, x1, y1 = BLOCKS[blk]
        lim = limit if limit is not None else (x1 - M) - x
        words, lines, cur = s.split(), [], ""
        for w in words:
            trial = (cur + " " + w).strip()
            if cur and width_of(trial, size, style=style) > lim:
                lines.append(cur)
                cur = w
            else:
                cur = trial
        if cur:
            lines.append(cur)
        for i, line in enumerate(lines):
            lab(x, y - i * STEP, line, size, color, style=style, blk=blk,
                grp=gid)
        return y - (len(lines) - 1) * STEP

    LETTER = {"data": "a", "model": "b", "free": "c", "band1": "d",
              "des": "e", "boot": "f", "ceil": "g"}

    def panel(k, title, fc="white", tc=INK):
        x0, y0, x1, y1 = BLOCKS[k]
        # the two arms carry a tint so the split reads before the headings do
        FILL = {"model": "#f4f7fb", "free": "#fdf5f6"}
        ax.add_patch(FancyBboxPatch(
            (x0, y0), x1 - x0, y1 - y0,
            boxstyle="round,pad=0,rounding_size=0.35",
            facecolor=FILL.get(k, "white"),
            edgecolor="#777777", linewidth=0.6, zorder=1))
        lab(x0 + M, y1 - 2.4, "(" + LETTER[k] + ")  " + title, FS_HEAD, tc,
            weight="bold", blk=k)
        return x0 + M

    def arrow(x1_, y1_, x2_, y2_, color=INK, lw=1.0, ms=8):
        ax.annotate("", xy=(x2_, y2_), xytext=(x1_, y1_), zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                    mutation_scale=ms, shrinkA=0, shrinkB=0))

    def nodes(cx, cy, counts, color, gap=1.90, vs=1.25, r=0.32):
        cols = []
        for i, k in enumerate(counts):
            ys = [cy + (k - 1) * vs / 2 - j * vs for j in range(k)]
            cols.append([(cx + i * gap, y) for y in ys])
        for i in range(len(cols) - 1):
            for a in cols[i]:
                for b in cols[i + 1]:
                    ax.add_line(Line2D([a[0], b[0]], [a[1], b[1]], color=color,
                                       lw=0.26, alpha=0.55, zorder=2))
        for col in cols:
            for p in col:
                ax.add_patch(Circle(p, r, facecolor="white", edgecolor=color,
                                    lw=0.7, zorder=3))
        return cx + (len(counts) - 1) * gap + r

    def molecule(gx, gy, sc=1.0, color=NAVY):
        pts = [(0, 0), (1.3 * sc, 0.78 * sc), (2.6 * sc, 0),
               (2.6 * sc, -1.5 * sc), (1.3 * sc, -2.28 * sc), (0, -1.5 * sc)]
        for i in range(len(pts)):
            a, b = pts[i], pts[(i + 1) % len(pts)]
            ax.add_line(Line2D([gx + a[0], gx + b[0]], [gy + a[1], gy + b[1]],
                               color=color, lw=0.85, zorder=2))
        ax.add_line(Line2D([gx + 2.6 * sc, gx + 4.0 * sc],
                           [gy - 1.5 * sc, gy - 2.28 * sc], color=color,
                           lw=0.85, zorder=2))
        ax.add_patch(Circle((gx + 4.0 * sc, gy - 2.28 * sc), 0.34 * sc,
                            facecolor=color, edgecolor="none", zorder=3))
        return gx + 4.4 * sc

    # ------------------------------------------------------------- Data
    X = panel("data", "Data")

    ax.add_patch(Ellipse((X + 12.2, 90.8), 11.0, 2.4, facecolor=NAVY,
                         edgecolor="none", zorder=3))
    ax.add_patch(Rectangle((X + 6.7, 87.4), 11.0, 3.4, facecolor=NAVY,
                           edgecolor="none", zorder=2))
    ax.add_patch(Ellipse((X + 12.2, 87.4), 11.0, 2.4, facecolor="#2e3c4c",
                         edgecolor="none", zorder=3))
    lab(X + 12.2, 89.1, "GDSC2", FS_HEAD, "white", ha="center", weight="bold",
        blk="data")
    arrow(X + 12.2, 86.1, X + 12.2, 83.8, INK, 0.8, 7)

    cw, my = 1.22, 75.8
    for r in range(6):
        for c in range(20):
            v = (r * 5 + c * 7) % 6
            ax.add_patch(Rectangle((X + c * cw, my + r * cw), cw * 0.88,
                                   cw * 0.88,
                                   facecolor=["#ffffff", "#dcdcdc", "#b4b4b4",
                                              "#8c8c8c", "#5a5a5a",
                                              "#c8c8c8"][v],
                                   edgecolor="#e8e8e8", lw=0.26, zorder=2))
    lab(X - 1.1, my + 3 * cw, "drugs", FS_TICK, INK, ha="center", rot=90,
        blk="data")
    lab(X + 10 * cw, my - 1.7, "cell lines", FS_GLYPH, INK, ha="center",
        blk="data")

    lab(X, 71.8, "omics", FS_BODY, INK, weight="bold", blk="data")
    for i, nm in enumerate(["mutation", "copy number", "expression",
                            "methylation"]):
        y = 69.3 - i * 2.20
        ax.add_patch(FancyBboxPatch(
            (X, y - 0.85), 24.4, 1.70,
            boxstyle="round,pad=0,rounding_size=0.22", facecolor=OMIC[i],
            edgecolor=INK, lw=0.45, zorder=2))
        lab(X + 12.2, y, nm, FS_GLYPH, INK, ha="center", blk="data")

    lab(X, 60.2, "drug structure", FS_BODY, INK, weight="bold", blk="data")
    molecule(X + 0.3, 58.2, 0.95)

    # connectors: one weight, one head, routed edge to edge
    CW_, CH_ = 0.8, 7
    arrow(35.0, 86.0, 37.0, 86.0, INK, CW_, CH_)      # a -> b
    arrow(35.0, 64.0, 37.0, 64.0, INK, CW_, CH_)      # a -> c

    # ---------------------------------------------------- published model
    X = panel("model", "The implemented model", "white", NAVY)
    ROW1, ROW2 = 90.0, 82.4

    e = molecule(X + 0.4, 91.5, 0.70)
    lab(X + 1.8, 88.4, "drug", FS_GLYPH, INK, ha="center", blk="model")
    arrow(e + 0.6, ROW1, e + 7.2, ROW1, NAVY, 0.95)
    NG = 3.0
    e = nodes(e + 8.4, ROW1, [3, 4, 3], NAVY, gap=NG, vs=1.45, r=0.36)
    lab(X + 14.9, 85.8, "transformer", FS_GLYPH, INK, ha="center",
        blk="model")

    for i in range(4):
        ax.add_patch(FancyBboxPatch(
            (X, ROW2 - 1.8 + i * 1.05), 8.4, 0.94,
            boxstyle="round,pad=0,rounding_size=0.18", facecolor=OMIC[i],
            edgecolor=INK, lw=0.4, zorder=2))
    lab(X + 4.2, 79.4, "omics", FS_GLYPH, INK, ha="center", blk="model")
    arrow(X + 8.8, ROW2, X + 13.6, ROW2, NAVY, 0.95)
    e2 = nodes(X + 14.9, ROW2, [3, 3], NAVY, gap=NG, vs=1.45, r=0.36)
    # Keep a gap from "omics" whatever the rendering font does to the width,
    # without letting the label reach the prediction module on the right.
    _ow = width_of("omics", FS_GLYPH)
    _cw = width_of("contrastive encoder", FS_GLYPH)
    _cx = max(X + 16.4, X + 4.2 + _ow / 2 + 1.4 + _cw / 2)
    _cx = min(_cx, X + 29.0 - _cw / 2)
    lab(_cx, 79.4, "contrastive encoder", FS_GLYPH, INK, ha="center",
        blk="model")

    hw = width_of("prediction module", FS_BODY) + 3.0
    hx = X + 30.0
    ax.add_patch(FancyBboxPatch(
        (hx, 84.4), hw, 3.6, boxstyle="round,pad=0,rounding_size=0.4",
        facecolor="white", edgecolor=NAVY, linewidth=0.9, zorder=3))
    lab(hx + hw / 2, 86.2, "prediction module", FS_BODY, INK, ha="center",
        blk="model")
    ax.annotate("", xy=(hx, 87.2), xytext=(e + 0.8, ROW1 + 0.4), zorder=4,
                arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.95,
                                mutation_scale=8,
                                connectionstyle="arc3,rad=-0.3"))
    ax.annotate("", xy=(hx, 85.2), xytext=(e2 + 0.8, ROW2 + 0.4), zorder=4,
                arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.95,
                                mutation_scale=8,
                                connectionstyle="arc3,rad=0.3"))
    arrow(hx + hw + 0.6, 86.2, hx + hw + 4.6, 86.2, NAVY, 0.95)
    lab(hx + hw + 5.2, 87.0, "predicted", FS_GLYPH, INK, blk="model",
        grp="pr")
    lab(hx + hw + 5.2, 85.4, "LN(IC50)", FS_GLYPH, INK, blk="model", grp="pr")

    # ------------------------------------------- predictors with no features
    X = panel("free", "Predictors that read no features", "white",
              CRIMSON)
    LW = 33.0
    ax.add_patch(FancyBboxPatch((X, 56.4), LW, 13.0,
                                boxstyle="round,pad=0,rounding_size=0.4",
                                facecolor="white", edgecolor=CRIMSON,
                                linewidth=0.6, zorder=1.6))
    ax.add_patch(FancyBboxPatch((X + LW + 3.2, 56.4), 29.0, 13.0,
                                boxstyle="round,pad=0,rounding_size=0.4",
                                facecolor="white", edgecolor=CRIMSON,
                                linewidth=0.6, zorder=1.6))

    lab(X + 1.8, 67.8, "drug-by-tissue mean", FS_BODY, CRIMSON, weight="bold",
        blk="free")
    tm = [[0.35, 0.80, 0.55, 0.95], [0.90, 0.30, 0.70, 0.60],
          [0.65, 0.45, 1.00, 0.25]]
    gx, gy, gs = X + 4.6, 64.2, 2.20
    for r in range(3):
        for c in range(4):
            ax.add_patch(Rectangle((gx + c * gs, gy - r * gs), gs * 0.92,
                                   gs * 0.92,
                                   facecolor=plt.cm.Reds(0.25 + 0.55 * tm[r][c]),
                                   edgecolor="white", lw=0.55, zorder=2))

    lab(gx - 1.8, gy + gs * 0.46 - gs, "drugs", FS_TICK, INK, ha="center",
        rot=90, blk="free")
    lab(gx + 2 * gs, 58.3, "tissues", FS_TICK, INK, ha="center", blk="free")
    ex = gx + 4 * gs
    arrow(ex + 0.5, 63.1, ex + 3.3, 63.1, CRIMSON, 0.95)
    lab(ex + 3.9, 63.9, "predicted", FS_GLYPH, CRIMSON, blk="free", grp="p3")
    lab(ex + 3.9, 62.3, "LN(IC50)", FS_GLYPH, CRIMSON, blk="free", grp="p3")

    bx = X + LW + 5.0
    lab(bx, 67.8, "additive baseline", FS_BODY, CRIMSON, weight="bold",
        blk="free")
    t = ax.text(bx, 63.4, r"$\hat{y} = \mu + \alpha(\mathrm{drug}) + "
                r"\beta(\mathrm{cell\ line})$", fontsize=FS_BODY, color=INK,
                va="center", zorder=5)
    T.append((t, "free", None))

    arrow(72.5, 55.0, 72.5, 52.5, INK, CW_, CH_)      # c -> d
    ax.add_line(Line2D([108.0, 109.1], [86.0, 86.0], color=INK, lw=CW_,
                       zorder=3))
    ax.add_line(Line2D([109.1, 109.1], [49.5, 86.0], color=INK, lw=CW_,
                       zorder=3))
    arrow(109.1, 49.5, 108.0, 49.5, INK, CW_, CH_)    # b -> d

    # ------------------------------------------------------------- band 1
    x0, y0, x1, y1 = BLOCKS["band1"]
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle="round,pad=0,rounding_size=0.35",
                                facecolor="white", edgecolor="#777777",
                                linewidth=0.6, zorder=1))
    lab(x0 + M, (y0 + y1) / 2,
        "(d)  Both arms are scored on the same held-out rows, "
        "for regression and for classification.",
        FS_BODY, INK, weight="bold", blk="band1")
    arrow(13.0, 46.0, 13.0, 43.5, INK, CW_, CH_)      # d -> e

    # ----------------------------------------------------- four designs
    X = panel("des", "Evaluation designs")

    def grid(gx_, gy_, kind, s=1.08):
        import random
        random.seed({"LPO": 1, "LCO": 2, "LDO": 3, "LTO": 4}[kind])
        for r in range(6):
            for c in range(7):
                if kind == "LPO":
                    v = random.random()
                    f = "white" if v < 0.10 else (RUST if v < 0.24 else BLUE)
                elif kind == "LCO":
                    f = RUST if c in (1, 4, 6) else BLUE
                    if random.random() < 0.07:
                        f = "white"
                elif kind == "LDO":
                    f = RUST if r >= 4 else BLUE
                    if random.random() < 0.07:
                        f = "white"
                else:
                    f = RUST if c >= 4 else BLUE
                    if random.random() < 0.06:
                        f = "white"
                ax.add_patch(Rectangle((gx_ + c * s, gy_ + (5 - r) * s),
                                       s * 0.86, s * 0.86, facecolor=f,
                                       edgecolor="#d8d8d8", lw=0.3, zorder=2))

    GX = X + 1.6
    COL2 = GX + 14.4
    for (gx_, gy_, kind, note) in [(GX, 30.8, "LPO", "random pairs"),
                                   (COL2, 30.8, "LCO", "unseen cells"),
                                   (GX, 19.6, "LDO", "unseen drugs"),
                                   (COL2, 19.6, "LTO", "unseen tissues")]:
        grid(gx_, gy_, kind)
        lab(gx_, gy_ - 1.8, kind, FS_GLYPH, INK, weight="bold", blk="des",
            grp=kind)
        lab(gx_, gy_ - 3.3, note, FS_TICK, INK, blk="des", grp=kind)
    tb = COL2 + 4 * 1.08 - 0.05
    ax.add_line(Line2D([tb, tb], [19.5, 25.9], color=INK, lw=1.2, zorder=5))

    # This row must fit inside the panel whatever face renders it, so the
    # size comes down a step at a time until the three keys and a minimum
    # gap fit the space, and the leftover is then shared between them.
    keys = [(BLUE, "training"), (RUST, "test"), ("white", "not measured")]
    avail = (X + 33.0) - GX
    fs_key = FS_TICK
    while fs_key > 6.0:
        row = sum(1.9 + width_of(nm, fs_key) for _, nm in keys) + 2 * 1.6
        if row + 1.2 <= avail:        # 1.2 of clear air before the border
            break
        fs_key -= 0.2
    gap = 1.6
    xx = GX
    for c_, nm in keys:
        ax.add_patch(Rectangle((xx, 12.2), 1.3, 1.3, facecolor=c_,
                               edgecolor="#c0c0c0", lw=0.45, zorder=3))
        lab(xx + 1.9, 12.85, nm, fs_key, INK, blk="des")
        xx += 1.9 + width_of(nm, fs_key) + gap

    arrow(35.0, 26.0, 37.0, 26.0, INK, 0.8, 7)        # e -> f

    # -------------------------------------------------------- bootstrap
    X = panel("boot", "Paired bootstrap")
    bw, bh, by = 25.0, 11.0, 18.2
    xs, ys = [], []
    for i in range(81):
        t_ = i / 80.0
        z = (t_ - 0.5) / 0.165
        xs.append(X + 1.4 + t_ * bw)
        ys.append(by + bh * math.exp(-0.5 * z * z))
    ax.add_line(Line2D(xs, ys, color=NAVY, lw=1.2, zorder=3))
    ax.add_line(Line2D([X + 0.4, X + 2.4 + bw], [by, by], color=INK, lw=0.9,
                       zorder=3))
    lo, hi = X + 1.4 + 0.175 * bw, X + 1.4 + 0.825 * bw
    for xx in (lo, hi):
        ax.add_line(Line2D([xx, xx], [by, by + 1.6], color=CRIMSON, lw=1.0,
                           zorder=4))
    ax.add_line(Line2D([lo, hi], [by + bh + 2.6, by + bh + 2.6],
                       color=CRIMSON, lw=1.2, zorder=4))
    for xx in (lo, hi):
        ax.add_line(Line2D([xx, xx], [by + bh + 2.0, by + bh + 3.2],
                           color=CRIMSON, lw=1.2, zorder=4))
    lab((lo + hi) / 2, by + bh + 4.0, "95% interval", FS_GLYPH, CRIMSON,
        ha="center", blk="boot")
    zc = X + 1.4 + 0.5 * bw
    ax.add_line(Line2D([zc, zc], [by, by + bh + 1.3], color=INK, lw=0.7,
                       linestyle=(0, (2.2, 1.8)), zorder=3))
    lab(zc, by - 1.8, "zero difference", FS_GLYPH, INK, ha="center",
        blk="boot")

    arrow(71.0, 26.0, 73.0, 26.0, INK, 0.8, 7)        # f -> g

    # ---------------------------------------------------------- ceiling
    X = panel("ceil", "Against the ceiling")
    top, base = 31.2, 21.2
    ax.add_line(Line2D([X, 105.0], [top, top], color=CRIMSON, lw=1.4,
                       zorder=3))
    lab(X, top + 1.8, "ceiling", FS_GLYPH, CRIMSON, blk="ceil")
    ax.add_patch(Circle((X + 2.0, top), 0.60, facecolor=CRIMSON,
                        edgecolor="none", zorder=4))
    ax.add_line(Line2D([X + 2.0, X + 2.0], [base, top], color=CRIMSON, lw=0.9,
                       zorder=3))
    for xx, yv in ((X + 11.0, 27.6), (X + 20.0, 25.4)):
        ax.add_line(Line2D([xx, xx], [base, yv], color=SOFT, lw=0.9, zorder=3))
        ax.add_patch(Circle((xx, yv), 0.60, facecolor=SOFT, edgecolor="none",
                            zorder=4))
    ax.add_line(Line2D([X, 105.0], [base, base], color=SOFT, lw=0.75,
                       linestyle=(0, (2.5, 2.0)), zorder=3))
    lab(105.0, base + 1.3, "chance", FS_TICK, INK, ha="right", blk="ceil")
    ax.annotate("", xy=(X + 7.4, top), xytext=(X + 7.4, 27.6), zorder=4,
                arrowprops=dict(arrowstyle="<|-|>", color=INK, lw=0.8,
                                mutation_scale=6))
    lab(X + 8.0, 29.4, "the gap", FS_TICK, INK, blk="ceil")
    lab(X + 2.0, 19.4, "measured", FS_TICK, INK, ha="center", blk="ceil",
        grp="mr")
    lab(X + 2.0, 18.0, "responses", FS_TICK, INK, ha="center", blk="ceil",
        grp="mr")
    ax.add_line(Line2D([X + 11.0, X + 20.0], [20.0, 20.0], color=SOFT, lw=0.65,
                       zorder=3))
    lab(X + 15.5, 18.6, "any predictor", FS_TICK, INK, ha="center",
        blk="ceil")

    # --------------------------------------------------------- the tests
    def hit(a, b):
        return (a[0] < b[2] - 0.08 and b[0] < a[2] - 0.08 and
                a[1] < b[3] - 0.08 and b[1] < a[3] - 0.08)

    bad = []
    for i in range(len(T)):
        for j in range(i + 1, len(T)):
            if T[i][1] != T[j][1] or T[i][1] is None:
                continue
            if T[i][2] is not None and T[i][2] == T[j][2]:
                continue
            if hit(bb(T[i][0]), bb(T[j][0])):
                bad.append("%-6s COLLIDE  %-22s %s" % (
                    T[i][1], T[i][0].get_text()[:22],
                    T[j][0].get_text()[:22]))
    for t, k, _g in T:
        if k is None:
            continue
        x0, y0, x1, y1 = BLOCKS[k]
        a = bb(t)
        why = []
        if a[0] < x0 + 0.7:
            why.append("left %.1f" % (x0 + 0.7 - a[0]))
        if a[2] > x1 - 0.7:
            why.append("right %.1f" % (a[2] - (x1 - 0.7)))
        if a[1] < y0 + 0.5:
            why.append("below %.1f" % (y0 + 0.5 - a[1]))
        if a[3] > y1 - 0.5:
            why.append("above %.1f" % (a[3] - (y1 - 0.5)))
        if why:
            bad.append("%-6s OUTSIDE  %-30s %s" % (k, t.get_text()[:30],
                                                   ", ".join(why)))
    if bad:
        print("  PROBLEMS:")
        for b_ in bad:
            print("    " + b_)
    else:
        print("  clean: every label inside its block, nothing touching")

    FIGDIR = os.environ.get("CDR_FIGDIR") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "figures")
    os.makedirs(FIGDIR, exist_ok=True)
    out = os.path.join(FIGDIR, os.path.basename(out))
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out + "." + ext, facecolor=SURF)
    print("  written " + out + ".png, .pdf, .svg")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figure1_v22")
    build(ap.parse_args(argv).out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
