#!/usr/bin/env python3
"""
Critical-difference diagram for the Friedman and Nemenyi test on the
cell-blind held-out rows.

    python make_cd_diagram.py

Writes cd_diagram.svg, cd_diagram.png and cd_diagram.pdf into the current
directory. Use the PDF in Word and the SVG if the journal asks for vector
source.

Numbers come from fig4_test.py, run on 26 November 2026. They are written in
here so the figure can be drawn again without the run files.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------- numbers
NAMES = ["DeepTTA", "LinearSVR", "RBF SVR", "MLP", "ElasticNet", "Drug-by-tissue mean",
         "DeepFusionCDR", "GradBoost", "CDR-Lite", "RandomForest", "Ridge"]
VALS = [2.7730, 3.2010, 4.2360, 4.5720, 5.7600, 6.2050, 6.8340, 7.3010,
        7.3580, 8.1970, 9.5630]
CD = 0.9976
FIGDIR = os.environ.get("CDR_FIGDIR") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
os.makedirs(FIGDIR, exist_ok=True)
OUT = os.path.join(FIGDIR, "cd_diagram")

# ----------------------------------------------------------------- layout
WIDTH, HEIGHT = 7.16, 3.45     # inches, double column in IEEE two-column
STEP = 0.125                   # vertical gap between rows
PAD, ARM = 1.05, 2.55          # where the arms stop, and room for names
FS_RANK, FS_NAME, FS_VAL = 10.5, 10.5, 8.5

plt.rcParams.update({
    # Liberation Sans, matching Figures 2 to 4 through fig_style, so the four
    # data figures read as one set.
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "svg.fonttype": "none",    # keeps text as text in the SVG
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def cliques(vals, cd):
    """Maximal runs of adjacent predictors the post-hoc leaves together."""
    k = len(vals)
    out = []
    for i in range(k):
        j = i
        while j + 1 < k and vals[j + 1] - vals[i] <= cd:
            j += 1
        if j > i:
            out.append((i, j))
    return [g for g in out
            if not any(h != g and h[0] <= g[0] and g[1] <= h[1] for h in out)]


def main():
    names, vals, cd = NAMES, VALS, CD
    k = len(vals)
    groups = cliques(vals, cd)
    xmin, xmax = 1, k

    fig, ax = plt.subplots(figsize=(WIDTH, HEIGHT))

    # rank axis, ticks rising from the line, rank 1 on the right
    ax.plot([xmin, xmax], [0, 0], color="k", lw=1.3)
    t = xmin
    while t <= xmax + 1e-9:
        minor = abs(t - round(t)) > 1e-9
        ax.plot([t, t], [0, 0.030 if minor else 0.052], color="k", lw=1.3)
        if not minor:
            ax.text(t, 0.066, f"{int(round(t))}", ha="center", va="bottom",
                    fontsize=FS_RANK, color="k")
        t += 0.5
    for xx in (xmin, xmax):
        ax.plot([xx, xx], [0, 0.052], color="k", lw=1.8)

    # critical difference, top left
    ybar = 0.215
    ax.plot([xmax, xmax - cd], [ybar, ybar], color="k", lw=1.3)
    for xx in (xmax, xmax - cd):
        ax.plot([xx, xx], [ybar - 0.020, ybar + 0.020], color="k", lw=1.3)
    ax.text(xmax - cd / 2, ybar + 0.026, "CD", ha="center", va="bottom",
            fontsize=FS_RANK, color="k")

    # bars joining predictors that are not separated
    y0 = -0.055
    for gi, (a, b) in enumerate(groups):
        y = y0 - 0.044 * gi
        ax.plot([vals[a] - 0.02, vals[b] + 0.02], [y, y], color="k", lw=3.4,
                solid_capstyle="butt")
    base = y0 - 0.044 * len(groups) - 0.055

    half = (k + 1) // 2
    placed = ([(i, i + 1, "R") for i in range(half)]
              + [(i, k - i, "L") for i in range(k - 1, half - 1, -1)])
    for idx, level, side in placed:
        y = base - STEP * level
        x = vals[idx]
        xe = (xmin - PAD) if side == "R" else (xmax + PAD)
        ax.plot([x, x], [0, y], color="k", lw=0.9)
        ax.plot([x, xe], [y, y], color="k", lw=0.9)
        vx = xe + 0.58 if side == "R" else xe - 0.58
        ax.text(vx, y + 0.022, f"{vals[idx]:.4f}", ha="center", va="bottom",
                fontsize=FS_VAL, color="k")
        ax.text(xe - 0.17 if side == "R" else xe + 0.17, y, names[idx],
                ha="left" if side == "R" else "right", va="center",
                fontsize=FS_NAME, color="k")

    ax.set_xlim(xmax + PAD + ARM, xmin - PAD - ARM)
    ax.set_ylim(base - STEP * max(half, k - half) - 0.075, ybar + 0.13)
    ax.axis("off")
    fig.tight_layout(pad=0.2)

    for ext, kw in (("svg", {}), ("pdf", {}), ("png", {"dpi": 600})):
        path = f"{OUT}.{ext}"
        fig.savefig(path, **kw)
        print(f"wrote {path}")

    print("\ngroups the post-hoc leaves together:")
    for a, b in groups:
        print(f"  {names[a]} .. {names[b]}")


if __name__ == "__main__":
    main()
