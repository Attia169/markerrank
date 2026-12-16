"""Shared figure style for the DeepFusionCDR evaluation paper.

Every figure imports this so the set is one system rather than four drawings.

IEEE geometry
-------------
Single column is 3.5 in (88.9 mm), double column 7.16 in (181 mm). Figure 1
was drawn at 7.09 in, which is the same full text width, so the set matches.
Line art is saved at 600 dpi and also as PDF, which is what IEEE prefers,
since vector art does not degrade at any reduction.

Type
----
Liberation Sans, metrically compatible with Arial, which is the sans-serif
IEEE asks for in figures. Sizes are set for final print size, not for
reduction: 7 pt ticks, 8 pt axis labels, 8 pt bold panel letters. Nothing in
any figure falls below 6 pt.

Palette
-------
Taken from Figure 1 so the four figures read as one set. Every encoding is
also carried by marker shape or line style, so the figures survive greyscale
printing and the common forms of colour blindness.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ output
# Figures are written to cdr_paper/figures, not beside the scripts. Override
# with the CDR_FIGDIR environment variable if the tree moves.
FIGDIR = os.environ.get("CDR_FIGDIR") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")


def outpath(stem):
    """Rebase a stem onto FIGDIR, creating the folder if it is not there."""
    os.makedirs(FIGDIR, exist_ok=True)
    return os.path.join(FIGDIR, os.path.basename(stem))

# ---------------------------------------------------------------- geometry
COL1 = 3.50          # single column, inches
COL2 = 7.09          # double column, matching Figure 1
DPI = 600

# ------------------------------------------------------------------ palette
INK = "#1a1a1a"
GREY = "#4a4a4a"
SOFT = "#7a7a7a"
RULE = "#c4c4c4"
SURF = "#ffffff"

NAVY = "#3d4f63"
CRIMSON = "#9c3141"
BLUE = "#4a6fa5"
RUST = "#a33b3b"
TEAL = "#2e8bbf"

# the implemented model is always crimson and always heaviest; everything
# else is drawn in the cool range so it recedes
MODEL_COLOUR = {
    "DeepFusionCDR": CRIMSON,
    "DeepTTA": NAVY,
    "GraphCDR": BLUE,
    "MLP": TEAL,
    "SVM": SOFT,
}
MODEL_MARKER = {
    "DeepFusionCDR": "o",
    "DeepTTA": "s",
    "GraphCDR": "^",
    "MLP": "D",
    "SVM": "v",
}


def apply():
    """Set the rcParams. Call once at the top of a figure script."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
        "font.size": 7,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.edgecolor": GREY,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "axes.grid": False,
        "legend.frameon": False,
        "figure.facecolor": SURF,
        "axes.facecolor": SURF,
        "savefig.facecolor": SURF,
        "pdf.fonttype": 42,     # embed as TrueType, not Type 3
        "ps.fonttype": 42,
    })


def despine(ax, keep=("left", "bottom")):
    """Remove the box. IEEE figures are cleaner without a full frame."""
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(side in keep)


def panel_letter(ax, letter, x=-0.14, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8,
            fontweight="bold", va="bottom", ha="left", color=INK)


def save(fig, stem):
    """PDF for submission, SVG for vector source, PNG at 600 dpi for drafts."""
    stem = outpath(stem)
    fig.savefig(stem + ".pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(stem + ".svg", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(stem + ".png", dpi=DPI, bbox_inches="tight", pad_inches=0.02)
    print("written", stem + ".pdf, .svg and .png")


# ------------------------------------------------- denser panel furniture
# Figure 1 draws each panel as a tinted rounded box with a numbered disc.
# These helpers carry that idiom into the data figures so the set matches.

T_GREY = "#f0f0f0"
T_BLUE = "#dde5ee"
T_PINK = "#f9ebeb"


def panel_box(ax, tint=T_GREY):
    """Tint the plotting area and drop the frame, as Figure 1's panels do."""
    ax.set_facecolor(tint)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def gridlines(ax, axis="y", color="#ffffff", lw=0.8):
    """White rules on the tint, which read as separators rather than a grid."""
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=color, lw=lw, zorder=0)


def disc(ax, label, x=0.012, y=1.085, size=8.2, face=INK):
    """Figure 1's numbered disc, carrying a letter instead of a number."""
    ax.text(x, y, label, transform=ax.transAxes, fontsize=size,
            fontweight="bold", va="center", ha="center", color="#ffffff",
            bbox=dict(boxstyle="circle,pad=0.34", fc=face, ec="none"))


def barlabel(ax, x, h, text, color=INK, dy=2.5, size=6.3):
    ax.annotate(text, (x, h), xytext=(0, dy), textcoords="offset points",
                ha="center", va="bottom", fontsize=size, color=color)
