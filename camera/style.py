"""Shared matplotlib style for the thesis figures.

Usage:  from style import plt, C, MARK, LS, GREY, BLUES, WIDTH, save
"""
import os
import sys
import matplotlib as mpl

# Plain scripts write files only; in Jupyter keep the inline backend.
if "ipykernel" not in sys.modules:
    mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Categorical palette (light mode), always used in this order.
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARK = ["o", "s", "^", "D"]
LS = ["-", "--", "-.", ":"]
GREY = "#8a8a8a"
INK = "#222222"
# Sequential blue ramp (light -> dark) for heatmaps.
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

mpl.rcParams.update({
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.edgecolor": "#999999",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": "#555555",
    "ytick.color": "#555555",
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6,
    "lines.linewidth": 1.4,
    "lines.markersize": 4,
    "legend.frameon": False,
    "mathtext.fontset": "cm",
    "font.family": "serif",
})

WIDTH = 6.0  # inches, roughly \textwidth


def save(fig, name, outdir="figs", close=True):
    """Save fig as outdir/name.pdf and outdir/name.png."""
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, f"{name}.pdf"))
    fig.savefig(os.path.join(outdir, f"{name}.png"), dpi=200)
    if close:
        plt.close(fig)