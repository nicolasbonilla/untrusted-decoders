"""style.py -- one look for all the figures of the paper: colours follow the way a network is used, never the rank."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
MATCH = "#5b5b5b"                     # matching alone: the reference, neutral
COMMIT, ADVICE, CHECK, OTHER = "#eb6834", "#2a78d6", "#1baf7a", "#7a1fa2"      # told apart in every pair, also with colour-blind vision (validated)
CHECK2 = "#0b6b49"                    # the same check without a margin
COL1, COL2 = 3.375, 7.0               # widths of one and two columns in inches

plt.rcParams.update({
    "font.family": "Arial", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "lines.linewidth": 1.4, "lines.markersize": 4.5, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "legend.frameon": False, "legend.handlelength": 1.6, "pdf.fonttype": 42, "savefig.dpi": 300,
})


def values():
    return json.load(open(os.path.join(HERE, "..", "..", "results", "values.json"), encoding="utf-8"))


def load(*p):
    return json.load(open(os.path.join(HERE, "..", "..", *p), encoding="utf-8"))


def equation(label, otherwise):
    """the number of an equation of the main text, from the last time that it was built"""
    import re
    for name in ("main_new.aux", "main.aux"):
        p = os.path.join(HERE, "..", name)
        if os.path.exists(p):
            m = re.search(r"\\newlabel\{%s\}\{\{(\w+)\}" % re.escape(label), open(p, encoding="utf-8", errors="replace").read())
            if m:
                return m.group(1)
    return otherwise


BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"       # the first three slots of the reference palette: told apart in every pair (validated)
PURPLE = "#7a1fa2"                    # fourth slot: told apart from the other three in every pair (validated)
DEV = {"Google 2024": (BLUE, "o"), "color code": (PURPLE, "v"), "Google 2022": (ORANGE, "s"), "IBM": (GREEN, "^"), "simulation": (MATCH, "D")}
NAME = {"Google 2024": "2024, surface code", "color code": "2024, color code", "Google 2022": "2022, surface code", "IBM": "other maker", "simulation": "simulation"}


def letter(ax, s, x=-0.02, y=1.03):
    ax.text(x, y, s, transform=ax.transAxes, fontweight="bold", fontsize=8.5, ha="right", va="bottom")


def save(fig, name):
    fig.savefig(os.path.join(HERE, name + ".pdf"))
    fig.savefig(os.path.join(HERE, name + ".png"), dpi=220)
    print(name)
