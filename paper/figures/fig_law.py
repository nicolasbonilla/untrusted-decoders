"""fig_law.py -- (a) the check, (b) the mirror symmetry and the two areas, (c) the decoder as one more qubit: the half circle and its tangent, with computed codes of 81 columns"""
import math

import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from style import *

fig = plt.figure(figsize=(COL2, 2.62))
a = fig.add_axes((0.005, 0.03, 0.32, 0.90)); a.axis("off"); a.set(xlim=(0, 10), ylim=(0, 10)); a.grid(False)
b = fig.add_axes((0.355, 0.155, 0.27, 0.77))
c = fig.add_axes((0.705, 0.155, 0.285, 0.77))


def box(x, y, w, h, s, fc="white", ec=INK2, **k):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.35", fc=fc, ec=ec, lw=0.8))
    a.text(x + w / 2, y + h / 2, s, ha="center", va="center", linespacing=1.15, **k)


def arrow(p, q, **k):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.9, color=INK2, shrinkA=0, shrinkB=0, **k))


box(0.4, 7.5, 3.3, 1.9, "any decoder\n(not trusted)", fc="#f3f3f3")
box(0.4, 0.7, 3.3, 1.9, "odds of the\nanswers", fc="white")
a.text(2.05, 5.05, "events of\none run", ha="center", va="center", linespacing=1.1)
arrow((2.05, 5.85), (2.05, 7.4)); arrow((2.05, 4.25), (2.05, 2.7))
a.text(5.05, 8.72, "answer", ha="center", va="bottom")
arrow((3.8, 8.45), (6.3, 8.45)); arrow((3.8, 1.65), (6.3, 1.65))
box(6.4, 6.85, 3.35, 2.75, "open run\nodds $\\leq\\Gamma$:\nanswer stands", ec=ORANGE)
box(6.4, 0.4, 3.35, 2.75, "closed run\nodds $>\\Gamma$:\nlikeliest answer", ec=BLUE)
a.text(8.05, 5.0, "check", ha="center", va="center", fontweight="bold")
arrow((8.05, 5.6), (8.05, 6.75)); arrow((8.05, 4.4), (8.05, 3.25))

# b. a bell with the mirror symmetry; the width is chosen for the eye
s2, g = 6.5, 2.0
f = lambda x: np.exp(x / 2 - x * x / (2 * s2))
x = np.linspace(-7, 11, 721)
b.fill_between(x[x <= -g], 0, f(x[x <= -g]), color="#c9c9c9", lw=0)
q = (x >= -g) & (x <= 0); b.fill_between(x[q], 0, f(x[q]), color=BLUE, alpha=0.85, lw=0)
q = (x >= 0) & (x <= g); b.fill_between(x[q], 0, f(x[q]), color=ORANGE, alpha=0.85, lw=0)
b.plot(x, f(x), color=INK, lw=1.3)
b.axvline(0, color=INK2, lw=0.6)
b.set(xlim=(-6.2, 10.8), ylim=(0, 3.0), xlabel="Log odds of the right answer, $D$", yticks=[]); b.grid(False)
b.spines["left"].set_visible(False)
b.set_xticks([-g, 0, g], ["$-\\ln\\Gamma$", "0", "$\\ln\\Gamma$"])
b.text(-1.2, 1.66, "$P-B$:\nremoved by\nthe best", ha="right", va="center", linespacing=1.15)
b.plot([-1.3, -0.8], [1.3, 0.5], color=INK2, lw=0.6)
b.text(-3.0, 0.42, "$B$", ha="center", va="center")
b.text(6.3, 2.62, "$W-P$: added\nby the worst", ha="left", va="center", linespacing=1.15)
b.plot([6.15, 1.6], [2.5, 1.3], color=INK2, lw=0.6)
b.text(-0.45, 2.72, "reference\nwrong", ha="right", va="center", color=INK2, linespacing=1.1); b.text(0.45, 2.72, "reference\nright", ha="left", va="center", color=INK2, linespacing=1.1)
b.text(4.6, 0.30, "closed", ha="center", va="center", color=INK2)

# c. one more qubit: error rate of the larger code against the error rate p of the qubit; one unit of height is half a unit of width, so that the law is a half circle
G = 4.0
p0 = 1 / (1 + G)
t = np.linspace(0, math.pi, 400)
c.plot((1 - np.cos(t)) / 2, np.sin(t), color=INK, lw=1.4, zorder=3)
c.plot([0, 1], [1, 1], color=INK2, lw=0.6, zorder=1)
W, B = math.sqrt(G), 1 / math.sqrt(G)
c.plot([0, 1], [B, W], color=INK2, lw=0.9, zorder=2)
c.plot([p0, p0], [0, 2 * math.sqrt(p0 * (1 - p0))], color=INK2, lw=0.6, ls=(0, (2, 2)), zorder=1)
for r in load("processors", "one_number.json")["strips"]:
    if r["d"] == 81:
        for g, p, e, _q in r["values"]:
            if g <= 4:
                for z in (p, 1 - p):
                    c.plot([z], [e], ls="", marker="o", ms=2.6, mfc=GREEN, mec="white", mew=0.3, zorder=4)
c.plot([0], [B], marker="o", ms=5.5, mfc=BLUE, mec="white", mew=0.6, clip_on=False, zorder=6)
c.plot([1], [W], marker="o", ms=5.5, mfc=ORANGE, mec="white", mew=0.6, clip_on=False, zorder=6)
c.plot([1 / (1 + math.sqrt(G))], [1], marker="o", ms=4.4, mfc="white", mec=INK, mew=0.9, zorder=6)
c.plot([p0], [2 * math.sqrt(p0 * (1 - p0))], marker="o", ms=4.4, mfc=INK, mec="white", mew=0.5, zorder=6)
bb = c.get_position()
w_in, h_in = bb.width * fig.get_figwidth(), bb.height * fig.get_figheight()
c.set(xlim=(0, 1), ylim=(0, 2 * h_in / w_in), xlabel="Error rate $p$ of one more qubit", ylabel="Error rate / $P$"); c.grid(False)
c.set_xticks([0, p0, 1], ["0", "$1/(1+\\Gamma)$", "1"]); c.set_yticks([0, 1, 2], ["0", "1", "2"])
c.text(0.015, B + 0.09, "$B$", ha="left", va="bottom"); c.text(0.965, W + 0.02, "$W$", ha="right", va="bottom")
c.text(0.30, 1.05, "$P$", ha="right", va="bottom")
c.text(0.62, 0.50, "$2\\sqrt{p(1-p)}\\,$", ha="center", va="center")
c.text(0.60, 1.62, "$WB=P^2$", ha="right", va="center")
letter(a, "a", x=0.03, y=0.985); letter(b, "b", x=0.0); letter(c, "c", x=-0.13)
save(fig, "fig_law")
