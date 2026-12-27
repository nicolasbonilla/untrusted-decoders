"""fig_critical.py -- (a) the check, (b) the law of the signed gap from its typical values to the far tail: critical runs, W, P and B, (c) questions that a test needs, with and without the check"""
import math
import os

import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from style import *

G = 3.0
fig = plt.figure(figsize=(COL2, 2.75))
a = fig.add_axes((0.004, 0.04, 0.27, 0.88)); a.axis("off"); a.set(xlim=(0, 10), ylim=(0, 10)); a.grid(False)
b = fig.add_axes((0.345, 0.145, 0.335, 0.775))
c = fig.add_axes((0.765, 0.145, 0.228, 0.775))


# a. the check
def box(x, y, w, h, s, fc="white", ec=INK2, **k):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.35", fc=fc, ec=ec, lw=0.8))
    a.text(x + w / 2, y + h / 2, s, ha="center", va="center", linespacing=1.15, **k)


def arrow(p, q):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.9, color=INK2, shrinkA=0, shrinkB=0))


box(0.2, 7.5, 3.7, 1.9, "any decoder\n(not trusted)", fc="#f3f3f3")
box(0.2, 0.5, 3.7, 2.1, "best expla-\nnation with\neither answer")
a.text(2.05, 5.05, "events of\none run", ha="center", va="center", linespacing=1.1)
arrow((2.05, 5.85), (2.05, 7.4)); arrow((2.05, 4.25), (2.05, 2.7))
a.text(5.05, 8.65, "answer", ha="center", va="bottom", fontsize=7); a.text(5.05, 1.75, "gap $|D|$", ha="center", va="bottom", fontsize=7)
arrow((4.0, 8.45), (6.05, 8.45)); arrow((4.0, 1.55), (6.05, 1.55))
box(6.15, 6.85, 3.75, 2.75, "$|D|\\leq g$, open:\nthe answer\nstands", ec=ORANGE)
box(6.15, 0.35, 3.75, 2.75, "$|D|>g$, closed:\nthe better\none is given", ec=BLUE)
a.text(8.0, 5.0, "check", ha="center", va="center", fontweight="bold")
arrow((8.0, 5.6), (8.0, 6.75)); arrow((8.0, 4.4), (8.0, 3.2))

# b. the law of D, noise 0.1 %, circuit A
L10 = math.log(10)
curves = {r["d"]: r for r in load("processors", "law_curves.json") if r["code"] == "ours" and r["p"] == 0.001}
x0, x1, y0 = -8.0, 27.0, -14.0
b.axvspan(-G, G, color=ORANGE, alpha=0.13, lw=0)
b.axvspan(x0, -G, color="#bdbdbd", alpha=0.35, lw=0)
for d in (5, 9, 13, 17, 21):
    r = curves[d]
    t, F = np.array(r["t"]), np.array([v if v is not None else np.nan for v in r["lnF"]]) / L10
    k = (t >= x0) & (t <= min(x1, r["top"]))
    b.plot(t[k], F[k], color=INK, lw=1.2, zorder=3)
    at = lambda q: float(np.interp(q, t, F))
    for q, col in ((G, ORANGE), (0.0, INK), (-G, BLUE)):
        b.plot([q], [at(q)], "o", ms=3.6, color=col, mec="white", mew=0.5, zorder=4)
    if d < 21:
        s = 17.5 if d > 5 else 14.5
        b.text(s, at(s) - 0.35, "$d=%d$" % d if d == 5 else "%d" % d, ha="left", va="top", fontsize=7)
    else:
        b.text(17.5, at(17.5) - 0.35, "%d" % d, ha="left", va="top", fontsize=7)
top = curves[5]
f5 = lambda q: float(np.interp(q, np.array(top["t"]), np.array(top["lnF"], dtype=float) / L10))
b.text(G - 0.1, f5(G) + 0.35, "$W$", ha="center", va="bottom", color=ORANGE, fontweight="bold")
b.text(0.1, f5(0) + 0.35, "$P$", ha="center", va="bottom", fontweight="bold")
b.text(-G - 0.4, f5(-G) + 0.15, "$B$", ha="right", va="bottom", color=BLUE, fontweight="bold")
b.text(0, y0 + 0.35, "open", ha="center", va="bottom", color=INK2); b.text((x0 - G) / 2, y0 + 0.35, "out of\nreach", ha="center", va="bottom", color=INK2, linespacing=1.05)
b.annotate("", xy=(x0, 0.35), xytext=(G, 0.35), arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.7, shrinkA=0, shrinkB=0), annotation_clip=False)
b.text((x0 + G) / 2, 0.5, "critical", ha="center", va="bottom", color=INK2)
b.set(xlim=(x0, x1), ylim=(y0, 0), xlabel="Signed gap $t$", ylabel="Probability that $D\\leq t$")
b.set_yticks(range(-14, 1, 2), ["$10^{%d}$" % k if k else "1" for k in range(-14, 1, 2)])
b.set_xticks([-3, 0, 3, 10, 20], ["$-g$", "0", "$g$", "10", "20"])

# c. questions that a test needs
path = os.path.join(HERE, "..", "..", "processors", "draw_read.json")
e = np.array([1e-2, 1e-16])
c.fill_between(e, [1e1, 1e1], 1 / e, color="#bdbdbd", alpha=0.35, lw=0)
c.plot(e, 1 / e, color=INK, lw=1.2)
if os.path.exists(path):
    R = [r for r in json.load(open(path, encoding="utf-8"))["points"] if r["code"] == "ours" and r["d"] >= 7]
    q = [(r["P"], r["kept at 3"]) for r in R]
    if q:
        c.plot(*zip(*sorted(q)), "o", color=ORANGE, ms=4, mec="white", mew=0.5, zorder=4)
c.set(xscale="log", yscale="log", xlim=(1e-2, 1e-16), ylim=(1e2, 1e17), xlabel="Error rate to be shown", ylabel="Questions to the decoder")
c.set_xticks([1e-3, 1e-7, 1e-11, 1e-15]); c.set_yticks([1e4, 1e8, 1e12, 1e16]); c.minorticks_off()
c.text(2e-10, 3e13, "without a check\n(Theorem 1)", ha="right", va="center", fontsize=7, linespacing=1.1)
c.text(2e-13, 3e8, "impossible\nwithout\na check", ha="center", va="center", fontsize=7, linespacing=1.1, color=INK2)
c.plot([1e-2, 1e-16], [1e4, 1e4], color=ORANGE, lw=1.2)
c.text(4e-16, 4.5e3, "behind the check", ha="right", va="top", fontsize=7, color=INK)
for ax, s in ((b, "(b)"), (c, "(c)")):
    letter(ax, s, x=-0.03, y=1.02)
a.text(0.0, 9.95, "(a)", fontweight="bold", fontsize=8.5, ha="left", va="bottom")
save(fig, "fig_critical")
