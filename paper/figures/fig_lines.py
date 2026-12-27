"""fig_lines.py -- (a) what matching loses is a straight line in the distance on a logarithmic scale, and the lines of all noise rates and both circuits begin near the same distance; (b) the part of the way from matching to the
best possible decoder that the sign of the joint gap covers (processors/loss_law.py)"""
import numpy as np

from style import *

Y, W = load("processors", "loss_law.json"), load("processors", "limit_worth.json")
FROM, LATER = dict(Y["share from"]), {tuple(x) for x in Y["came later"]}
SHADE = {0.0005: "#0b3c78", 0.001: "#257de0", 0.002: "#7db4ee"}                       # one hue, the darker the lower the noise
rows = [r for r in W if r["d"] % 2 and r["d"] >= 5]
fig = plt.figure(figsize=(COL2, 2.55))
a = fig.add_axes((0.066, 0.150, 0.50, 0.770)); b = fig.add_axes((0.655, 0.150, 0.335, 0.770))

for r in Y["rows"]:
    f, x = r["matching"], np.array([r["matching"]["d0"], 16.0])
    a.plot(x, np.exp(f["kappa"] * (x - f["d0"])), color=SHADE[r["p"]], lw=1.2, ls="-" if r["code"] == "ours" else (0, (4, 2)), zorder=3)
for r in rows:
    late = (r["code"], r["p"], r["d"]) in LATER
    col, full = SHADE[r["p"]], r["code"] == "ours"
    a.errorbar([r["d"]], [r["matching"]], yerr=[r["matching.se"]], color=ORANGE if late else col, marker="o" if full else "s", ms=4.2, mfc=(ORANGE if late else col) if full else "white", mew=1.0, elinewidth=0.8, zorder=5)
q = Y["published, d = 15"]["matching"]
a.errorbar([15.12], [q[0]], yerr=[q[1]], color=INK, marker="D", ms=3.8, mfc="white", mew=0.9, elinewidth=0.8, zorder=6)
a.axhline(1, color=INK2, lw=0.8, zorder=2)
a.set(yscale="log", xlim=(1.6, 17.6), ylim=(0.85, 170), xlabel="Distance", ylabel="Errors of matching / best possible")
a.set_xticks([3, 5, 7, 9, 11, 13, 15]); a.set_yticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"]); a.minorticks_off()
for r in Y["rows"]:
    f = r["matching"]
    a.text(16.12, np.exp(f["kappa"] * (16 - f["d0"])), "%s, %g %%" % ("A" if r["code"] == "ours" else "B", 100 * r["p"]), fontsize=6.6, va="center", ha="left", color=INK,
           transform=a.transData + matplotlib.transforms.ScaledTranslation(0, {("ours", 0.0005): 1.5, ("ours", 0.001): -0.8, ("stim", 0.001): 1.5, ("ours", 0.002): -1.0, ("stim", 0.002): -1.9}[r["code"], r["p"]] / 72, fig.dpi_scale_trans))
a.annotate("all lines begin near $d=2.4$", xy=(2.62, 1.06), xytext=(6.3, 1.38), fontsize=7, ha="left", va="center", color=INK, arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.7, "shrinkA": 2, "shrinkB": 1})

for p, start in FROM.items():
    q = Y["share of J at %g" % p]
    b.plot([start - 0.6, 15.6], [q["mean"]] * 2, color=SHADE[p], lw=1.2, zorder=3)
    b.text(15.8, q["mean"], "%g %%" % (100 * p), fontsize=6.8, va="center", ha="left")
for r in rows:
    late, col, full = (r["code"], r["p"], r["d"]) in LATER, SHADE[r["p"]], r["code"] == "ours"
    x = r["d"] + {0.0005: -0.14, 0.001: 0.0, 0.002: 0.14}[r["p"]] + (0 if full else 0.07)
    b.errorbar([x], [r["share.joint"]], yerr=[r["share.joint.se"]], color=ORANGE if late else col, marker="o" if full else "s", ms=4.2, mfc=(ORANGE if late else col) if full else "white", mew=1.0, elinewidth=0.8, zorder=5)
b.set(xlim=(4.3, 17.6), ylim=(0.70, 0.81), xlabel="Distance", ylabel="Part of the way, sign of $J$")
b.set_xticks([5, 7, 9, 11, 13, 15]); b.set_yticks([0.70, 0.72, 0.74, 0.76, 0.78, 0.80])
a.plot([], [], ls="", marker="o", ms=4.2, color=SHADE[0.001], label="circuit A"); a.plot([], [], ls="", marker="s", ms=4.2, color=SHADE[0.001], mfc="white", mew=1.0, label="circuit B")
a.plot([], [], ls="", marker="D", ms=3.8, color=INK, mfc="white", mew=0.9, label="counted elsewhere (B, 0.2 %)")
if any((r["code"], r["p"], r["d"]) in LATER for r in rows):
    a.plot([], [], ls="", marker="o", ms=4.2, color=ORANGE, label="came after the lines")
a.legend(loc="upper left", borderaxespad=0.1, labelspacing=0.3, handletextpad=0.3)
letter(a, "(a)", x=-0.03, y=1.01); letter(b, "(b)", x=-0.08, y=1.01)
save(fig, "fig_lines")
