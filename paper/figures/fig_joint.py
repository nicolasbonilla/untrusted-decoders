"""fig_joint.py -- joint measurements of two logical qubits: (a) the two patches and the column between them; (b) the detectors of the Z checks, columns against time, with the sides (Supplemental Material)"""
import sys

from matplotlib.patches import Rectangle, Wedge

from style import *

sys.path.insert(0, os.path.join(HERE, "..", "..", "runs"))
from joint_measurement import plaquettes  # noqa: E402

D = 5
BEFORE, OUTER = ORANGE, BLUE
fig = plt.figure(figsize=(COL2, 2.9))
a = fig.add_axes((0.015, 0.05, 0.40, 0.84))
b = fig.add_axes((0.500, 0.135, 0.495, 0.805))

# a. the patches from above.  Z checks filled; those at the seam exist only while the patches are joined
apart = {**plaquettes(0, D, D), **plaquettes(D + 1, 2 * D + 1, D)}
joined = plaquettes(0, 2 * D + 1, D)
qubits = [(x, y) for x in range(2 * D + 1) for y in range(D)]


def shape(i, j, x0, x1):
    """the plaquette between the qubits around (i, j); at a side of the patch a half circle"""
    if j in (0, D):
        return Wedge((i, j), 0.5, 180 if j == 0 else 0, 360 if j == 0 else 180)
    if i in (x0, x1):
        return Wedge((i, j), 0.5, 90 if i == x0 else -90, 270 if i == x0 else 90)
    return Rectangle((i - .5, j - .5), 1, 1)


for (i, j), kind in sorted(apart.items()):
    x0, x1 = (0, D) if i <= D else (D + 1, 2 * D + 1)
    y = 0.5 if j == 0 else D - 0.5 if j == D else j                             # half circles sit on the outer row of qubits
    x = x0 + 0.5 if i == x0 else x1 - 0.5 if i == x1 else i
    s = shape(i, j, x0, x1)
    if isinstance(s, Wedge):
        s = Wedge((x, y), 0.5, s.theta1, s.theta2)
    s.set(facecolor="#dcdcdc" if kind == 0 else "white", edgecolor="#b9b9b9", lw=0.5)
    a.add_patch(s)
for (i, j), kind in sorted(joined.items()):
    if kind == 0 and i in (D, D + 1):
        y = 0.5 if j == 0 else D - 0.5 if j == D else j
        s = Rectangle((i - .5, j - .5), 1, 1) if 0 < j < D else Wedge((i, y), 0.5, 180 if j == 0 else 0, 360 if j == 0 else 180)
        s.set(facecolor="#fbd3b9", edgecolor=BEFORE, lw=0.8, zorder=3)
        a.add_patch(s)
for x, y in qubits:
    seam = x == D
    a.plot(x + .5, y + .5, "o", ms=3.0, mfc="white" if seam else INK, mec=BEFORE if seam else "none", mew=0.9, zorder=5)
for x in (0.02, 2 * D + 0.98):
    a.plot([x, x], [0.35, D - 0.35], color=OUTER, lw=2.4, zorder=6, solid_capstyle="butt")
a.text(D / 2, D + 0.72, "patch 1", ha="center", va="bottom"); a.text(D + 1 + D / 2, D + 0.72, "patch 2", ha="center", va="bottom")
a.text(D + .5, -0.62, "empty column", ha="center", va="top", color=INK)
a.set(xlim=(-0.45, 2 * D + 1.45), ylim=(-1.15, D + 1.25), aspect="equal"); a.axis("off")

# b. columns against rounds, two joinings; the detectors at height t compare round t + 1 with the one before it
PHASES, END = ((5, 8), (12, 15)), 18                                                    # joint rounds, counted from 1
COLOR = ((ORANGE, "#fdeee4"), (GREEN, "#e0f6f1"), (PURPLE, "#f1e4f6"))                   # the three pieces of the seam: line and field
there = lambda x, t: x not in (D, D + 1) or any(p <= t <= q - 1 for p, q in PHASES)      # noqa: E731
for x in range(1, 2 * D + 1):
    for t in range(END + 1):
        b.plot(x, t, "o", ms=2.2 if there(x, t) else 1.9, mfc=INK2 if there(x, t) else "none", mec="none" if there(x, t) else "#bdbdbd", mew=0.5, zorder=3)
lo, hi = -0.7, END + 0.7
left, right = D - .5, D + 1.5
cuts = [lo] + [z for p, q in PHASES for z in (p - .5, q - .5)] + [hi]                     # a piece ends with the first round of a joining and begins again after its last one
for k, (line, field) in enumerate(COLOR):
    y0, y1 = cuts[2 * k], cuts[2 * k + 1]
    b.add_patch(Rectangle((left, y0), right - left, y1 - y0, facecolor=field, edgecolor="none", zorder=1.5))
    b.plot([left, left], [y0, y1], color=line, lw=2.0, zorder=2, solid_capstyle="projecting"); b.plot([right, right], [y0, y1], color=line, lw=2.0, zorder=2, solid_capstyle="projecting")
    for y in (y0, y1):
        if y not in (lo, hi):
            b.plot([left, right], [y, y], color=line, lw=2.0, zorder=2)
    b.text(D + .5, (y0 + y1) / 2, "piece %d" % (k + 1), ha="center", va="center", fontsize=7, bbox=dict(fc=field, ec="none", pad=0.6), zorder=6)
for x in (0.4, 2 * D + 0.6):
    b.plot([x, x], [lo, hi], color=OUTER, lw=2.0, zorder=2, solid_capstyle="butt")
for k, (p, q) in enumerate(PHASES):
    for y in (p - 1.5, q - .5):
        b.plot([0.4, 2 * D + 0.6], [y, y], color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    b.annotate("", (2 * D + 1.0, p - 1.5), (2 * D + 1.0, q - .5), arrowprops=dict(arrowstyle="<->", lw=0.6, color=INK2, shrinkA=0, shrinkB=0, mutation_scale=6))
    b.text(2 * D + 1.25, (p + q) / 2 - 1, "joined", ha="left", va="center")


def path(points, colour=INK):
    b.plot([p[0] for p in points], [p[1] for p in points], color=colour, lw=1.3, zorder=4)


p, q = PHASES[0]
path([(0.4, 1), (1, 1), (2, 2), (3, 2), (4, 1), (left, 1)])
path([(D, p - .5), (D, p), (D + 1, p + 1), (D + 1, p + 2), (D, q - 1), (D, q - .5)])
path([(right, 9), (D + 2, 9), (D + 3, 10), (D + 4, 9), (2 * D, 9), (2 * D + .6, 9)])
for x, t, n in ((2.5, 2.85, "1"), (D + 1.42, p + 1.5, "2"), (D + 3.52, 10.75, "3")):
    b.text(x, t, n, ha="center", va="center", fontsize=7.5, fontweight="bold", zorder=6)
b.text(0.05, END - 1.4, "left", ha="right", va="center", rotation=90); b.text(2 * D + 0.95, END - 1.4, "right", ha="left", va="center", rotation=90)
b.set(xlim=(-0.55, 2 * D + 2.6), ylim=(lo - .1, hi + .1), xlabel="Column", ylabel="Round")
b.set_xticks([1, D, D + 1, 2 * D], ["1", "$d$", "$d+1$", "$2d$"])
b.set_yticks([0, 4, 9, 14], ["1", "5", "10", "15"])
b.grid(False); b.spines["left"].set_visible(False); b.spines["bottom"].set_visible(False); b.tick_params(length=0)
letter(a, "a", x=0.03, y=0.96); letter(b, "b", x=-0.045, y=0.985)
save(fig, "fig_joint")
