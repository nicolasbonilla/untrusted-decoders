"""fig_noise.py -- what matching loses at any noise: (a) circuit B, against the noise, lines: the law of the sites, its share phi calibrated at zero noise; (b) both circuits, measured over the law; crosses: with the
share from the limit of zero noise at d = 11 and 13"""
import json
import sys

import numpy as np

from style import *

sys.path.insert(0, os.path.join(HERE, "..", "..", "processors"))
import noise_law as NL                                                               # noqa: E402
import trace_law as TL                                                               # noqa: E402
import trace_sites as TS                                                             # noqa: E402

L, Z = load("processors", "trace_sites.json"), NL.zero()
COUNT = {(r["code"], r["d"]): r for r in load("processors", "trace_touch.json")}
PHI = {(r["code"], r["d"]): r["phi"] - NL.LESS / r["d"] for r in load("processors", "trace_circuit.json") if NL.BASIS[r["code"]] == r["basis"]}
PHI.update({k: TL.solve(k[1], 1 / v[0]) for k, v in Z.items() if k[1] <= 9})
V = json.load(open(os.path.join(HERE, "..", "..", "results", "values.json"), encoding="utf-8"))         # the losses in the limit p -> 0 itself (values.py, near_zero)
loss = lambda c, d, p: 1 / TS.left(d, PHI[c, d], COUNT[c, d]["touch"], COUNT[c, d]["accidental"], p)      # noqa: E731
P = [(r["code"], r["p"], r["d"], r["loss"], r["se"], False) for r in L["known"] if r["code"] == "stim" or not L["found"]] + [(r["code"], r["p"], r["d"], r["loss"], r["se"], True) for r in L["found"]]
COL = {5: BLUE, 7: ORANGE, 9: GREEN, 11: PURPLE, 13: INK2, 15: INK}


def lines(ax, code):
    """loss against the noise in one circuit"""
    x = np.linspace(0, .0083, 120)
    for d, col in COL.items():
        ax.plot(100 * x, [loss(code, d, max(u, 1e-9)) for u in x], color=col, lw=1.1, zorder=2)
        for new, k in ((False, {"marker": "s", "mfc": "white", "mew": 1.0}), (True, {"marker": "o"})):
            w = [q for q in P if q[0] == code and q[2] == d and q[5] == new]
            if w:
                ax.errorbar([100 * q[1] for q in w], [q[3] for q in w], yerr=[q[4] for q in w], color=col, ms=3.8, ls="none", elinewidth=0.8, zorder=4, **k)
        k = "zero.%s.%s.d%d" % ({"ours": "A", "stim": "B"}[code], NL.BASIS[code], d)
        if k in V:
            ax.errorbar([0], [V[k]], yerr=[V[k + ".se"]], color=col, marker="o", ms=3.8, ls="none", elinewidth=0.8, zorder=4, clip_on=False)
        ax.text(.845, loss(code, d, .0083), "%s%d" % ("$d=$" if d == 15 else "", d), fontsize=7, va="center", ha="left")
    ax.set(yscale="log", xlim=(-.012, .83), ylim=(1.2, 200), xlabel="Noise (%)", ylabel="Errors of matching / best possible")
    ax.set_xticks([0, .2, .4, .6, .8], ["0", "0.2", "0.4", "0.6", "0.8"]); ax.set_yticks([2, 5, 10, 20, 50, 100], ["2", "5", "10", "20", "50", "100"]); ax.minorticks_off()


if __name__ == "__main__":
    fig = plt.figure(figsize=(COL2 * .8, 2.75))
    a = fig.add_axes((0.085, 0.14, 0.38, 0.78)); b = fig.add_axes((0.62, 0.14, 0.36, 0.78))
    lines(a, "stim")
    a.text(.81, 170, "circuit B", fontsize=7, ha="right", va="center")
    # (b) measured over counted
    for code, p, d, y, e, new in P:
        q = loss(code, d, p)
        b.errorbar([q], [y / q], yerr=[e / q], color=COL[d], marker="o" if code == "ours" else "s", mfc=COL[d] if new or code == "ours" else "white", mew=1.0, ms=3.8, elinewidth=0.8, zorder=4)
    for r in load("processors", "sites_test.json")["points"]:                      # the share phi from the limit p -> 0 itself for d = 11 and 13
        if r["way"] == "limit" and r["d"] in (11, 13):
            b.plot([r["law"]], [r["loss"] / r["law"]], color=COL[r["d"]], marker="x", ms=4.2, mew=1.0, ls="none", zorder=5)
    b.axhspan(.9, 1.1, color="#eeeeee", zorder=0, lw=0); b.axhline(1, color=INK, lw=1.0, zorder=2)
    b.plot([1.75], [1.36], marker="o", color=INK, ms=3.8, ls="none"); b.text(2.15, 1.36, "circuit A", fontsize=7, va="center")
    b.plot([1.75], [1.31], marker="s", color=INK, mfc="white", mew=1.0, ms=3.8, ls="none"); b.text(2.15, 1.31, "circuit B", fontsize=7, va="center")
    b.set(xscale="log", xlim=(1.4, 160), ylim=(.6, 1.4), xlabel="Loss by the law of the sites", ylabel="Measured / law")
    b.set_xticks([2, 5, 10, 20, 50, 100], ["2", "5", "10", "20", "50", "100"]); b.minorticks_off(); b.set_yticks([.6, .8, 1, 1.2, 1.4])
    letter(a, "(a)", x=-0.10, y=1.03); letter(b, "(b)", x=-0.13, y=1.03)
    save(fig, "fig_noise")
