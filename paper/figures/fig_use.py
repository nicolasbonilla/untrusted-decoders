"""fig_use.py -- what the check does to decoders that exist: (a) networks trained on data of the processor, and in simulated noise, against the distance, margin 3; processor of 2024:
(b) errors against the margin, distance 7, 13 cycles; (c) error per cycle against the distance, 13 cycles, margin 3; (d) long runs, distance 7, margin 3, a decoder that is broken: check of
the final answer, of the running answer and of the places"""
from style import *

V = values()
fig = plt.figure(figsize=(COL2, 2.45))
low, high = 0.155, 0.76
n1, n2 = fig.add_axes([0.056, low, 0.066, high]), fig.add_axes([0.132, low, 0.066, high])
b, a, c = fig.add_axes([0.262, low, 0.172, high]), fig.add_axes([0.588, low, 0.110, high]), fig.add_axes([0.822, low, 0.098, high])
line = dict(textcoords="offset points", ha="left", va="center", linespacing=1.05, annotation_clip=False)
GREY = dict(color="#a6a6a6", lw=3.2, zorder=1)
worst = dict(color=INK, marker="^", ms=5, mec="white", mew=0.6, lw=1.2)
alone = dict(color=ORANGE, marker="o", ms=5, mfc="white", mec=ORANGE, mew=1.1, lw=1.2, ls=":")
held = dict(color=ORANGE, marker="o", ms=5, mec="white", mew=0.6)
# (a) networks: errors over those of the reference, alone (open) and behind the check (filled)
for ax, D, key in ((n1, [3, 5, 7], "net.2024.own.d%d."), (n2, [5, 7, 9], "net.sim.0.003.d%d.c50.")):
    ax.axhline(1, **GREY)
    for w, kw in (("alone/ref", dict(mfc="white", mec=PURPLE, mew=1.1, lw=1.2, ls=":")), ("behind/ref", dict(mfc=PURPLE, mec="white", mew=0.6, lw=1.4, ls="-"))):
        ax.errorbar(D, [V[key % d + w] for d in D], yerr=[V[key % d + w + ".pm"] / 1.96 for d in D], color=PURPLE, marker="o", ms=4.6, elinewidth=0.7, **kw)
    ax.set(yscale="log", ylim=(0.78, 2.5), xlim=(D[0] - .7, D[-1] + .7)); ax.set_xticks(D); ax.minorticks_off()
    ax.set_yticks([.8, 1, 1.5, 2], ["0.8", "1", "1.5", "2"] if ax is n1 else [""] * 4)
n1.set_ylabel("Errors (reference = 1)", labelpad=1); fig.text(0.127, 0.0175, "Code distance $d$", ha="center", va="bottom")
n1.text(5, 2.46, "processor", ha="center", va="top", fontsize=7); n2.text(7, 2.46, "simulated", ha="center", va="top", fontsize=7)
n2.text(6.2, 1.75, "alone", ha="center", va="center"); n2.text(7.1, .93, "checked", ha="center", va="top")
# (c)
D = [3, 5, 7]
y = lambda w: [100 * V["open.d%d.c13.%s.cycle" % (d, w)] for d in D]
a.plot(D, y("worst"), **worst)
a.plot(D, y("broken_fast"), **alone)
a.plot(D, y("broken_fast.g3"), **held)
a.plot(D, y("ref"), **GREY)
a.plot(D, y("harmony_rl"), color=BLUE, marker="s", ms=5.2, mfc="white", mec=BLUE, mew=1.1, lw=1.0, ls=":")
a.plot(D, y("harmony_rl.g3"), color=BLUE, marker="s", ms=3.1, mec="none", lw=0)
a.set(yscale="log", xlim=(2.6, 7.2), ylim=(0.11, 4.2), xlabel="Code distance $d$", ylabel="Error per cycle (%)")
a.set_xticks(D); a.set_yticks([0.2, 0.5, 1, 2, 4], ["0.2", "0.5", "1", "2", "4"]); a.minorticks_off()
for w, s, dy in (("broken_fast", "alone", 0), ("worst", "worst", 2), ("broken_fast.g3", "checked", 2), ("ref", "reference", 3), ("harmony_rl", "best", -4)):
    a.annotate(s, xy=(7, y(w)[2]), xytext=(7, dy), **line)
# (b)
R = load("processors", "open_shots.json")["fine"]["willow|7|13|"]
G = sorted(R["worst"], key=float)
x = [0] + [float(g) for g in G]
r = R["reference"]
b.axhline(1, **GREY)
b.axvline(3, color=INK2, lw=0.7, ls=(0, (4, 3)), zorder=1)
b.plot(x, [1] + [R["worst"][g] / r for g in G], **worst)
b.plot(x, [1] + [R["best"][g] / r for g in G], color=INK, marker="v", ms=5, mec="white", mew=0.6, lw=1.2)
for k, col, mk, s in (("broken_fast", ORANGE, "o", 5), ("released", GREEN, "D", 4.2), ("harmony_rl", BLUE, "s", 4.4)):
    q = R["decoders"][k]
    e = q["reference"]
    b.plot(x, [1] + [q["check"][g]["errors"] / e for g in G], color=col, marker=mk, ms=s, mec="white", mew=0.6)
    b.plot([7.1], [q["alone"] / e], color=col, marker=mk, ms=s, mfc="white", mec=col, mew=1.1, lw=0, clip_on=False)
    print(k, [round(q["check"][g]["errors"] / e, 3) for g in G], "alone", round(q["alone"] / e, 3))
b.set(yscale="log", xlim=(-0.2, 7.5), ylim=(0.055, 16), xlabel="Margin $g$", ylabel="")
b.set_xticks([0, 1, 2, 3, 4, 5, 6, 7.1], ["0", "1", "2", "3", "4", "5", "6", "$\\infty$"]); b.set_yticks([0.1, 0.2, 0.5, 1, 2, 5, 10], ["0.1", "0.2", "0.5", "1", "2", "5", "10"]); b.minorticks_off()
b.annotate("worst decoder", xy=(0.1, 8.2), xytext=(0, 0), **line)
b.annotate("all-knowing", xy=(3.3, 0.40), xytext=(0, 0), **line)
b.annotate("network, input\nincomplete", xy=(7.1, R["decoders"]["broken_fast"]["alone"] / r), xytext=(8, 0), **line)
b.annotate("released\nnetwork", xy=(7.1, R["decoders"]["released"]["alone"] / R["decoders"]["released"]["reference"]), xytext=(8, 5), **line)
b.annotate("best\npublished", xy=(7.1, R["decoders"]["harmony_rl"]["alone"] / r), xytext=(8, -7), **line)
# (c)
P = load("processors", "places_margin.json")["cells"]
C = sorted((q for q in P.values() if q["d"] == 7), key=lambda q: q["cycles"])
x = [q["cycles"] for q in C]
q = lambda k: [z[k] / z["reference"] for z in C]
c.axhline(1, **GREY)
c.plot(x, q("worst|3"), **worst)
c.plot(x, q("other"), **alone)
c.plot(x, q("other|one bit|3"), color=ORANGE, marker="D", ms=4, mfc="white", mec=ORANGE, mew=1.1, lw=1.2, ls=(0, (4, 2)))
c.plot(x, [V["ans.d7.c%d.other.run" % n] for n in x], color=ORANGE, marker="s", ms=3.6, mfc="white", mec=ORANGE, mew=1.0, lw=1.0, ls="-.")
c.plot(x, q("other|place|3"), **held)
c.set(xscale="log", yscale="log", xlim=(8.5, 300), ylim=(0.85, 14), xlabel="Cycles", ylabel="")
c.set_xticks([10, 30, 100, 250], ["10", "30", "100", ""]); c.set_yticks([1, 2, 5, 10], ["1", "2", "5", "10"]); c.minorticks_off()
c.annotate("alone", xy=(33, 7.2), xytext=(3, 6), **line)
c.annotate("worst", xy=(250, q("worst|3")[-1]), xytext=(6, 2), **line)
c.annotate("final", xy=(250, q("other|one bit|3")[-1]), xytext=(6, 6), **line)
c.annotate("running", xy=(250, V["ans.d7.c250.other.run"]), xytext=(6, -1), **line)
c.annotate("places", xy=(250, q("other|place|3")[-1]), xytext=(6, -3), **line)
for ax, s, x in ((n1, "a", -0.35), (b, "b", -0.10), (a, "c", -0.2), (c, "d", -0.12)):
    letter(ax, s, x=x)
save(fig, "fig_use")
