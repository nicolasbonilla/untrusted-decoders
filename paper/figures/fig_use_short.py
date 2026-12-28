"""fig_use_short.py -- what the check does to decoders that exist: (a) networks trained on data of the processor, and in simulated noise, against the distance, margin 3; (b) errors against
the margin, processor of 2024, distance 7, 13 cycles"""
from style import *

V = values()
fig = plt.figure(figsize=(4.6, 2.45))
low, high = 0.155, 0.76
n1, n2 = fig.add_axes([0.100, low, 0.125, high]), fig.add_axes([0.240, low, 0.125, high])
b = fig.add_axes([0.470, low, 0.345, high])
line = dict(textcoords="offset points", ha="left", va="center", linespacing=1.05, annotation_clip=False)
GREY = dict(color="#a6a6a6", lw=3.2, zorder=1)
worst = dict(color=INK, marker="^", ms=5, mec="white", mew=0.6, lw=1.2)
# (a) networks: errors over those of the reference, alone (open) and behind the check (filled)
for ax, D, key in ((n1, [3, 5, 7], "net.2024.own.d%d."), (n2, [5, 7, 9], "net.sim.0.003.d%d.c50.")):
    ax.axhline(1, **GREY)
    for w, kw in (("alone/ref", dict(mfc="white", mec=PURPLE, mew=1.1, lw=1.2, ls=":")), ("behind/ref", dict(mfc=PURPLE, mec="white", mew=0.6, lw=1.4, ls="-"))):
        ax.errorbar(D, [V[key % d + w] for d in D], yerr=[V[key % d + w + ".pm"] / 1.96 for d in D], color=PURPLE, marker="o", ms=4.6, elinewidth=0.7, **kw)
    ax.set(yscale="log", ylim=(0.78, 2.5), xlim=(D[0] - .7, D[-1] + .7)); ax.set_xticks(D); ax.minorticks_off()
    ax.set_yticks([.8, 1, 1.5, 2], ["0.8", "1", "1.5", "2"] if ax is n1 else [""] * 4)
n1.set_ylabel("Errors (reference = 1)", labelpad=1); fig.text(0.2325, 0.0175, "Code distance $d$", ha="center", va="bottom")
n1.text(5, 2.46, "processor", ha="center", va="top", fontsize=7); n2.text(7, 2.46, "simulated", ha="center", va="top", fontsize=7)
n2.text(6.2, 1.75, "alone", ha="center", va="center"); n2.text(7.1, .93, "checked", ha="center", va="top")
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
b.set(yscale="log", xlim=(-0.2, 7.5), ylim=(0.055, 16), xlabel="Margin $g$", ylabel="")
b.set_xticks([0, 1, 2, 3, 4, 5, 6, 7.1], ["0", "1", "2", "3", "4", "5", "6", "$\\infty$"]); b.set_yticks([0.1, 0.2, 0.5, 1, 2, 5, 10], ["0.1", "0.2", "0.5", "1", "2", "5", "10"]); b.minorticks_off()
b.annotate("worst decoder", xy=(0.1, 8.2), xytext=(0, 0), **line)
b.annotate("all-knowing", xy=(3.3, 0.40), xytext=(0, 0), **line)
b.annotate("network, input\nincomplete", xy=(7.1, R["decoders"]["broken_fast"]["alone"] / r), xytext=(8, 0), **line)
b.annotate("released\nnetwork", xy=(7.1, R["decoders"]["released"]["alone"] / R["decoders"]["released"]["reference"]), xytext=(8, 5), **line)
b.annotate("best\npublished", xy=(7.1, R["decoders"]["harmony_rl"]["alone"] / r), xytext=(8, -7), **line)
letter(n1, "(a)", x=-0.45); letter(b, "(b)", x=-0.12)
save(fig, "fig_use_short")
