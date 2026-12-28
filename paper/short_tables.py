"""short_tables.py -- the tables of the paper that are a part of a table of its extended version: columns and lines that the paper does not need are left out (run make_tables.py first)

    python paper/short_tables.py        reads tables/NAME.tex, writes tables/NAME_short.tex
"""
import io
import os

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables")


def rd(name):
    return io.open(os.path.join(HERE, name + ".tex"), encoding="utf-8").read().split("\n")


def write(name, lines):
    io.open(os.path.join(HERE, name + "_short.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(lines))


def fewer(name, drop, caption, heads):
    """a table without the columns in drop; caption: pairs (old, new) for the caption; heads: lines that are given as a whole, found by a part of the old one"""
    out = []
    for l in rd(name):
        if r"\caption" in l:
            for old, new in caption:
                assert l.count(old) == 1, (name, old)
                l = l.replace(old, new)
        elif any(k in l for k in heads):
            l = next(v for k, v in heads.items() if k in l)
        elif l.count("&") >= max(drop):
            c = l.rstrip().removesuffix(r"\\").split("&")
            l = "&".join(x for i, x in enumerate(c) if i not in drop).rstrip() + r" \\"
        out.append(l)
    write(name, out)


def between(line, a, b):
    """what stands from a up to b"""
    i = line.index(a)
    return line[i:line.index(b, i)]


top = r" noise & & & & error & \multicolumn{2}{c}{$g=3$} & \multicolumn{3}{c}{$\sqrt{WB}/P$, $g=$} & & &  \\"
fewer("drawn", (5,), [(r" ``Ladder'': $P$ over the value of Table~\ref{stab:ladder}, which another method gave.", "")],
      {r"\begin{tabular}": r"\begin{tabular}{rrrlrlllllrrr}", r"\multicolumn{2}{c}{$g=3$}": top})
fewer("drawnb", (5,), [], {r"\begin{tabular}": r"\begin{tabular}{rrrlrlllllrr}", r"\multicolumn{2}{c}{$g=3$}": top.replace("& & &  ", "& &  ")})
fewer("whole", (7, 8, 9, 10), [(r" $P_+$ over Eq.~(\ref{M-eq:probit}): what one more bit with the error rate $p$ is worth, measured, divided by the closed form that knows only $P$.", "")],
      {r"\begin{tabular}": r"\begin{tabular}{lrrllllllll}", r"\multicolumn{4}{c}{$P_+$": r"circuit & noise & $d$ & $P$ & $a$ & \multicolumn{2}{c}{$\sqrt{WB}/P$, $g=$} & \multicolumn{4}{c}{$y/\sqrt x$, $g=$} \\"})
fewer("spoiled", (10, 11, 12), [(r"sampled near the tie as in Table~\ref{stab:ladder}", r"sampled near the tie"), (r" $P_+$ is divided by the half circle.", "")],
      {r"\begin{tabular}": r"\begin{tabular}{rrrlllllll}", r"\multicolumn{2}{c}{odds 4}": r" & noise & & & & & \multicolumn{2}{c}{odds 4} & \multicolumn{2}{c}{odds 9} \\"})
caption = next(l for l in rd("limit") if r"\caption" in l)
fewer("limit", (10, 11, 12, 13), [(between(caption, r" $x$: noise, over the noise", r" Circuit A with $d$ rounds in basis"), "")],
      {r"\begin{tabular}": r"\begin{tabular}{lrrrrlrlll}", r"errors over $P_{\rm best}$": r" & noise & & & & \multicolumn{2}{c}{$P_{\rm best}$} & \multicolumn{3}{c}{errors over $P_{\rm best}$} \\"})
write("qubits", rd("qubits"))

# statements that only the extended version makes
only = ("thm:exponents", "eq:unavoidable", "ssec:published", "eq:refusal", "at most one error at a place", "prop:places", "the same for any code and anything")
out = []
for l in rd("proofs"):
    if r"\caption" in l:
        l = l[:l.index(r"\emph{Not} covered:")] + (
            r"\emph{Not} covered: the limits in Proposition~\ref{prop:root}, Theorems~\ref{M-thm:row} and~\ref{M-thm:two}(ii), Lemma~\ref{lem:more}, Lemma~\ref{lem:pieces} for ways $R'$ of more than one mechanism, "
            r"Theorems~\ref{thm:joint}, \ref{thm:grid} and~\ref{thm:long}, the graph of a definite code, the numbers of the certificates (checked by a program of its own), and the step from the list of kinds of "
            r"surroundings to codes of every size.}")
    elif any(w in l for w in only):
        continue
    out.append(l)
write("proofs", out)
