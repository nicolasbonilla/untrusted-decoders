#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_tables.py -- the tables of the Supplemental Material of "Testing untrusted decoders of quantum error correction at error rates too low to count", written from the stored results (nothing is typed by hand).

    python -I -X utf8 -B make_tables.py          writes tables/*.tex
"""
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "tables")
DONE = []


def j(*p):
    return json.load(open(os.path.join(ROOT, *p), encoding="utf-8"))


def lines(*p):
    f = os.path.join(ROOT, *p)
    return [json.loads(z) for z in open(f, encoding="utf-8")] if os.path.exists(f) else []


def num(x):
    """1234567 -> 1\\,234\\,567; four figures stay together"""
    if x is None:
        return "--"
    s = "%d" % round(x)
    if len(s) < 5:
        return s
    parts = []
    while s:
        parts.insert(0, s[-3:])
        s = s[:-3]
    return r"\,".join(parts)


def f(x, n=2):
    return "--" if x is None else "%.*f" % (n, x)


def sci(x, n=1):
    """2.3 x 10^-7"""
    if x is None:
        return "--"
    e = math.floor(math.log10(x))
    m = "%.*f" % (n, x / 10.0 ** e)
    if float(m) >= 10:
        m, e = "%.*f" % (n, 1.0), e + 1
    return r"$%s\times10^{%d}$" % (m, e)


def pm(x, e, n=None):
    """0.998(5): the error in units of the last figure"""
    if x is None:
        return "--"
    if n is None:
        n = 3 if e < 0.0095 else 2
    k = round(e * 10 ** n)
    return "%.*f(%d)" % (n, x, max(k, 1))


def table(name, caption, spec, head, rows, note=None, small=True, place="tbp", stretch=None):
    """one table; rows are lists of ready strings, None is a rule"""
    t = [r"\begin{table}[%s]" % place, r"\caption{\label{stab:%s}%s}" % (name, caption)] + ([r"\footnotesize"] if small else []) + ([r"\renewcommand{\arraystretch}{%s}" % stretch] if stretch else [])
    t += [r"\begin{ruledtabular}", r"\begin{tabular}{%s}" % spec]
    t += [h + r" \\" for h in (head if isinstance(head, list) else [head])] + [r"\colrule"]
    for r in rows:
        t.append(r"\colrule" if r is None else " & ".join(r) + r" \\")
    t += [r"\end{tabular}", r"\end{ruledtabular}"] + ([note] if note else []) + [r"\end{table}", ""]
    open(os.path.join(OUT, name + ".tex"), "w", encoding="utf-8", newline="\n").write("\n".join(t))
    DONE.append((name, sum(1 for r in rows if r)))


# ------------------------------------------------------------------------------------------------------------------------------ the theory

def proofs():
    """which statements the proof assistant has checked; every name has to stand in the list of checked statements"""
    have = {z.split("AnyDecoder.", 1)[1].strip() for z in open(os.path.join(ROOT, "lean", "Axioms.lean"), encoding="utf-8") if z.startswith("#print axioms")}
    rows = []

    def row(what, *names):
        for n in names:
            assert n in have, n
        rows.append([what, ", ".join(r"\texttt{%s}" % n.replace("_", r"\_") for n in names)])
    row("Theorem~\\ref{M-thm:test}, what a test can say about a black box", "black_box", "no_test")
    row("mirror symmetry, Eq.~(\\ref{M-eq:mirror}), for any number of answers", "mirror", "mirror_half")
    row("Theorem~\\ref{M-thm:exchange}(i), $W\\le(1+\\Gamma)P$ and $W-P\\le\\Gamma(P-B)$", "price", "price_checked", "price_sharp")
    row("Theorem~\\ref{M-thm:exchange}(ii), no other rule does better", "check_is_best_rule", "allOrOne_is_best")
    row("Theorem~\\ref{M-thm:exchange}(iii), no harm to a decoder that sees only $y$", "check_harmless")
    row("the same with odds that are known only roughly", "price_estimated", "check_harmless_estimated")
    row("Eq.~(\\ref{eq:overlap}), the overlap", "sqrt_law", "overlap_eq")
    row("the law in the exponents, Theorem~\\ref{thm:exponents}(i) and (ii)", "rate_symmetric", "rate_slope", "square_root_law")
    row("from the exponents to the law, Theorem~\\ref{thm:exponents}(iii)", "law_of_concave", "geometric_of_concave", "chords")
    row("Theorem~\\ref{thm:exponents}(iv), the same for a check with a wrong table or with weights of explanations", "law_of_concave_table")
    row("the hyperbola cannot be beaten, for finite codes", "exchange", "frontier")
    row("Theorem~\\ref{M-thm:explicit}, every decoder, any code, any weights", "any_decoder_bound_correlated", "any_decoder_bound_weights")
    row("Corollary~\\ref{M-cor:line}, $\\frac12(\\sqrt\\Gamma+1/\\sqrt\\Gamma)$ and the sum over degrees", "any_decoder_bound_mirror", "any_decoder_bound_degree_mirror")
    row("Theorem~\\ref{M-thm:draws}, exact draws and the error of every decoder", "exact_draw", "kept_share", "decoder_error_of_draws")
    row("Theorem~\\ref{M-thm:two}(i), two checks; the last step of (ii)", "two_checks", "two_checks_limit")
    row("Eq.~(\\ref{M-eq:unavoidable}), the failures of any decoder tell the limit, for any number of answers", "limit_of_failures", "failures_two", "term_between")
    row("a dear value that is found for some runs only and corrects a cheap one, Sec.~\\ref{ssec:published}", "two_steps")
    row("the errors that no decoder can mend, Eq.~(\\ref{eq:refusal})", "refusal_bound_mirror")
    row("at most one error at a place of a circuit", "circuitNoise_le", "circuit_bound_degree", "circuit_threshold")
    row("paths that need not be counted, for pieces that one mechanism replaces", "any_decoder_bound_star")
    row("a certificate that remembers the last steps gives a bound", "Walker.Checked.any_decoder_bound", "Walker.Checked.circuit_bound")
    row("one more edge: a single matching is the check; a lie is one more fault", "one_more_edge", "lie_is_one_fault")
    row("Proposition~\\ref{prop:places} for the running answer, for every division of the side", "Graph.running_answer_closed", "Graph.running_answer_open")
    row("the same for any code and anything that a decoder may report", "closed_run", "open_run")
    table("proofs", r"Statements that a proof assistant has checked, with the names that they have there. All rest on the three standard axioms of the system. \emph{Not} covered: that the hypotheses of Theorem~\ref{thm:exponents}(iii) and (iv) hold for square codes, the limits in "
          r"Proposition~\ref{prop:root}, Theorems~\ref{M-thm:row} and~\ref{M-thm:two}(ii) and (iii), Lemma~\ref{lem:more}, Lemma~\ref{lem:pieces} for ways $R'$ of more than one mechanism, Theorems~\ref{thm:concatenated}, \ref{thm:lownoise}, \ref{thm:joint} and~\ref{thm:grid}, Proposition~\ref{prop:below}, Theorem~\ref{thm:long}, the graph of a definite code, the numbers of the certificates (checked by a program of its own), and the step from the list of kinds of surroundings to codes of every size.",
          "p{0.47\\textwidth}p{0.47\\textwidth}", "statement & name", [["{\\raggedright %s\\par}" % a for a in r] for r in rows])


def certificate():
    K = {c: j("certificates", "kinds_%s.json" % c) for c in ("ours_X", "ours_Z", "stim_X", "stim_Z")}
    rows, C, O = [], {}, {}
    for c, x in K.items():
        v = [tuple(a) for a in x["displacements"]]
        ax, sg = x["axis"], x["direction"]
        inside = [k for k in x["kinds"] if all(k[:12]) and not k[12] and not k[13]]
        assert len(inside) == 1 and len(x["kinds"]) == 29
        W, vec, cls = {}, {}, {}
        turned = lambda a: tuple((-1 if c == "ours_Z" else 1) * z for z in (sg * a[ax], a[1 - ax])) + (a[2],)      # noqa: E731, B023   columns forward, rows, layers; circuit A in Z: half a turn
        order = j("certificates", "table_%s_0.0025.json" % c)
        assert order["displacements"] == x["displacements"] and all(j("certificates", "table_%s_%s.json" % (c, p))["order"] == order["order"] for p in ("0.0020", "0.0015", "0.0010", "0.0005"))
        for a, k in zip(v, inside[0]):
            u, back = turned(a), tuple(-z for z in a)
            W[u] = k
            cls.setdefault(a, cls[back] if back in cls else len(set(cls.values())))                     # the numbers of the classes as in verify.py
            vec[u] = (cls[a], turned(order["order"][cls[a]]))
        assert sorted(set(cls.values())) == list(range(6))
        O[c] = vec
        side = [max(k[12 + s] for k in x["kinds"]) for s in (0, 1)]
        C[c] = (W, side)
    # the six classes: a displacement and its negative; the sign with the step forward in time, or, without one, forward in space
    keys = sorted({max(u, tuple(-a for a in u), key=lambda z: (z[2], z[0], z[1])) for W, _ in C.values() for u in W}, key=lambda z: (z[2], z[0], z[1]))
    assert len(keys) == 6, keys
    cell = lambda W, u: str(W[u]) if u in W else str(W[tuple(-a for a in u)])                                     # noqa: E731
    assert O["ours_X"] == O["stim_X"]
    tie = lambda V, u: "%d; $(%d,%d,%d)$" % ((lambda q: (q[0],) + q[1])(V[u] if u in V else V[tuple(-a for a in u)]))                       # noqa: E731
    for u in keys:
        rows.append(["$(%d,%d,%d)$" % u] + [cell(C[c][0], u) for c in C] + [tie(O[c], u) for c in ("ours_X", "ours_Z", "stim_Z")])
    rows.append(None)
    rows.append(["to a side, largest"] + ["%d" % max(C[c][1]) for c in C] + [""] * 3)
    table("displacements", r"The edges of the decoding graph far from the boundaries: displacement (columns towards the second side, rows, layers; in half steps of the lattice in space) and total probability of all errors "
          r"with this effect in units of $p/15$. The opposite displacement is the same edge seen from its other end. For circuit A in basis Z columns and rows are counted in the opposite direction. Last line: the edges that join a detector next to a side to that side. "
          r"Last columns: the number $c$ of the class and the vector $A_c$ of Eq.~(\ref{eq:key}), in the same coordinates.",
          "lccccccc", ["displacement & \\multicolumn{2}{c}{circuit A} & \\multicolumn{2}{c}{circuit B} & \\multicolumn{3}{c}{$c$; $A_c$}", " & X & Z & X & Z & A and B, X & A, Z & B, Z"], rows)
    x = {tuple(r["file"][6:-5].rsplit("_", 1)): r for r in j("certificates", "checked.json")}
    assert len(x) == 20 and all(r["holds"] for r in x.values())
    rows = []

    def least(ok):
        return next((d for d in range(3, 4001, 2) if ok(d) and ok(d + 2)), None)
    for p in ("0.0025", "0.0020", "0.0015", "0.0010", "0.0005"):
        for c in ("ours_X", "ours_Z", "stim_X", "stim_Z"):
            r = x[(c, p)]
            F = lambda d, T, r=r: r["C"] * math.exp(r["s"] * 1.5) * T * (d + 1) / 2 * r["r"] ** (d - 2)                     # noqa: E731
            rows.append(["%.2f" % (100 * r["p"]) if c == "ours_X" else "", "A" if c[:4] == "ours" else "B", c[-1], "%.2f" % r["s"], ("%.3f" % r["r"]).rstrip("0") if len("%.3f" % r["r"]) else "", "%.3f" % r["C"],
                         num(r["inequalities"]), "%.6f" % r["closest"], str(least(lambda d: F(d, d) < 1)), str(least(lambda d: F(d, 1) < 1e-12))])
        rows.append(None)
    table("certificates", r"The \val{thr.tables}{20} certificates. For every $d$, $T$, $g\ge0$ and every decoder the probability of a wrong answer behind the check is at most $C\,e^{sg/2}\,\frac{T(d+1)}2\,r^{\,d-2}$. "
          r"Each has \val{thr.states}{8164} numbers and \val{thr.kinds}{29} kinds of surroundings. ``Closest'': largest quotient of the two sides of an inequality. Last columns, margin 3: smallest distance from which the formula "
          r"is below one for $T=d$, and below $10^{-12}$ for one layer. They come from the formula alone; the sums of Table~\ref{stab:round} are much smaller.",
          "llllllllll", r"$p$ (\%) & circuit & basis & $s$ & $r$ & $C$ & inequalities & closest & below 1 & below $10^{-12}$", rows[:-1])


def joint_certificates():
    """the threshold for joint measurements along a row of patches (certificates/verify_joint.py)"""
    rows, x, v = [], {r["p"]: r for r in j("certificates", "joint", "checked.json") if r["holds"]}, j("paper", "values.json")
    for p in sorted(x, reverse=True):
        r, k = x[p], "thr.joint.p%g." % (100 * p)
        cut = lambda z: ("%.3f" % z).rstrip("0")                                                                                                                      # noqa: E731
        rows.append(["%.2f" % (100 * p), "%.2f" % r["s"], cut(r["r"][0]), "%.3f" % r["C"][0], cut(r["r"][1]), "%.3f" % r["C"][1], num(r["inequalities"])] + [str(v[k + q]) for q in ("one", "from")])
    table("joint", r"The certificates for joint measurements, Theorem~\ref{thm:joint}, circuit B: up to the noise $p$, for every $g\ge0$ and every decoder, any of the outcomes and of the bits at the end is wrong behind the check "
          r"with probability at most $e^{sg/2}\,n(d+1)(R+2m+1)[C\,r^{\,d-2}+C'\,r'^{\,J-2}]$. Two certificates stand behind each line, one for the columns and one for the layers, with \val{thr.states}{8164} numbers each. Last columns, "
          r"margin 3, every joining and every pause between two of them $d$ rounds long: smallest distance from which the formula for a patch and a round of a long row is below one and below $10^{-12}$.",
          "lllllllll", r"$p$ (\%) & $s$ & $r$ & $C$ & $r'$ & $C'$ & inequalities & below 1 & below $10^{-12}$", rows)


def sums():
    val = lambda r, g: (lambda y: y["paths"] + y["rest"])(r["correlated"][g if g in r["correlated"] else g.rstrip("0").rstrip(".")])                # noqa: E731
    rest = lambda r: (lambda y: y["rest"] / (y["paths"] + y["rest"]))(r["correlated"]["3.0" if "3.0" in r["correlated"] else "3"])                 # noqa: E731
    P = ("0.0005", "0.001", "0.0015", "0.002", "0.0025")
    S = {(r["basis"], r["p"], r["d"]): r for r in lines("theory", "bound", "strip_ways.jsonl")}
    rows = []
    for d in sorted({k[2] for k in S if k[1] in map(float, P)}):
        z = [str(d)]
        for p in P:
            r = S.get(("X", float(p), d))
            z.append("--" if r is None else sci(val(r, "3.0")) + (r"$^*$" if rest(r) > 0.1 else ""))
        r = S.get(("Z", 0.001, d))
        z.append("--" if r is None else sci(val(r, "3.0")))
        rows.append(z)
    table("round", r"Sums of Theorem~\ref{M-thm:explicit} per round of a long experiment, margin 3, circuit A. Every value is an upper bound on what a round adds to the error of any decoder. $^*$: more than a tenth of the value is the allowance for what "
          r"was cut off.", "rllllll", [r" & \multicolumn{5}{c}{basis X, noise $p$} & basis Z", r"$d$ & " + " & ".join("%g\\,\\%%" % (100 * float(p)) for p in P) + r" & 0.1\,\%"], rows)
    F = {(r["basis"], r["p"], r["d"]): r for r in lines("theory", "bound", "finite_ways.jsonl")}
    rows = []
    at = lambda b, p, d, g: sci(val(F[b, p, d], g)) if (b, p, d) in F else "--"                                              # noqa: E731
    for d in (3, 5, 7, 9, 11, 13, 17, 21):
        rows.append([str(d)] + [at("X", float(p), d, "3.0") for p in P] + [at("Z", 0.001, d, "3.0")] + [at("X", 0.001, d, g) for g in ("0.0", "6.0")])
    table("finite", r"The same sums for a whole experiment with $T=d$ layers of detectors, margin 3; last columns: margins 0 and 6 at 0.1\,\%.", "rllllllll",
          [r" & \multicolumn{5}{c}{basis X, noise $p$} & basis Z & \multicolumn{2}{c}{0.1\,\%, basis X}", r"$d$ & " + " & ".join("%g\\,\\%%" % (100 * float(p)) for p in P) + r" & 0.1\,\% & $g=0$ & $g=6$"], rows)
    A = {(r["basis"], r["p"], r["d"]): r for r in lines("theory", "bound", "same_ways.jsonl")}
    if A:
        rows = []
        for p, d in sorted({(k[1], k[2]) for k in A}, key=lambda z: (-z[0], z[1])):
            rows.append(["%g" % (100 * p), str(d)] + [y for b in "XZ" for y in (sci(val(A[b, p, d], "3.0")) if (b, p, d) in A else "--", sci(val(S[b, p, d], "3.0")) if (b, p, d) in S else "--")])
        table("anylength", r"Bounds for an experiment of \emph{any} number of rounds, margin 3, circuit A: with $T$ layers of detectors the probability of a wrong answer is at most $T$ times the number in the columns ``all rounds''. "
              r"In them every edge has the largest probability that it has in any round, also the first and the last, and the check one weight for each direction of an edge and one for the sides, the same at every size. "
              r"``Far from the ends'': the numbers of Table~\ref{stab:round}, where every edge has a weight of its own.", "llllll",
              [r" & & \multicolumn{2}{c}{basis X} & \multicolumn{2}{c}{basis Z}", r"$p$ (\%) & $d$ & all rounds & far from the ends & all rounds & far from the ends"], rows)
    rows = []
    for r in j("processors", "bound_read.json")["points"]:
        rows.append(["%g" % (100 * r["p"]), str(r["d"]), r["basis"], num(r["shots"]), num(r["wrong"]), num(r["ties"])] + [num(r["worst"][g]) for g in ("0.0", "3.0", "6.0")] + [f(r["ratio"]["ways"][g], 2) for g in ("0.0", "3.0", "6.0")])
    table("sampled", r"The bound against a worst decoder that is sampled. $T=d$, weights in whole multiples of one half, circuit A. Errors and ties of the lightest explanation, errors of the worst decoder behind the check with "
          r"margin $g$ (at $g=0$ it wins every tie), and the sum of Theorem~\ref{M-thm:explicit} for the same circuit divided by the sampled rate.",
          "rrlrrrrrrrrr", [r" & & & & & & \multicolumn{3}{c}{worst decoder, errors} & \multicolumn{3}{c}{bound over sampled}", r"$p$ (\%) & $d$ & basis & runs & errors & ties & $g=0$ & $g=3$ & $g=6$ & $g=0$ & $g=3$ & $g=6$"], rows)


def long_rows():
    """strips of the surface code under circuit noise (theory/long_codes.py)"""
    R = {(r["check"], r["m"], r["T"], r["p"], r["d"]): r for r in lines("theory", "long_codes.jsonl") if r["m"] != r["d"]}
    kinds = [("true", "right table", (9, 21, 41, 81)), ("wrong:1:4", "wrong table 1", (21, 41, 81)), ("wrong:2:4", "wrong table 2", (21, 41, 81)), ("wrong:3:4", "wrong table 3", (21, 41, 81)),
             ("weights", "weights", (9, 21, 41, 81))]
    out = []
    for check, name, ds in kinds:
        for m, T, p in ((3, 2, 0.001), (3, 2, 0.005), (3, 3, 0.005), (5, 2, 0.005)):
            for d in ds:
                r = R.get((check, m, T, p, d))
                if r is None:
                    continue
                q = {g: i for i, g in enumerate(r["margins"])}
                row = [name, "%d, %d" % (m, T), "%g" % (100 * p), str(d), sci(math.exp(r["lnP"]), 0)]
                row += [pm(r["mean"][q[g]], r["mean.se"][q[g]], 3) for g in (1.0, 2.0, 4.0, 6.0)] + [pm(2 * r["s"][q[g]], 2 * r["s.se"][q[g]], 3) for g in (1.0, 2.0, 4.0, 6.0)]
                out.append(row)
                name = ""
        out.append(None)
    table("rows", r"The theorem on long codes and the surface code under circuit noise. Memory experiments with $d$ columns and few rows and layers of detectors (circuit B, detectors of one kind, strength $p$). The check uses the odds of the "
          r"right table, the odds of a table in which every kind of mechanism has a probability that is wrong by its own factor between $\frac14$ and 4 (three draws of the factors), or the weights of the lightest explanations. $P$: error of its reference. "
          r"The theorem says that $\sqrt{WB}/P$ tends to one and $\ln(W/B)/\ln\Gamma$ to a number $a$ that does not depend on $\Gamma$, with $a=1$ for the right table. Standard errors of the last digits in brackets.",
          "lcrrlllllllll", [r"check & rows, & $p$ & $d$ & $P$ & \multicolumn{4}{c}{$\sqrt{WB}/P$, $\ln\Gamma=$} & \multicolumn{4}{c}{$\ln(W/B)/\ln\Gamma$, $\ln\Gamma=$}",
                            r" & layers & (\%) & & & 1 & 2 & 4 & 6 & 1 & 2 & 4 & 6"], out[:-1])


def concatenated():
    """codes built from repetition and parity (theory/concatenated.py)"""
    x = j("theory", "concatenated.json")
    many = {1: "one level", 2: "two levels", 3: "three", 4: "four", 5: "five"}

    def line(name, q):
        return [name, str(q["d"]), sci(q["P"]), f(q["width"], 2)] + [f(q[k][i], 3) for k in ("W/P/sqrt", "B/P*sqrt") for i in (0, 1, 3, 5)]
    rows = [line({"rep": "repetition of three", "par": "parity of three"}[q["after"].split()[0]], q) for q in x["levels"]["rows"]] + [None]
    for kind in ("bit", "phase"):
        rows += [line("%s, %s flips" % (many[q["K"]], kind) if q["K"] < 3 else many[q["K"]], q) for q in x["shor"] if q["kind"] == kind] + [None]
    table("concatenated", r"The square-root law in concatenated codes, computed without sampling; $d$: product of the $n$; $P$: error of the reference. Rates of the flips between 2.0 and 8.3\,\%, "
          r"with $\ln[(1-p)/p]$ uniform between 2.4 and 3.9. Above: a repetition of three and a parity of three in turn, one line for every step. Below: complete codes, Shor's code concatenated with itself, from one to five levels.", "lrlrllllllll",
          [r" & & & width & \multicolumn{4}{c}{$W/(\sqrt\Gamma P)$, $\ln\Gamma=$} & \multicolumn{4}{c}{$\sqrt\Gamma B/P$, $\ln\Gamma=$}", r"step or code & $d$ & $P$ & of $h$ & 1 & 2 & 4 & 6 & 1 & 2 & 4 & 6"], rows[:-1])


def closed_draws():
    """exact odds against the closed form, many draws of the error rates (processors/exact_read.json)"""
    rows, last = [], None
    P = j("processors", "exact_read.json")["points"]
    for r in sorted(P, key=lambda r: (r["code"] != "surface", r["spread"] == 0, r["p"], r["d"])):
        k = (r["code"], r["spread"] == 0)
        if last and last != k:
            rows.append(None)
        last = k
        ix = [r["margins"].index(g) for g in (1.0, 2.0, 4.0, 6.0)]
        many = r["spread"] > 0
        cells = [pm(r[a][i], (r[a + ".sd"] if many else r[a + ".se"])[i], 2) for a in "WB" for i in ix]
        rows.append([r["code"] + ("" if many else ", equal"), str(r["d"]), "%g" % (100 * r["p"]), str(r["draws"]), sci(r["P"])] + cells + [f(r["off.median"], 2) if many else "", f(r["off.max"], 2)])
    table("closed", r"The closed form, the two terms of Eq.~(\ref{M-eq:probit}), against exact odds: $W$ and $B$ computed for independent bit flips, divided by the closed form for the same $P$. Every qubit has its own error rate, "
          r"spread around the mean by a factor $e^{x/2}$ with normal $x$, and the rates were drawn anew many times: means over the draws, in brackets the standard deviation from draw to draw in units of the last digit. "
          r"With equal rates there is one line for each distance, with the standard error of the sampling in brackets. ``Off'': largest deviation of $W$ or $B$ from the closed form for $1\le\ln\Gamma\le6$, median and largest value over the draws.",
          "lrrrlllllllllll", [r" & & & & & \multicolumn{4}{c}{$W$ over closed form, $\ln\Gamma=$} & \multicolumn{4}{c}{$B$ over closed form, $\ln\Gamma=$} & \multicolumn{2}{c}{off}",
                              r"code & $d$ & rate (\%) & draws & $P$ & 1 & 2 & 4 & 6 & 1 & 2 & 4 & 6 & median & largest"], rows)


def closed():
    if os.path.exists(os.path.join(ROOT, "processors", "exact_read.json")):
        return closed_draws()
    """exact odds against the closed form that has no free number"""
    rows, seen = [], {}
    for r in sorted(j("processors", "probit_law.json")["exact"], key=lambda r: (r["code"] != "surface", r["p"], r["d"])):
        k = (r["code"], r["d"], r["p"])
        seen[k] = seen.get(k, 0) + 1
        rows.append([r["code"], str(r["d"]), "%g" % (100 * r["p"]), sci(r["P"])] + [f(r["price"][g], 2) for g in ("1.0", "2.0", "4.0", "6.0")] + [f(r["lost"][g], 2) for g in ("1.0", "2.0", "4.0", "6.0")])
    table("closed", r"The closed form, the two terms of Eq.~(\ref{M-eq:probit}), against exact odds: $W$ and $B$ computed for independent bit flips, divided by the closed form for the same $P$. Every qubit has its own error rate, spread around the mean by a "
          r"factor $e^{x/2}$ with normal $x$; two lines with equal $d$ and rate are two draws of the rates.", "lrrlllllllll".replace("lllllllll", "lllllllll"),
          [r" & & & & \multicolumn{4}{c}{$W$ over closed form, $\ln\Gamma=$} & \multicolumn{4}{c}{$B$ over closed form, $\ln\Gamma=$}", r"code & $d$ & rate (\%) & $P$ & 1 & 2 & 4 & 6 & 1 & 2 & 4 & 6"], rows)


def whole():
    """whole memory experiments under circuit noise, counted (processors/odds_read.json)"""
    rows = []
    P = sorted(j("processors", "odds_read.json")["points"], key=lambda q: (q["noise"] != "own", q["p"], q["d"], q["basis"]))
    N = j("processors", "one_number.json")["counted"]
    last = None
    for q in P:
        if last and last != q["noise"]:
            rows.append(None)
        last = q["noise"]
        mean = [math.sqrt(a * b) for a, b in zip(q["price"], q["lost"])]
        one = [r for r in N if r["d"] == q["d"] and abs(r["p"] - q["p"]) < 1e-9 and abs(r["P"] - q["P"]) < 1e-12]
        assert len(one) == 1, (q["noise"], q["basis"], q["p"], q["d"], len(one))
        one = [a / b for a, b in zip(one[0]["ratio"], one[0]["form"])]
        rows.append([("A" if q["noise"] == "own" else "B") + (", $Z$" if q["basis"] == "Z" else ""), "%g" % (100 * q["p"]), str(q["d"]), sci(q["P"]), pm(q["a"], q["a_error"], 3)] + [f(mean[g - 1], 3) for g in (2, 4)]
                    + [f(x, 3) for x in one[1:]] + [pm(q["edge"][g - 1][2], q["edge"][g - 1][3], 2) for g in (1, 2, 3, 4)])
    table("whole", r"Whole memory experiments under circuit noise, circuit A with $T=d$ layers of detectors and circuit B with $d$ rounds, which are $T=d+1$ layers; basis $X$ if not said otherwise; decoded with the weights of the noise: " + num(sum(q["shots"] for q in P))
          + r" simulated runs. $a$: slope of $\ln[f(x)/f(-x)]$ up to $|x|=4$, in the units of the weights. $P_+$ over Eq.~(\ref{M-eq:probit}): what one more bit with the error rate $p$ is worth, measured, divided by the closed form that knows only $P$. $y/\sqrt x$: the test of the main text. "
          r"Standard errors of the last digits in brackets.", "lrr" + "l" * 12,
          [r"circuit & noise & $d$ & $P$ & $a$ & \multicolumn{2}{c}{$\sqrt{WB}/P$, $g=$} & \multicolumn{4}{c}{$P_+$ over Eq.~(\ref{M-eq:probit}), $p=$} & \multicolumn{4}{c}{$y/\sqrt x$, $g=$}",
           r" & (\%) & & & & 2 & 4 & 0.3 & 0.2 & 0.1 & 0.05 & 1 & 2 & 3 & 4"], rows)


def known():
    """the public failing sets of the two released networks behind the check (processors/known_failures.json)"""
    x = j("processors", "known_failures.json")
    got = {}
    for r in x["rows"]:
        q = got.setdefault((r["network"] == "accurate", r["d"]), [0, [], 0, 0, 0, 0])
        q[0] += r["sets"]
        q[1] += r["faults"]
        for i, k in enumerate(("equal", "noise 0.001", "noise 0.003", "noise 0.006")):
            q[2 + i] += r[k]["corrected"]
    rows = [["larger" if k[0] else "smaller", str(k[1]), "%d--%d" % (min(q[1]), max(q[1])) if min(q[1]) < max(q[1]) else "%d" % q[1][0], str(q[0])] + [str(y) for y in q[2:]] for k, q in sorted(got.items())]
    rows += [None, ["all", "", "", str(x["total"]["sets"])] + [str(x["total"][k]) for k in ("equal", "noise 0.001", "noise 0.003", "noise 0.006")]]
    table("known", r"Known failures of the two released networks behind the check. Sets of fewer than $d/2$ faults after which the network with matching behind it gives the wrong logical answer, while matching alone gives the right one; "
          r"they were published as test cases~\cite{bonilla2026certifiedtests}. Every one met the check with the wrong answer. ``Equal'': weight 1 for every edge, margin $\frac12$; the other columns: weights of the noise of circuit A at the strength $p$, margin 3.",
          "lrlrrrrr", [r" & & & & \multicolumn{4}{c}{corrected by the check, weights} \\ network & $d$ & faults & sets & equal & $p=0.1\,\%$ & 0.3\,\% & 0.6\,\%"], rows)


def seven():
    """the same runs of a processor checked with seven tables of fault probabilities (processors/beliefs_read.json, half_circle_tables.json)"""
    if not os.path.exists(os.path.join(ROOT, "processors", "beliefs_read.json")):
        return
    x, c, Q = j("processors", "beliefs_read.json"), j("processors", "half_circle_tables.json"), j("processors", "tables_curve.json")["sets"]
    names = {"rl": "optimized on data of the machine", "pij": "from correlations of the events", "un": "not informed about the machine", "si": "not informed about the machine", "day": "optimized on another sample",
             "x4": r"every odds wrong, up to 4 times", "x16": r"every odds wrong, up to 16 times", "one": "the same weight for every edge"}
    at = [c["p"].index(p0) for p0 in (0.3, 0.2, 0.1, 0.05)]
    rows = []
    for name, title in (("smaller d5", "smaller processor of 2024, $d=5$"), ("larger d7", "larger processor of 2024, $d=7$")):
        if name not in x["sets"]:
            continue
        S, C = x["sets"][name], c["sets"][name]
        if rows:
            rows.append(None)
        rows.append([r"\multicolumn{12}{l}{%s: %d groups, %s runs}" % (title, S["groups"], num(S["tables"]["rl"]["runs"]))])
        for t in ("rl", "day", "pij", "un", "si", "x4", "x16", "one"):
            if t not in S["tables"]:
                continue
            r, q = S["tables"][t], Q[name].get(t)
            law = ["", "", "", ""] if t == "one" else [pm(r["x=4"]["sqrt(WB)/P"], r["x=4"]["se"], 3), pm(r["x=9"]["sqrt(WB)/P"], r["x=9"]["se"], 3),
                                                      pm(r["x=4"]["y/sqrt(x)"], r["x=4"]["se y/sqrt(x)"], 3), pm(r["x=9"]["y/sqrt(x)"], r["x=9"]["se y/sqrt(x)"], 3)]
            rows.append([names[t], num(r["errors"]), f(r["errors over rl"], 2)] + law + ([pm(q["ratio"][i], q["se"][i], 3) for i in at] + [f(q["over"][at[2]], 3)] if q else [pm(C[t]["ratio"][i], C[t]["error"][i], 3) for i in at] + [""]))
    table("seven", r"One and the same run, checked with seven tables of fault probabilities. Every line takes the weights of the check from another table: the one that was optimized on data of the machine~\cite{sivak2024optimization}, "
          r"the one of another sample in time, two that come with the data, and three that we spoiled on purpose. Errors of the reference, and their number relative to the first line; $\sqrt{WB}/P$ and $y/\sqrt x$ at the margins where "
          r"the counted odds at the edge are $x=4$ and 9; $P_+$ over the half circle, for pieces of $d$ cycles, and at $p=0.1$ over Eq.~(\ref{M-eq:probit}) with the error rate that belongs to the same table. With one weight for every edge $D$ is a whole number, and "
          r"the margins do not reach given odds. Standard errors of the last digits in brackets.", "lrrlllllllll",
          [r" & & & \multicolumn{2}{c}{$\sqrt{WB}/P$, $x=$} & \multicolumn{2}{c}{$y/\sqrt x$, $x=$} & \multicolumn{4}{c}{$P_+$ over $2\sqrt{p(1-p)}\,P$, $p=$} & over",
           r"table of the check & errors & & 4 & 9 & 4 & 9 & 0.3 & 0.2 & 0.1 & 0.05 & (\ref{M-eq:probit})"], rows)


def ladder():
    """whole square codes far below what can be counted (processors/ladder_read.json, half_circle_ladder.json)"""
    if not os.path.exists(os.path.join(ROOT, "processors", "ladder_read.json")):
        return
    P, c = j("processors", "ladder_read.json")["points"], j("processors", "half_circle_ladder.json")
    C = {(r["code"], r["p"], r["d"], r["T"]): r for r in c["points"]}
    at = [c["p"].index(p0) for p0 in (0.3, 0.1, 0.05)]
    rows, last = [], None
    for r in P:
        k = (r["code"], r["p"])
        if last and last[0] != k[0]:
            rows.append(None)
        q = C[r["code"], r["p"], r["d"], r["T"]]
        ix = [r["margins"].index(g) for g in (1.0, 2.0, 3.0, 4.0)]
        over = r.get("bound", {}).get("3")
        rows.append([("A" if r["code"] == "ours" else "B") if not last or last[0] != k[0] else "", "%g" % (100 * r["p"]) if last != k else "", str(r["d"]), sci(r["P"]), pm(r["a"], r["se"]["a"], 3)]
                    + [f(r["mean"][i], 3) for i in ix[1::2]] + [pm(r["root"][i], r["se"]["root"][i], 3) for i in ix[:3]] + [f(q["ratio"][i], 3) for i in at] + [f(r["W"][ix[2]], 2), f(over[1], 1) if over else ""])
        last = k
    table("ladder", r"Square codes far below what can be counted: basis $X$, $d$ layers of detectors, the weights of lightest explanations, sampled near the tie as described in the text. $P$: error rate of the reference; "
          r"$a$: twice the tilt at which $D$ has no drift; $P_+$ over the half circle for one more bit with the error rate $p$; ``sum'': the proven bound of Theorem~\ref{M-thm:explicit} at the margin 3, computed for the same circuit, over the error "
          r"rate of the worst decoder. Standard errors of the last digits in brackets; those of $P$ are at most \LADDERERR\,\%. Here a gap that equals the margin is open with probability one half, as a tie counts half in $P$; this matters in circuit A, where the gaps are multiples of $\frac12$. Only ``sum'' opens all of them, like Eq.~(\ref{M-eq:three}).".replace(r"\LADDERERR", "%.0f" % math.ceil(100 * max(r["se"]["lnP"] for r in P))), "lrr" + "l" * 12,
          [r" & noise & & & & \multicolumn{2}{c}{$\sqrt{WB}/P$, $g=$} & \multicolumn{3}{c}{$y/\sqrt x$, $g=$} & \multicolumn{3}{c}{$P_+$ over $2\sqrt{p(1-p)}\,P$, $p=$} & $W/P$ & sum",
           r"circuit & (\%) & $d$ & $P$ & $a$ & 2 & 4 & 1 & 2 & 3 & 0.3 & 0.1 & 0.05 & $g=3$ & $g=3$"], rows, stretch=".88")


def spoiled():
    """square codes whose check believes in a table that was spoiled on purpose (processors/ladder_spoiled.json)"""
    if not os.path.exists(os.path.join(ROOT, "processors", "ladder_spoiled.json")):
        return
    x = j("processors", "ladder_spoiled.json")
    P = sorted(x["points"], key=lambda r: (r["spoil"], r["p"], r["d"]))
    at = [x["p"].index(p0) for p0 in (0.3, 0.1, 0.05)]
    rows, last = [], None
    for r in P:
        k = (tuple(r["spoil"]), r["p"])
        if last and last[0] != k[0]:
            rows.append(None)
        rows.append(["%d%s" % (k[0][0], "" if k[0][1] == 1 else "$'$") if not last or last[0] != k[0] else "", "%g" % (100 * r["p"]) if last != k else "", str(r["d"]), sci(r["P"]), num(r["worse"]) if r["worse"] >= 100 else f(r["worse"], 1),
                     pm(r["a"], r["a.se"], 3)] + [pm(r[q][m], r[q][m + ".se"], 3) for q in ("x=4", "x=9") for m in ("mean", "root")] + [pm(r["circle"][i], r["circle.se"][i], 3) for i in at])
        last = k
    table("spoiled", r"Tables that were spoiled on purpose: circuit B, basis $X$, $d$ layers of detectors, sampled near the tie as in Table~\ref{stab:ladder}. The check works with probabilities whose odds were multiplied by $F^u$, $u$ uniform between $-1$ and 1, "
          r"one draw for each edge; $16'$ is a second draw. ``Times'': errors of the reference over those with the right table. The margin is chosen such that the true odds at its edge, counted, are 4 and 9. "
          r"$P_+$ is divided by the half circle. Standard errors of the last digits in brackets.", "rrr" + "l" * 10,
          [r" & noise & & & & & \multicolumn{2}{c}{odds 4} & \multicolumn{2}{c}{odds 9} & \multicolumn{3}{c}{$P_+$, $p=$}",
           r"$F$ & (\%) & $d$ & $P$ & times & $a$ & $\sqrt{WB}/P$ & $y/\sqrt x$ & $\sqrt{WB}/P$ & $y/\sqrt x$ & 0.3 & 0.1 & 0.05"], rows)


def drawn():
    """critical runs drawn from the list (processors/draw_read.json)"""
    if not os.path.exists(os.path.join(ROOT, "processors", "draw_read.json")):
        return
    P = j("processors", "draw_read.json")["points"]
    L = {(r["code"], r["p"], r["d"], r["T"], r["basis"]): r for r in j("processors", "ladder_read.json")["points"]}
    rows, last = [], None
    for r in P:
        k = (r["code"], r["p"])
        if last and last[0] != k[0]:                                                   # circuit B: a table of its own, one table would not fit on a page
            first, rows = rows, []
        i = [r["margins"].index(g) for g in (1.0, 2.0, 3.0)]
        l = L.get((r["code"], r["p"], r["d"], r["T"], r["basis"]))
        q = r["P"] / l["P"] if l else None
        rows.append(["%g" % (100 * r["p"]) if last != k else "", str(r["d"]), num(r["kept at 3"]), sci(r["P"], 2), "%.1f" % (100 * r["se.lnP"]),
                     pm(q, q * math.hypot(r["se.lnP"], l["se"]["lnP"]), 3) if l else ""] + [pm(r["W.open"][n], r["se"]["W.open"][n], 3) for n in i[2:]] + [pm(1 / r["B.open"][i[2]], r["se"]["B.open"][i[2]] / r["B.open"][i[2]] ** 2, 3)]
                    + [pm(r["mean.open"][n], r["se"]["mean.open"][n], 3) for n in i] + [f(r["proven sum at g = 3 over W"], 1) if "proven sum at g = 3 over W" in r else "", f(2 * r["P"] / (r["T"] - (r["code"] == "stim")) / (0.1 * (100 * r["p"]) ** ((r["d"] + 1) / 2)), 2), "%.2g" % (1000 * r["core_seconds"] / r["kept at 3"]) if r["core_seconds"] / r["kept at 3"] < 0.1
                                                                                else "%.0f" % (1000 * r["core_seconds"] / r["kept at 3"])])
        last = k
    heads = [r" noise & & & & error & & \multicolumn{2}{c}{$g=3$} & \multicolumn{3}{c}{$\sqrt{WB}/P$, $g=$} & & & ",
             r"(\%) & $d$ & runs & $P$ & (\%) & ladder & $W/P$ & $P/B$ & 1 & 2 & 3 & sum & rule & time"]
    table("drawnb", r"Critical runs of circuit B, as in Table~\ref{stab:drawn}; $d-1$ rounds.", "rrrlr" + "l" * 6 + "rr",
          [heads[0][:-2], heads[1].replace(" & sum", "")], [r[:11] + r[12:] for r in rows])                               # no proven sums for this basis of circuit B
    table("drawn", r"Critical runs of circuit A drawn from the list: basis $X$, $d$ layers of detectors, the weights of lightest explanations. ``Runs'': independent draws with $D\le3$. $P$: error rate of the reference, with its standard error in per cent. ``Ladder'': $P$ over the value of "
          r"Table~\ref{stab:ladder}, which another method gave. ``Sum'': the proven bound of Theorem~\ref{M-thm:explicit} at the margin 3 over the error rate of the worst decoder. ``Rule'': $2P$ per round, as if both kinds of logical errors were equally frequent, over $0.1\,(100p)^{(d+1)/2}$. ``Time'': one core, for one of these runs, in milliseconds. A gap that equals the margin is open, Eq.~(\ref{M-eq:three}). Standard errors of the last digits in brackets.",
          "rrrlr" + "l" * 6 + "rrr", heads, first)


def window():
    """the two conditions of Theorem S1(iv) in a window that grows with the code (processors/ladder_window.json)"""
    P = j("processors", "ladder_window.json")["points"]
    D = [d for d in sorted({r["d"] for r in P}) if d <= 13 or d == 17]
    sign = lambda x, e: ("$-$" if round(x, 3) < 0 else "") + pm(abs(round(x, 3)), e, 3)                                       # noqa: E731
    rows, last = [], None
    for k in sorted({(r["code"], r["p"]) for r in P}):
        if last and last != k[0]:
            rows.append(None)
        R = {r["d"]: r for r in P if (r["code"], r["p"]) == k}
        r = R[max(R)]
        e = lambda q: "" if q is None else pm(q["eps"][1], q["eps.se"][1], 3)                                              # noqa: E731
        rows.append([("A" if k[0] == "ours" else "B") if last != k[0] else "", "%g" % (100 * k[1])] + [e(R.get(d)) for d in D] + [str(r["d"]), e(r), sign(r["fit"][3], r["fit.se"][3])] + [pm(x, s_, 3) for x, s_ in zip(r["odds"], r["odds.se"])])
        last = k[0]
    n = len(D)
    table("window", r"The two conditions of Theorem~\ref{thm:exponents}(iv) in a window that grows with the code, for the experiments of Table~\ref{stab:ladder}. $\varepsilon$: half of the largest distance of $\ln F$ from its upper concave hull for $|t|\le d$; "
          r"for circuit B every jump of $F$ counts within $|t|<8$, for circuit A, where all weights are multiples of $\frac12$, $F$ is taken between two values. "
          r"For the largest distance of each row: the jump $\delta$ of the slope of $\ln F$ at the tie, and $\ln[f(t)/f(-t)]/t$ at three values of $t$. Standard errors of the last digits in brackets.", "lr" + "l" * n + "rlllll",
          [r" & noise & \multicolumn{%d}{c}{$\varepsilon$ at $d=$} & \multicolumn{6}{c}{at the largest distance: $\varepsilon$, jump, slope of the odds at $t=$}" % n,
           r"circuit & (\%) & " + " & ".join(str(d) for d in D) + r" & $d$ & $\varepsilon$ & $\delta$ & $d/4$ & $d/2$ & $d$"], rows)


def circle():
    """what one more qubit is worth for a place of d cycles, group by group (place_curve.json; scatter of the weights: run_to_run.json)"""
    F, S = j("processors", "place_curve.json"), j("processors", "run_to_run.json")
    rows = []
    for w in ("conditional", "plain"):
        rows += [None] if rows else []
        rows.append([r"\multicolumn{14}{l}{%s}" % ("weights that depend on the run" if w == "conditional" else "weights of the noise model alone")])
        for name, k, s in ((r"2024, larger, standard, $d=5$", "2024 d5", "Google 2024 d=5"), (r"2024, larger, standard, $d=7$", "2024 d7", "Google 2024 d=7"),
                           (r"2024, larger, walking, $d=5$", "2024 dynamic walking d5", "walking d=5"), (r"2024, smaller, test, $d=5$", "2024 test d5", "test d=5"),
                           (r"2024, smaller, hexagonal, $d=5$", "2024 dynamic hexagonal d5", "hexagonal d=5"), (r"2024, smaller, iswap, $d=5$", "2024 dynamic iswap d5", "iswap d=5"),
                           (r"2024, smaller, color code, $d=5$", "2024 color code d5", None), (r"2022, $d=5$", "2022 d5", "Google 2022 d=5"), (r"other maker, $d=5$", "other maker d5", "other maker d=5")):
            r = F[w].get(k)
            if r:
                rows.append([name, str(r["sets"]), f(100 * r["P"], 1)] + [pm(a, e, 3) for a, e in zip(r["ratio"], r["se"])] + [f(a, 3) for a in r["over"]] + ["--" if s is None else "%.0f" % (100 * S[s]["scatter"]) if w == "conditional" else ""])
    table("circle", r"What one more qubit with the error rate $p$ is worth, for pieces of $d$ cycles: $P_+(p)$ divided by the half circle $2\sqrt{p(1-p)}\,P$, which is $M$ of Eq.~(\ref{M-eq:circle}), and by Eq.~(\ref{M-eq:probit}), which knows the error rate $P$ of such a piece alone. "
          r"Data sets with $d\ge5$; standard errors of the last digits in brackets. $\varsigma$: scatter of the noise from run to run, read from the weights of the lightest explanations.", "lrr" + "l" * 10 + "r",
          [r" & & $P$ & \multicolumn{5}{c}{$P_+$ over the half circle, $p=$} & \multicolumn{5}{c}{$P_+$ over Eq.~(\ref{M-eq:probit}), $p=$} & $\varsigma$", r" & sets & (\%) & 0.4 & 0.3 & 0.2 & 0.1 & 0.05 & 0.4 & 0.3 & 0.2 & 0.1 & 0.05 & (\%)"], rows)


def alike():
    """the same curve among runs that are alike (one_curve.json, like_runs.json)"""
    if not os.path.exists(os.path.join(ROOT, "processors", "one_curve.json")):
        return
    C, X = j("processors", "one_curve.json"), j("processors", "like_runs.json")["machines"]
    rows = []
    for name, k in ((r"2024, larger, $d=7$", "2024 d7"), (r"2024, larger, $d=5$", "2024 d5"), (r"2024, dynamic, $d=5$", "dynamic d5"), (r"2024, test, $d=5$", "test d5"),
                    (r"2024, color, $d=5$", "color d5"), (r"2022, $d=5$", "2022 d5"), (r"other maker, $d=5$", "other maker d5")):
        r = C["machines"][k]
        a, b = r["one group"], r["groups"]
        rows.append([name, num(r["runs"])] + [pm(x, e, 3) for x, e in zip(a["over the closed form"], a["over the closed form, se"])] + [pm(x, e, 3) for x, e in zip(b["over the closed form"], b["over the closed form, se"])]
                    + ["%s--%s" % (f(100 * b["P"][0], 1), f(100 * b["P"][1], 0)), "%.0f" % (100 * b["left out"])])
    rows.append(None)
    for name, k in ((r"simulated, equal", "simulation, 0|5"), (r"simulated, uneven", "simulation, 0.45|5")):
        r = X[k]["curve"]["all"]
        a, b = r["1"], r["8"]
        rows.append([name, num(r["runs"])] + [f(x, 3) for x in a["ratio"]] + [f(x, 3) for x in b["ratio"]] + ["%s--%s" % (f(100 * b["error of a place"][0], 1), f(100 * b["error of a place"][1], 0)), "%.0f" % (100 * b["left out"])])
    table("alike", r"Runs that are alike. $P_+(p)$ over Eq.~(\ref{M-eq:probit}) for pieces of $d$ cycles: first with all runs of an experiment together, then with the runs of every experiment sorted into eight groups of the same size, each group with "
          r"its own error rate $P$. They are sorted by the weight of the lightest explanation, in the color code by the number of detection events. Last columns: range of $P$ over the groups, and share of the errors in groups that had to be left out, because "
          r"the reference errs there in more than 45\,\% of the runs or fewer than 50 times.", "lr" + "l" * 8 + "rr",
          [r" & & \multicolumn{4}{c}{all runs together, $p=$} & \multicolumn{4}{c}{groups of runs that are alike, $p=$} & $P$ of the & left", r" & runs & 0.4 & 0.3 & 0.2 & 0.1 & 0.4 & 0.3 & 0.2 & 0.1 & groups (\%) & out (\%)"], rows)


# ------------------------------------------------------------------------------------------------------------------------------ the law on data

REC = {"Google 2024": "2024", "Google 2022": "2022", "IBM": "other", "simulation": "sim."}


def law():
    G = {(r["device"], r["circuit"], r["d"], r["T"]): r for r in j("processors", "price_global_conditional.json")["groups"]}
    E = j("processors", "edge_average_conditional.json")["groups"]

    def line(r):
        k = (r["device"], r["circuit"], r["d"], r["T"])
        pts = {q["g"]: q for q in r["points"]}
        z = []
        for g in (1.0, 2.0, 3.0, 4.0, 5.0):
            q = pts.get(g)
            if q is None or not (q["edge_error"] < 0.35 * abs(q["edge"]) and q["average_error"] < 0.2):
                z.append("--")
                continue
            y = math.exp(q["average"] - 0.5 * q["edge"])
            z.append(pm(y, y * math.sqrt(q["average_error"] ** 2 + 0.25 * q["edge_error"] ** 2), 2))
        dev = r["device"]
        name = "sim.\\ " + dev.split(" ", 1)[1].replace(" %", "\\,\\%") if dev.startswith("simulation") else REC[dev]
        q = pts.get(3.0)                                                             # the slope at g = 3, from all runs
        s, e = (None, None) if q is None or q["average_error"] >= 0.2 else (2 * q["average"] / 3, 2 * q["average_error"] / 3)
        return [name, {"heavy-hexagonal": "heavy hex."}.get(r["circuit"], r["circuit"]), str(r["d"]), str(r["T"]), num(r["shots"]), f(100 * r["P"], 2)] + z + [pm(s, e, 2) if s is not None else "--", f(G[k]["global"], 2)]
    order = lambda r: (["Google 2024", "Google 2022", "IBM"].index(r["device"]) if r["device"] in REC else 9, r["device"], ["standard", "hexagonal", "iswap", "walking", "heavy-hexagonal"].index(r["circuit"]), r["d"], r["T"])      # noqa: E731
    head = [r" & & & & & & \multicolumn{5}{c}{$y/\sqrt x$ at margin $g=$} & \multicolumn{2}{c}{slope}", r"record & circuit & $d$ & cycles & runs & $P$ (\%) & 1 & 2 & 3 & 4 & 5 & $a$ & whole"]
    new = lambda r: r["device"] == "Google 2024"                                                                              # noqa: E731
    for name, sel, text in (("lawlarge", lambda r: r["d"] >= 5 and new(r), r"The square-root law data set by data set, surface codes with $d\ge5$ on the processors of 2024. $P$: error of the reference. $y/\sqrt x$: the law says one; standard error in the last figure in brackets. "
                             r"$a=2\ln y/g$ at $g=3$, and the slope of a single exponential fitted to the odds of whole runs. The standard and the walking circuit ran on the larger processor, hexagonal and iswap on the smaller one."),
                            ("lawmore", lambda r: r["d"] >= 5 and not new(r), r"The same for the other processors, and for simulated noise (circuit A with the noise that is given)."),
                            ("lawsmall", lambda r: r["d"] == 3, r"The same at $d=3$ on all processors, where the differences of the weights take few values and the law is not expected.")):
        rows, last = [], None
        for r in sorted([r for r in E if sel(r)], key=order):
            k = (r["device"].split(" ")[0] if r["device"].startswith("simulation") else r["device"], r["circuit"], r["d"] if not r["device"].startswith("simulation") else 0)
            if last not in (None, k):
                rows.append(None)
            last = k
            rows.append(line(r))
        table(name, text, "llrrrrlllllll", head, rows)
    C = j("processors", "colour_law.json")["cal"]
    s = C["scores"]["CL2"][1]
    rows = []
    for k, r in C["groups"].items():
        _, b, c = k.split()
        z = []
        for g in ("1.0", "2.0", "3.0", "4.0", "5.0"):
            q = r["edge"][g]
            y = math.exp(q[0][0])
            z.append(pm(y, y * q[1][0], 3 if q[1][0] < 0.0095 else 2))
        rows.append([b, c[1:], num(r["shots"]), f(100 * r["errors"] / r["shots"], 2)] + z + [f(r["edge"]["3.0"][0][1], 3), f(r["whole"][0], 3)])
    rows.sort(key=lambda z: (z[0], int(z[1])))
    k = [i for i, z in enumerate(rows) if z[0] == "Z"][0]
    rows.insert(k, None)
    table("lawcolor", r"The square-root law in the color code at $d=5$, smaller processor of 2024. Columns as in Table~\ref{stab:lawlarge}. Basis X with 3 cycles is left out (see text).", "llrrlllllll",
          [r" & & & & \multicolumn{5}{c}{$y/\sqrt x$ at margin $g=$} & \multicolumn{2}{c}{slope}", r"basis & cycles & runs & $P$ (\%) & 1 & 2 & 3 & 4 & 5 & $a$ & whole"], rows)
    assert set(s["slope from open runs"]) >= {"5", "29"}


def blind():
    """the test on data that had played no part: standard circuit on the smaller processor of 2024 (fourth_processor.py, fourth_processor_tables.py)"""
    x, t = j("processors", "fourth_processor.json"), j("processors", "fourth_processor_tables.json")
    C, W = t["conditional"], j("processors", "place_curve.json")["test, margin 3"]
    law = lambda q: [pm(*q["law"][g][:2]) for g in "12345"]                                                                     # noqa: E731
    rows = []
    for T, q in C["by length"].items():
        rows.append([T, num(q["shots"]), f(100 * q["errors"] / q["shots"], 2)] + law(q) + [pm(*q["slope"]), f(x["scores"]["Q2"][1]["whole runs"][T][0], 3), f(W["by length"][T][0], 2), f(W["by length"][T][1], 3)])
    for name, q in (("all", C), ("all, plain", t["plain"])):
        rows.append(None)
        rows.append([name, num(q["shots"]), f(100 * q["errors"] / q["shots"], 2)] + law(q) + ["--", "--", f(W[name][0], 2), f(W[name][1], 3)])
    table("test", r"The test on data that had played no part: standard circuit at $d=5$ on the smaller processor of 2024, 35 samples in time taken together. $P$: error of the reference. $y/\sqrt x$: the law says one; standard error of "
          r"the last digits in brackets. $a=2\ln y/g$ at $g=3$, and the slope of a single exponential for whole runs. $W/P$, $B/P$: worst and all-knowing decoder over the reference at $g=3$, in pieces of $d$ cycles. "
          r"Last line: the same runs with the weights of the noise model, which do not depend on the run.", "lrrlllllllll",
          [r" & & & \multicolumn{5}{c}{$y/\sqrt x$ at margin $g=$} & \multicolumn{2}{c}{slope} & \multicolumn{2}{c}{pieces}", r"cycles & runs & $P$ (\%) & 1 & 2 & 3 & 4 & 5 & $a$ & whole & $W/P$ & $B/P$"], rows)
    L, F = {r[0]: r for r in x["long"]}, {T: r["samples"] for T, r in x["distance"].items()}
    rows = []
    for s, q in C["by sample"].items():
        rows.append([str(int(s) + 1), f(100 * q["error per cycle"], 3), pm(*q["law"]["3"][:2]), pm(*q["slope"]), f(W["by sample"][str(int(s))][0], 2), f(W["by sample"][str(int(s))][1], 3)]
                    + [f(100 * z, 2) for r in (L[s][2], L[s][3]) for z in r] + [f(F[T][s][1], 2) for T in ("10", "30")])
    table("samples", r"The same test sample by sample; each sample holds 10 to 50 cycles at $d=5$ and 10 and 30 cycles on five patches of $d=3$. Error of the reference per cycle, mean over the lengths; $y/\sqrt x$, $a$, $W/P$ and $B/P$ at $g=3$ as in "
          r"Table~\ref{stab:test}. Errors of the worst and of the all-knowing decoder at 50 cycles, in per cent of the runs, predicted from 10, 20 and 30 cycles, and measured. Last columns: factor by which the error per cycle of the worst decoder falls from $d=3$ to $d=5$.", "rrllllrrrrll",
          [r" & error/ & & & \multicolumn{2}{c}{pieces} & \multicolumn{2}{c}{worst, 50 c.} & \multicolumn{2}{c}{best, 50 c.} & \multicolumn{2}{c}{$d=3\to5$}",
           r"sample & cycle (\%) & $y/\sqrt x$ & $a$ & $W/P$ & $B/P$ & pred. & meas. & pred. & meas. & 10 c. & 30 c."], rows)


def tail():
    rows = []
    for r in j("processors", "signed_tail_conditional.json")["groups"]:
        m0, m3 = r["margins"]["0"], r["margins"]["3"]
        rows.append([REC[r["device"]], {"heavy-hexagonal": "heavy hex."}.get(r["circuit"], r["circuit"]), str(r["d"]), "%d--%d" % (r["T"][0], r["T"][-2]), str(r["T"][-1]), num(r["shots"][-1])]
                    + [y for m, k in ((m0, "worst"), (m3, "worst"), (m3, "beyond")) for y in (f(100 * m[k]["predicted"], 2), f(100 * m[k]["measured"], 2))])
    C = j("processors", "colour_law.json")["cal"]["scores"]["CL4"][1]["shares (predicted, measured) of reference, worst, best"]
    rows.append(None)
    for b, (said, seen) in C.items():
        rows.append(["2024", "color, " + b, "5", "5--13", "29", "200\\,000"] + [f(100 * y, 2) for q in zip(said, seen) for y in q])
    table("tail", r"The longest experiment of each series predicted from the shorter ones (Theorem~\ref{thm:long}): errors in per cent of the runs. Straight lines through $-\ln K$ and $-\ln S$ at the lengths in the fourth column, "
          r"margin 3. The first line is the exception that is discussed under \emph{Any length}.", "lllllrrrrrrr",
          [r" & & & \multicolumn{2}{c}{cycles} & & \multicolumn{2}{c}{reference} & \multicolumn{2}{c}{worst decoder} & \multicolumn{2}{c}{all-knowing decoder}", r"record & circuit & $d$ & from & to & runs & pred. & meas. & pred. & meas. & pred. & meas."], rows)


def ensemble():
    x = j("processors", "ensemble_law.json")
    rows = []
    for k, r in x["groups"].items():
        d, c = k[1:].split("_c")
        n = max(r["members"], key=int)
        for who, q in (("matching", r["matching"]), ("ensemble of %s" % n, r["members"][n])):
            p = {z["g"]: z for z in q["points"]}
            rows.append([d if who == "matching" else "", c if who == "matching" else "", num(q["shots"]) if who == "matching" else "", who, num(q["errors"])]
                        + [pm(math.exp(p[g]["log ratio"]), math.exp(p[g]["log ratio"]) * p[g]["log ratio error"], 2) for g in (1.0, 2.0, 3.0, 4.0)] + [pm(p[3.0]["slope"], p[3.0]["slope error"], 3), f(r["equal worst"]["ratio"], 2) if who != "matching" else ""])
    table("ensemble", r"Another judge: the mean over an ensemble of matchings, each with weights that are varied at random, in the place of the difference of two weights. Larger processor of 2024. Last column: errors of an all-knowing decoder "
          r"behind the ensemble over those behind single matching, at equal errors of the worst one.", "rrrlrllllll",
          [r" & & & & & \multicolumn{4}{c}{$y/\sqrt x$ at margin $g=$} & & ", r"$d$ & cycles & runs & judge & errors & 1 & 2 & 3 & 4 & slope $a$ & best"], rows)


# ------------------------------------------------------------------------------------------------------------------------------ decoders behind the check

NAME = {"harmony_rl": "harmony", "harmony_si": "harmony$'$", "corr_rl": "correlated", "corr_si": "correlated$'$", "libra_rl": "Libra", "broken_fast": "incomplete input, small", "broken_accurate": "incomplete input, large",
        "released": "released network", "their_matching": "matching of the record", "matching": "matching of the record", "correlated": "correlated matching", "belief": "belief matching", "tensor": "tensor network"}


def behind():
    O = j("processors", "open_shots.json")
    cells = sorted(((k.split("|"), r) for k, r in O["fine"].items() if k.startswith("willow|")), key=lambda z: (int(z[0][1]), int(z[0][2])))
    two = lambda r, k: "--" if k not in r["decoders"] else "%s / %s" % (num(r["decoders"][k]["alone"]), num(r["decoders"][k]["check"]["3.0"]["errors"]))       # noqa: E731
    rows, rows2, last = [], [], None
    for (_, d, c, _), r in cells:
        if last not in (None, d):
            rows.append(None)
            rows2.append(None)
        last = d
        rows.append([d, c, num(r["shots"]), num(r["reference"]), num(r["worst"]["3.0"]), num(r["best"]["3.0"])] + [two(r, k) for k in ("harmony_rl", "libra_rl", "corr_rl")])
        z = [d, c]
        for k in ("harmony_si", "corr_si", "broken_fast", "broken_accurate", "released"):
            z.append(two(r, k) if k not in r["decoders"] or r["decoders"][k]["shots"] == r["shots"] else two(r, k) + r"$^*$")
        rows2.append(z)
    table("open", r"Errors on the larger processor of 2024, standard circuit, margin 3. Reference: lightest explanation. For the published decoders: errors alone / behind the check. Harmony, Libra and correlated matching with the priors that the "
          r"owners of the processor optimized. No answers of Libra were at hand at 13 cycles.", "rrrrrrlll", r"$d$ & cycles & runs & reference & worst & best & harmony & Libra & correlated", rows)
    table("openmore", r"More decoders on the same runs, alone / behind the check. Prime: with a uniform noise model. Incomplete input: the smaller and the larger released network read without the last layer of detectors~\cite{manor2026sim}. "
          r"Released network: the smaller one with complete input; $^*$: on part of the runs only.", "rrlllll", r"$d$ & cycles & harmony$'$ & correlated$'$ & incomplete, small & incomplete, large & released network", rows2)
    r = O["fine"]["willow|7|13|"]
    G = sorted(r["worst"], key=float)
    rows = [["worst decoder", "%s" % num(r["shots"])] + [num(r["worst"][g]) for g in G], ["all-knowing decoder", "0"] + [num(r["best"][g]) for g in G], None]
    for k in ("harmony_rl", "harmony_si", "corr_rl", "corr_si", "released", "broken_accurate", "broken_fast"):
        if k in r["decoders"]:
            rows.append([NAME[k], num(r["decoders"][k]["alone"])] + [num(r["decoders"][k]["check"][g]["errors"]) for g in G])
    table("scan", r"Errors against the margin, larger processor of 2024, $d=7$, 13 cycles, \val{open.d7.c13.shots}{100\,000} runs. The reference makes \val{open.d7.c13.ref}{2235} errors.", "lr" + "r" * len(G),
          [r" & & \multicolumn{%d}{c}{behind the check with margin $g=$}" % len(G), " & alone & " + " & ".join("%g" % float(g) for g in G)], rows)
    rows, last = [], None
    label = {"dyn": "2024, dynamic", "ibm": "other maker", "ibm stability": "same, stability", "syc": "2022"}
    for k, r in O["pooled"].items():
        rec, d = k.split("|")
        if rec == "willow":
            continue
        if last not in (None, k):
            rows.append(None)
        last = k
        first = True
        for n, q in r["decoders"].items():
            c = q["check"]["3.0"]
            rows.append(([label[rec], d, num(r["shots"]), num(r["reference"]), f(r["worst"]["3.0"] / r["reference"], 2)] if first else [""] * 5)
                        + [NAME[n], num(q["alone"]), num(c["errors"]), "%.4f(%d)" % (c["ratio"], max(1, round(c["half_width"] * 1e4))) if c["half_width"] < 0.00995 else pm(c["ratio"], c["half_width"], 3)])
            first = False
    table("others", r"The check on the other records, margin 3, all lengths together. ``Worst'': errors of the worst decoder over those of the reference. ``Ratio'': errors behind the check over errors alone, with the half width of the "
          r"95\,\% interval in the last figures.", "llrrrlrrl", r"record & $d$ & runs & reference & worst & published decoder & alone & behind & ratio", rows)


def networks():
    """networks trained on data of the processors, behind the check (processors/trained_behind.json)"""
    X = j("processors", "trained_behind.json")["groups"]

    def row(name, k, extra=()):
        r = X[k]
        q = r["g"]["3.0"]
        return [name, str(r["networks"]), num(r["runs"]), num(r["reference"]), num(r["network"]), num(q["behind"]), num(q["worst"]), num(q["best"]), pm(r["network/reference"], r["network/reference.pm"], 3 if r["network/reference.pm"] < .095 else 2),
                pm(q["/reference"], q["/reference.pm"], 3 if q["/reference.pm"] < .095 else 2), pm(q["/network"], q["/network.pm"], 3 if q["/network.pm"] < .095 else 2), f(100 * q["u"], 0), f(100 * q["u.reference"], 0)]
    head = [r" & net- & & \multicolumn{5}{c}{errors} & \multicolumn{2}{c}{over the reference} & check/ & \multicolumn{2}{c}{$u$ (\%)}",
            r" & works & answers & reference & network & behind & worst & best & alone & behind & alone & netw. & ref."]
    rows = [[r"\multicolumn{13}{l}{larger processor of 2024, networks trained for this patch}"]]
    rows += [row(r"\quad $d=%d$" % d, "2024|own|%d|all" % d) for d in (3, 5, 7)] + [row(r"\quad\quad %d cycles" % c, "2024|own|7|%d" % c) for c in (10, 13, 30, 50, 70)]
    rows += [None, [r"\multicolumn{13}{l}{trained for another patch of the same processor}"]] + [row(r"\quad $d=%d$" % d, "2024|moved|%d|13" % d) for d in (3, 5)]
    rows += [None, [r"\multicolumn{13}{l}{trained for circuits that were only simulated, used on this processor}"]] + [row(r"\quad $d=%d$" % d, "2024|elsewhere|%d|13" % d) for d in (3, 5, 7)]
    rows += [None, [r"\multicolumn{13}{l}{processor of the other maker, trained for this patch, and for another one}"]] + [row(r"\quad $d=%d$" % d, "other|own|%d|all" % d) for d in (3, 5)] + [row(r"\quad $d=3$, another", "other|moved|3|all")]
    rows += [None, [r"\multicolumn{13}{l}{in simulated noise of the kind for which they were trained, 50 rounds}"]]
    rows += [row(r"\quad $d=%d$, %s\,\%%" % (d, p), "sim|0.00%s|%d|50" % (p[2:], d)) for p in ("0.3", "0.4", "0.5") for d in (5, 7, 9) if "sim|0.00%s|%d|50" % (p[2:], d) in X]
    table("networks", r"Networks trained on data of the processors~\cite{lange2026modular}, alone and behind the check with margin 3. Basis Z. On the processors: runs that had been kept away from the training. ``Answers'': runs times networks; "
          r"where two networks answer the same runs, the intervals count them as one draw. Ratios of errors with the half widths of 95\,\% intervals in brackets, in units of the last digit. $u$: share of wrong answers among the open runs, of the network and of the reference. "
          r"``Worst'' and ``best'': the two extreme decoders in the same runs. We ran the public programs and weights ourselves (Sec.~\ref{ssec:data}).", "lrrrrrrrlllrr", head, rows)


def running():
    """row_device.py: (distance, cycles) -> decoder -> [alone, bit, running answer, places], errors over those of the reference"""
    p, out = os.path.join(ROOT, "processors", "row_device.json"), {}
    for k, r in (json.load(open(p, encoding="utf-8"))["rows"] if os.path.exists(p) else {}).items():
        e = out.setdefault((int(k[1]), int(k.split(":")[2])), {"reference": 0})
        e["reference"] += r["reference"]
        for who in ("released", "late", "other"):
            e[who] = [x + y for x, y in zip(e.get(who, [0] * 4), r[who])]
    return out


def places():
    P, R = j("processors", "places_margin.json")["cells"], running()
    rows, last = [], None
    for q in sorted(P.values(), key=lambda q: (q["d"], q["cycles"])):
        if last not in (None, q["d"]):
            rows.append(None)
        last = q["d"]
        r, a = q["reference"], R.get((q["d"], q["cycles"]))
        if a and a["reference"] != r:
            raise SystemExit("places: not the same runs")
        z = [str(q["d"]), str(q["cycles"]), num(q["shots"]), num(r), f(q["worst|3"] / r, 2)]
        for who in ("other", "late", "released"):
            if a and max(abs(x - y) for x, y in zip((a[who][0], a[who][1], a[who][3]), (q[who], q[who + "|one bit|3"], q[who + "|place|3"]))) > 1:       # one piece lies exactly at the margin
                raise SystemExit("places: the counts differ")
            z += [f(q[who] / r, 2), f(q[who + "|one bit|3"] / r, 2), f(a[who][2] / r, 2) if a else "--", f(q[who + "|place|3"] / r, 3)]
        rows.append(z)
    table("places", r"What a decoder says and what its mistakes cost, larger processor of 2024, margin 3. Errors over those of the reference: for the corrections that the released network found for \emph{another} run, for those of the right run "
          r"\emph{one cycle late}, and for those of the right run in time. Each: alone (completed by matching with weights of the noise), behind the check of its final answer, behind that of its running answer (step 1; $d=7$), and with the correction checked "
          r"at every place.", "@{}rrrrr" + "llll" * 3 + "@{}",
          [r" & & & & & \multicolumn{4}{c}{another run} & \multicolumn{4}{c}{one cycle late} & \multicolumn{4}{c}{in time}",
           r"$d$ & cycles & runs & reference & worst" + r" & alone & final & run. & places" * 3], rows)


def levels():
    X, Y = j("theory", "one_row.json")["rows"], {(r["d"], r["rounds"]): r["errors"] for r in j("theory", "one_row_places.json")["rows"]}
    name = (("another run", "answers for another run"), ("wrong table", "a wrong table"), ("correlated matching", "correlated matching"), ("liar", "worst decoder"))
    rows = []
    for r in X:
        if rows:
            rows.append(None)
        P = r["errors"]["reference"][0]
        for i, (k, s) in enumerate(name):
            e, q = r["errors"][k], Y.get((r["d"], r["rounds"]), {}).get(k)
            rows.append([str(r["d"]) if not i else "", str(r["rounds"]) if not i else "", "%.1f" % (100 * r["p"]) if not i else "", num(r["runs"]) if not i else "", num(P) if not i else "", s,
                         "--" if k == "liar" else f(e[0] / P, 2), f(e[1] / P, 2), f(e[2] / P, 2), f(q[1] / P, 2) if q else "--", f(r["time"][k][0], 2), f(r["time"][k][1], 2)])
    table("levels", r"What a decoder says and what its mistakes cost, simulation (stim's circuit, basis X, noise in \%), margin 3, step 1. Errors over those of the reference, matching with the weights of the noise: alone, behind the check of the final answer "
          r"(one more edge), behind that of the running answer (one more row), and with the correction checked at every place. A wrong table: one edge in ten has the weight 0.3. Correlated matching uses both kinds of events and is better than the "
          r"reference. Time: of the single matching that is the check, over that of ordinary matching of all events of the run.", "rrrrrlllllll",
          [r" & & & & & & & \multicolumn{3}{c}{behind the check of} & \multicolumn{2}{c}{time}", r"$d$ & rounds & noise & runs & reference & decoder & alone & final & running & places & final & running"], rows)


def color():
    C = j("processors", "colour_law.json")["cal"]["decoders"]
    name = {"network": "neural network", "network_012": "neural network, smaller", "integer_cal": "integer program", "integer_si": "integer program$'$", "chromobius_rl": "Chromobius", "chromobius_si": "Chromobius$'$"}
    rows = []
    for d in ("d5", "d3"):
        if rows:
            rows.append(None)
        for i, (k, r) in enumerate(C[d].items()):
            ends = k in ("worst", "best")                                                 # the two ends of what a decoder can do; alone they mean nothing
            rows.append([d[1:] if not i else "", num(r["shots"]) if not i or r["shots"] != C[d]["network"]["shots"] else "", {"worst": "worst decoder", "best": "all-knowing"}.get(k, k) if ends else name[k], num(r["reference"]),
                         "--" if ends else num(r["alone"]), num(r["behind"]), "--" if ends else "%.4f(%d)" % (r["ratio"], max(1, round(1e4 * r["half width"]))),
                         "--" if ends or r["kept"] is None else f(100 * r["kept"], 1)])
    table("color", r"Published decoders of the color code behind the check with margin 3, smaller processor of 2024, all lengths together. Reference: lightest explanation, exact, with weights that depend on the run. Prime: with a uniform "
          r"noise model. Ratio: with the half width of the 95\,\% interval in the last figure. Last column: share of the advantage over the reference that is kept.", "lrlrrrll", r"$d$ & runs & decoder & reference & alone & behind & ratio & kept (\%)", rows)


def front():
    T = j("processors", "reopen_read.json")["test"]
    rows = []
    for k, r in T["settings"].items():
        d, p = re.match(r"d(\d+)_p([\d.]+)", k).groups()
        rows.append(["simulation, %g\\,\\%%" % (100 * float(p)), d, d, num(r["shots"]), num(r["strong"]), num(r["rule"]), "%.2f [%.2f, %.2f]" % tuple(r["ratio"]), num(r["released"]), f(100 * r["work"], 1)])
    rows.append(None)
    D = j("processors", "reopen_device_read.json")["tests"]["safe10_4"]["groups"]
    for k, r in D.items():
        d, c = re.match(r"fast_d(\d+)_c(\d+)", k).groups()
        rows.append(["processor of 2024", d, c, num(r["shots"]), num(r["strong"]), num(r["rule"]), "%.3f [%.3f, %.3f]" % tuple(r["ratio"]), num(r["released"]), f(100 * r["work"], 1)])
    rows.append(None)
    for k, r in j("processors", "reopen_device_read_all.json")["tests"]["accurate"]["groups"].items():
        d, c = re.match(r"accurate_d(\d+)_c(\d+)", k).groups()
        rows.append(["the same, larger network", d, c, num(r["shots"]), num(r["strong"]), num(r["rule"]), "%.3f [%.3f, %.3f]" % tuple(r["ratio"]), num(r["released"]), f(100 * r["work"], 1)])
    table("front", r"The released networks in front, matching only where the network leaves a doubt; the smaller one if not said otherwise. Runs that had no part in the choice of the rule. Matching: correlated matching of all events. Pair: network and matching together. Released: "
          r"the network followed by plain matching, as published. Work: events that matching has to look at, in per cent of all events.", "lrrrrrlrr",
          r"data & $d$ & rounds & runs & matching & pair & pair over matching & released & work (\%)", rows)


LIMIT_DIR = os.environ.get("LAW_LIMIT_DIR", os.path.join(ROOT, "processors"))     # another folder only to try the layout


def night(name):
    """results of the runs with exact odds; None if they are not there yet"""
    f_ = os.path.join(LIMIT_DIR, name)
    return json.load(open(f_, encoding="utf-8")) if os.path.exists(f_) else None


def waits(name):
    """no data yet: an empty file, so that nothing old is left in its place"""
    open(os.path.join(OUT, name + ".tex"), "w", encoding="utf-8", newline="\n").write("% waits for its data\n")
    DONE.append((name + " (waits)", 0))


CIRCUIT = {"ours": "A", "stim": "B"}


def head_cells(r, last):
    """circuit and basis, noise, distance; what is the same as in the row above is left out"""
    a, b = (r["code"], r["basis"]), (r["code"], r["basis"], r["p"])
    return ["%s, $%s$" % (CIRCUIT[r["code"]], r["basis"]) if last is None or last[:2] != a else "", "%g" % (100 * r["p"]) if last != b else "", str(r["d"])], b


def on_critical():
    """decoders on critical runs (processors/drawn_read.json)"""
    R = night("drawn_read.json")
    if R is None:
        return waits("critical")
    rows, last = [], None
    who = ("correlated", "fast", "accurate")
    for r in sorted((r for r in R["points"] if r["T"] == r["d"] or r["code"] == "stim"), key=lambda r: (r["code"], r["p"], r["d"])):
        i, key = r["g"].index(3.0), (r["code"], r["p"])
        if last is not None and last != key:
            rows.append(None)
        q = r["decoders"]
        cell = lambda n, what: (pm(*(q[n][what][i] if what != "alone" else q[n][what][:2])) if n in q else "--")                # noqa: E731
        far = max(q[n]["up to"] for n in who if n in q)
        rows.append([("A" if r["code"] == "ours" else "B") if last != key else "", "%g" % (100 * r["p"]) if last != key else "", str(r["d"]), num(r["runs"]), pm_sci(r["P"], r["P.se"]), pm(*r["W"][i]), pm(*r["B"][i])]
                    + [cell(n, "behind") for n in who] + ["%g" % far] + [cell(n, "alone") + ("" if n not in q or q[n]["up to"] == far else r"$^{%g}$" % q[n]["up to"]) for n in who])
        last = key
    table("critical", r"Decoders on critical runs (Theorem~\ref{M-thm:draws}), $T=d$ rounds in circuit A. $P$: error rate of the reference, matching with its gap; $W/P$ and $B/P$: the worst decoder behind the check with $g=3$ and the all-knowing one; then the errors of "
          r"correlated matching and of the released networks Fast and Accurate, in front of matching, behind the same check and without a check, the latter in runs with $D\le G$ (a raised number: another $G$ for this decoder), so that the numbers without a check are lower bounds. All are errors divided by those of the reference in the same runs. "
          r"In brackets the standard error of the last digits.",
          "rrrrlll" + "lll" + "rlll", [r" & noise & & & & \multicolumn{2}{c}{$g=3$} & \multicolumn{3}{c}{behind the check, $g=3$} & & \multicolumn{3}{c}{without a check, $D\le G$}",
                                      r" & (\%) & $d$ & runs & $P$ & $W/P$ & $B/P$ & correlated & Fast & Accurate & $G$ & correlated & Fast & Accurate"], rows, place="tbp")


def limit():
    """errors over those of the best possible decoder, and what the distance to it is worth (limit_worth.json)"""
    R = night("limit_worth.json")
    if not R:
        return waits("limit")
    R = [r for r in R if r["p"] > 1e-5]
    rows, last = [], None
    v = lambda r, k, n=2: pm(r[k], r[k + ".se"], n) if k in r else "--"                                                        # noqa: E731
    for r in R:
        cells, new = head_cells(r, last)
        if last is not None and new[:2] != last[:2]:
            rows.append(None)
        last = new
        rows.append(cells + [num(r["runs"]), num(r["with the odds"]), sci(r["best"], 2), "%.1f" % (100 * r["best.se"] / r["best"]), v(r, "matching"), v(r, "correlated"), v(r, "joint"), v(r, "noise.best", 3), v(r, "share.correlated"), v(r, "share.joint"), v(r, "phi", 3)])
    table("limit", r"The best possible decoder on critical runs. ``Runs'': drawn from the list and completed for both kinds of detectors; ``with $L$'': those with exact odds. $P_{\rm best}$: error rate of the best possible decoder, with its standard "
          r"error in per cent; then the errors of matching, of correlated matching and of the sign of the joint gap $J$, divided by those of the best. $x$: noise, over the noise of the experiment, at which matching makes as few errors as the best possible decoder. "
          r"Share: part of the way from matching to the best possible decoder, in $\ln P$. $\varphi$: share without a trace, Eq.~(\ref{eq:trace}). Circuit A with $d$ rounds in basis $X$, circuit B with $d$ rounds in basis $Z$. Standard errors of the last digits in brackets.", "lrrrrlr" + "l" * 7,
          [r" & noise & & & & \multicolumn{2}{c}{$P_{\rm best}$} & \multicolumn{3}{c}{errors over $P_{\rm best}$} & & \multicolumn{2}{c}{share} & ",
           r"circuit & (\%) & $d$ & runs & with $L$ & & (\%) & matching & correlated & sign of $J$ & $x$ & correlated & $J$ & $\varphi$"], rows)


def limit_law():
    """the law with the exact odds and with the joint gap (limit_read.json, two_read.json)"""
    R, T = night("limit_read.json"), night("two_read.json")
    if not R or not T:
        return waits("limitlaw")
    T = {(r["code"], r["basis"], r["p"], r["d"]): r for r in T}
    rows, last = [], None
    for r in sorted((r for r in R if r["p"] > 1e-5), key=lambda r: (r["code"], r["basis"], r["p"], r["d"])):
        t_ = T[r["code"], r["basis"], r["p"], r["d"]]
        a = lambda k, n=3: pm(r["value"][k], r["se"][k], n)                                                                    # noqa: E731
        b = lambda k, n=3: pm(t_["value"][k], t_["se"][k], n)                                                                  # noqa: E731
        cells, new = head_cells(r, last)
        if last is not None and new[:2] != last[:2]:
            rows.append(None)
        last = new
        rows.append(cells + [a("L root %d" % g) for g in (1, 2, 3)] + [a("L worst 1", 2), a("correlated", 2)] + [b("root %d" % g) for g in (1, 2, 3)] + [b("odds %d" % g, 2) for g in (1, 2, 3)])
    table("limitlaw", r"The square-root law for the best possible decoder and for the joint gap. Left: check with the exact odds $L$; $\sqrt{WB}$ over the error of the best possible decoder at the margins $g=1$ to 3, "
          r"the error of the worst decoder behind this check at $g=1$ over that of the best possible one, and, beside it, that of correlated matching without a check. Right: check with the joint gap $J$; $\sqrt{WB}$ over the error of the sign of $J$, "
          r"and the logarithm of the odds that the sign of $J$ is right, per unit of $J$.", "lrr" + "l" * 11,
          [r" & noise & & \multicolumn{3}{c}{$\sqrt{WB}/P$ with $L$} & worst & correlated & \multicolumn{3}{c}{$\sqrt{WB}/P$ with $J$} & \multicolumn{3}{c}{odds per unit of $J$}",
           r"circuit & (\%) & $d$ & $g=1$ & 2 & 3 & $g=1$ & alone & $g=1$ & 2 & 3 & at 1 & 2 & 3"], rows)


def any_noise():
    """what matching loses at any noise, against the law with one constant m (noise_law.json); and distance 3 exactly (noise_exact.json)"""
    L, N = j("processors", "noise_law.json"), j("processors", "trace_sites.json")
    X, got = {(r["code"], r["p"], r["d"]): r for r in L["expected"] + L["known"]}, {}
    Y = {(r["code"], r["p"], r["d"]): r for r in N["expected"] + N["known"]}
    for r in L["known"]:
        if r["code"] == "stim":
            got["stim", r["p"], "counted", r["d"]] = r["loss"], r["se"]
    for r in L.get("found", ()):
        got[r["code"], r["p"], "critical runs", r["d"]] = r["loss"], r["se"]
    D, rows, last = (5, 7, 9, 11, 13, 15), [], None
    for c, p, how in sorted({k[:3] for k in got}):
        if last is not None:
            rows.append(None if c != last else [""] * (len(D) + 3))
        cell = lambda x: "--" if x is None else pm(x[0], x[1], 2 if x[1] < .5 else 1)                  # noqa: E731
        rows.append([CIRCUIT[c] if c != last else "", "%g" % (100 * p), how] + [cell(got.get((c, p, how, d))) for d in D])
        for eq, Q, key in (("sites", Y, "sites"),):
            rows.append(["", "", r"Eq.~(\ref{eq:%s})" % eq] + [("%.2f" if Q[c, p, d][key] < 20 else "%.1f") % Q[c, p, d][key] if (c, p, d) in Q and (c, p, how, d) in got else "" for d in D])
        last = c
    rows = [r for r in rows if r is None or any(r)]
    table("noise", r"What matching loses at any noise: its errors over those of the best possible decoder, and Eq.~(\ref{eq:sites}) with the counts of Table~\ref{stab:counts} and the share $\varphi$ calibrated at $p=10^{-6}$. Counted: Ref.~\cite{agia2026cluster}, "
          r"with the error that follows from the number of errors; critical runs: this work.", "lrl" + "r" * len(D), [r" & noise & & \multicolumn{%d}{c}{$d=$}" % len(D), r"circuit & (\%) & & " + " & ".join("%d" % d for d in D)], rows)
    T = {(r["code"], r["d"]): r for r in j("processors", "trace_touch.json")}
    F = {(r["code"], r["d"]): r["phi"] for r in j("processors", "trace_circuit.json") if (r["code"], r["d"]) in T and r["basis"] == T[r["code"], r["d"]]["basis"]}
    D = sorted({k[1] for k in T})
    rows = []
    for c in ("ours", "stim"):
        if rows:
            rows.append(None)
        for name, get, form in ((r"$\varphi$, paths", lambda d: F[c, d], "%.3f"), ("$S$", lambda d: T[c, d]["touch"], "%.1f"), ("$A$", lambda d: T[c, d]["accidental"], "%.1f")):                       # noqa: B023
            rows.append([CIRCUIT[c] if len(rows) in (0, 4) else "", name] + [form % get(d) for d in D])
    table("counts", r"What Eq.~(\ref{eq:sites}) needs, counted on the circuits without decoding. $\varphi$: share of the faults on the shortest paths that leave no trace. $S$: total rate, divided by $p$, of the faults that share a detector with "
          r"the trace of such a fault. $A$: the same of the faults that leave such a trace at a place of a path where nothing happened.", "ll" + "r" * len(D), [r" & & \multicolumn{%d}{c}{$d=$}" % len(D), "circuit & & " + " & ".join("%d" % d for d in D)], rows)


def digits(e):
    """decimals for a value with the standard error e: two figures of the error, one if the first is 3 or more"""
    return max(2, 1 - math.floor(math.log10(e)) - (e / 10.0 ** math.floor(math.log10(e)) >= 2.95)) if e < 0.95 else 1


def almost_no_noise():
    """the loss at almost no noise: matching from the limit p -> 0 (doubtful_sets.json; d = 3, 4: all pairs of faults), the others and the even distances from critical runs at p = 1e-6 (limit_zero.json, limit_zero_far.json)"""
    V = json.load(open(os.path.join(HERE, "..", "results", "values.json"), encoding="utf-8"))
    rows = []
    for c, b, D in (("A", "X", (3, 5, 7, 9, 11, 13)), ("B", "Z", (3, 4, 5, 6, 7, 8, 9, 11, 13)), ("B", "X", (3, 4, 5, 7))):
        if rows:
            rows.append(None)
        for d in D:
            k = "zero.%s.%s.d%d" % (c, b, d)
            cell = lambda s, n=2: "" if k + s not in V else pm(V[k + s], V[k + s + ".se"], n) if V.get(k + s + ".se") else "%.3f" % V[k + s]              # noqa: B023,E731
            rows.append(["%s, $%s$" % (c, b) if d == D[0] else "", "%d" % d, "%.3f" % V[k] if d <= 4 else cell("", digits(V[k + ".se"])), cell(".correlated"), cell(".joint", 3 if d <= 4 else 2)])
    table("zero", r"Almost no noise: errors divided by those of the best possible decoder. Matching: the limit $p\to0$, at $d=3$ and 4 exact, from all pairs of faults, at the other odd distances from sets of $(d+1)/2$ faults, drawn with their "
          r"probabilities. Correlated matching, the sign of $J$ and the even distances from 6 on: critical runs at $p=10^{-6}$, where at odd distances the errors of the best possible decoder are taken from the limit. "
          r"In brackets the standard error of the last digits.", "lrrrr", [r"circuit, basis & $d$ & matching & correlated & sign of $J$"], rows)


def doubtful():
    """two checks for p -> 0 (theory/doubtful_sets.json)"""
    V, rows = json.load(open(os.path.join(HERE, "..", "results", "values.json"), encoding="utf-8")), []
    for c, b in (("A", "X"), ("B", "Z")):
        if rows:
            rows.append(None)
        for d in (d for d in (3, 5, 7, 9, 11, 13) if "low.%s.d%d.count" % (c, d) in V):
            k = "low.%s.d%d." % (c, d)
            cell = lambda s: pm(V[k + s], V[k + s + ".se"], digits(V[k + s + ".se"])) if V[k + s + ".se"] else "%.3f" % V[k + s]                       # noqa: B023,E731
            rows.append(["%s, $%s$" % (c, b) if d == 3 else "", "%d" % d] + [cell(s) for s in ("count", "g3", "g1", "best", "loss")])
    table("doubtful", r"Two checks in the limit $p\to0$. Errors divided by those of matching: the worst decoder behind an inner check that compares the numbers of faults of the lightest explanations and leaves ties open, and behind one that knows "
          r"the exact odds; the best possible decoder. Last column: how many times as often as the best possible decoder matching errs. "
          r"$d=3$: all pairs of faults, exact. In brackets the standard error of the last digits.", "lrrrrrr",
          [r" & & \multicolumn{3}{c}{worst decoder, inner check} & best & loss of", r"circuit, basis & $d$ & numbers & odds, $g=3$ & odds, $g=1$ & possible & matching"], rows)


def pm_sci(x, e, n=None):
    """2.57(1) x 10^-3"""
    k = math.floor(math.log10(x))
    m = pm(x / 10.0 ** k, e / 10.0 ** k, n if n is not None else max(1, min(3, 1 - math.floor(math.log10(e / 10.0 ** k)) - (1 if e / 10.0 ** k / 10.0 ** math.floor(math.log10(e / 10.0 ** k)) >= 2.95 else 0))))
    return r"$%s\times10^{%d}$" % (m, k)


def published():
    """how far the most accurate published decoders are from the best possible one, on the test on which they are compared (share_read.py)"""
    path = os.path.join(ROOT, "processors", "share_si1000.json")
    if not os.path.isfile(path):                                                     # nothing measured yet
        for name in ("published", "si1000", "fair"):
            open(os.path.join(OUT, name + ".tex"), "w", encoding="utf-8", newline="\n").write("\\textcolor{red}{no table %s yet}\n" % name)
        return
    R = {r["d"]: r for r in json.load(open(path, encoding="utf-8"))["rows"] if r["code"] == "si1000" and r["p"] == 0.0015 and "best over matching" in r}
    D = sorted(R)
    far = [d for d in D if not any(q["way"] == "count" and q["cycles"] == 120 and q.get("safe") for q in R[d]["points"])]              # from ladders alone
    keys = (("PyMatching", "matching"), ("PyMatching with correlations", "correlated matching"), ("Libra", r"Libra~\cite{jones2024improved}"), ("AlphaQubit 2", r"AlphaQubit 2~\cite{senior2025scalable}"))
    t = [r"\begin{table*}[t]", r"\caption{\label{tab:published}The test on which the most accurate decoders are compared: SI1000 noise of 0.15\,\%, 120 rounds~\cite{senior2025scalable}. First line: errors for one round of the best possible decoder, "
         r"the published error rate of matching times our quotient of the two (at $d=9$, where none is published for matching and Libra, our own count of matching times this quotient). Second line: how far the estimates to "
         r"either side of our sums are from this value, in per cent (Sec.~S5 of \SM; none at $d=3$, where cut sums serve, which lose next to nothing there). Other lines: published errors, read from a figure, divided by the first line. In brackets: standard error of the last digits, from the published bars and from ours." + (
             "" if not far else " At $d=%s our value is extrapolated from %s rounds." % (" and ".join("%d$" % d if i == 0 else "%d" % d for i, d in enumerate(far)), " and ".join("%d" % next(q["cycles"] for q in R[d]["points"] if q["way"] == "ladder") for d in far))) + "}",
         r"\footnotesize\setlength{\tabcolsep}{2pt}", r"\begin{ruledtabular}", r"\begin{tabular}{@{}l%s@{}}" % ("c" * len(D)), " & ".join(["distance"] + ["%d" % d for d in D]) + r" \\", r"\hline"]
    best = [pm_sci(*R[d]["limit"], n=3 if R[d]["limit"][1] < .00295 * R[d]["limit"][0] else 2 if R[d]["limit"][1] < .0995 * R[d]["limit"][0] else 1).strip("$").split(r"\times") if "limit" in R[d] else ("--", "") for d in D]
    t.append(" & ".join(["best possible"] + [a for a, _b in best]) + r" \\")                # the powers of ten below, or the table is too wide
    t.append(" & ".join([""] + [r"$\times%s$" % b if b else "" for _a, b in best]) + r" \\")

    def bracket(d):
        a = [q["sides"] for q in sorted(R[d]["points"], key=lambda q: q["way"] != "count") if q.get("sides")]              # the counted point where there is one
        a = next((x for x in a if x[0] is not None), a[0] if a else None)
        if a is None:
            return "--"
        w = lambda x: "%.1f" % x if abs(x) < 9.95 else "%.0f" % x                    # noqa: E731
        return (r"$-%s$" % w(100 * max(0.0, 1 - a[0])) if a[0] is not None else "--") + ", " + r"$+%s$" % w(100 * max(0.0, a[1] - 1))
    t.append(" & ".join([r"\quad below, above (\%)"] + [bracket(d) for d in D]) + r" \\[2pt]")
    for k, name in keys:
        cell = [R[d].get(k + " over the best") for d in D]
        t.append(" & ".join([name] + ["--" if x is None else pm(x[0], x[1], 2 if x[1] < .295 else 1 if x[1] < 2.95 else 0) for x in cell]) + r" \\")
    t += [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table*}", ""]
    open(os.path.join(OUT, "published.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(t))
    DONE.append(("published", len(keys) + 1))
    P, rows = json.load(open(os.path.join(ROOT, "processors", "si1000_published.json"), encoding="utf-8"))["decoders"], []
    bar = lambda k, d: "--" if str(d) not in P[k] else pm_sci(P[k][str(d)]["value"], math.log(P[k][str(d)]["high"] / P[k][str(d)]["low"]) / 2 / 1.96 * P[k][str(d)]["value"])                  # noqa: E731
    for d in D:
        for i, q in enumerate(q for q in R[d]["points"] if q["way"] in ("count", "judge")):                                                    # below it the failures of matching in the runs of the plain count
            safe = q.get("safe", True)
            rows.append(["%d" % d if i == 0 else "", num(int(round(q.get("wrong", q["looked at"])))), num(q["odds"]) if safe else "--", pm_sci(q["matching"], q["matching.se"]), bar("PyMatching", d) if i == 0 else "",
                         pm_sci(q["correlated"], q["correlated.se"]) if "correlated" in q else "", bar("PyMatching with correlations", d) if i == 0 else "", pm(q["ratio"], q["ratio.se"], 4 if q["ratio.se"] < .00295 else 3 if q["ratio.se"] < .0295 else 2) if safe else "--"])
    table("si1000", r"SI1000 noise of 0.15\,\%: failures of matching that were looked at, those with odds (at $d=3$ from cut sweeps alone, from $d=5$ on from sums by chance, Table~\ref{stab:fair}, and at $d=5$ to 9 also from a first cut sweep), errors for one round of matching and of correlated matching here and in Ref.~\cite{senior2025scalable} (standard errors, from its 95\,\% bars), and the "
          r"errors of the best possible decoder over those of matching, for one round of an experiment with 120 rounds. Last line: the failures of matching in the runs of the plain count at $d=11$.", "rrrccccc",
          [r"& & & \multicolumn{2}{c}{matching} & \multicolumn{2}{c}{correlated matching} & best over", r"$d$ & failures & with $L$ & here & published & here & published & matching"], rows)
    rows = []
    for d in D:
        for q in R[d]["points"]:
            if "high" not in q or q["way"] != "count":
                continue
            a = q["share"] if q["way"] == "count" else q["ratio"]
            k = 4 if a < .3 else 3
            rows.append(["%d" % d if q["way"] == "count" or not rows or rows[-1][0] != "%d" % d else "", "%.0f" % (100 * q["old"]["lost of all"]) if q.get("old") else "--", num(q["fair"]),
                         pm(*q["low"], k) if "low" in q else "--", pm(a, q["share.se"] if q["way"] == "count" else q["ratio.se"], k), pm(*q["high"], k),
                         "--" if not q["check"] else "$%+.1f(%.1f)$" % (100 * q["check"][2] / a, 100 * q["check"][6] / a), num(q["check"][5]) if q["check"] else "--"])
    table("fair", r"Sums by chance for the noise SI1000 of 0.15\,\%: the share of the failures of matching in which the cut sweep with $\Delta=7$ kept no explanation for one of the answers, the number of runs with the new sums, the errors of the best possible "
          r"decoder over those of matching for the whole experiment of 120 rounds (Table~\ref{stab:si1000} has the quotient for one round), a quantity whose mean lies below the true value and one whose mean lies above it, and what a longer calculation (12 sweeps instead of 6, wider, with more guides) changes in the runs that got both, in per cent of the value.", "rrrcccrr",
          [r"& none left & & \multicolumn{3}{c}{best over matching} & \multicolumn{2}{c}{longer calculation}", r"$d$ & (\%) & runs & below & value & above & change (\%) & runs"], rows)


def search():
    """a published search for the most likely faults, judged on critical runs with exact odds (processors/search_read.json)"""
    y = night("search_read.json")
    if not y:
        return waits("search")
    counted = {5: (968, 130, 93), 7: (3482, 533, 332), 9: (1048, 185, 143), 11: (416, 99, 61), 13: (222, 73, 26)}             # arXiv:2612.06400, Table IX, 0.2 %
    rows, last = [], None
    for r in sorted(y["rows"], key=lambda r: (r["code"], r["p"], r["d"])):
        cells, new = head_cells(r, last)
        if last is not None and new != last:
            rows.append(None)
        last, z = new, r["over the best"]
        w = lambda n: pm(z[n][0], z[n][1], 3 if z[n][1] < .0295 else 2) if n in z else "--"                                                                                   # noqa: E731
        n, a, b = counted.get(r["d"], (0, 0, 0)) if (r["code"], r["p"]) == ("stim", .002) else (0, 0, 0)
        rows.append(cells + [num(r["near"]["runs"]) if "near" in r else "--", num(r["far"]["runs"]) if "far" in r else "--", w("tesseract-long-beam"), ("%.3f (%.3f)" % (z["tesseract-long-beam"][3], r["one far error"])).replace("-", "$-$") if "far" in r else "--", w("tesseract-short-beam"),
                             pm(1 + (a - b) / n, math.sqrt(a + b) / n, 3 if math.sqrt(a + b) / n < .0295 else 2) if n else "", w("correlated") if "far" in r else "--", pm(*r["known"]["correlated"], 3 if r["known"]["correlated"][1] < .0295 else 2)])
    table("search", r"A search for the most likely faults, Tesseract~\cite{beni2025tesseract} with the two settings of its authors, on critical runs. Errors divided by those of the best possible decoder; of these, ``far'': from runs with $|J|>4$ (dash: none were decoded), in brackets what a single error at $4<|J|\le6$ adds; in circuit A the short beam decoded only a part of these runs. "
          r"``Counted'': from the paired counts of Ref.~\cite{agia2026cluster} (long beam, over its near-exact decoder). Last two columns: correlated matching judged in the same way, and from Table~\ref{stab:limit}.", "lrrrrcccccc",
          [r" & noise & & \multicolumn{2}{c}{runs} & \multicolumn{2}{c}{long beam} & short & & \multicolumn{2}{c}{correlated matching}", r"circuit & (\%) & $d$ & $|J|\le4$ & $|J|>4$ & all & far & beam & counted & this way & known"], rows)


def savings():
    """the qubits that the best possible decoder saves (results/values.py, function savings)"""
    if not night("limit_worth.json"):
        return waits("savings")
    import importlib.util
    q = importlib.util.spec_from_file_location("paper_values", os.path.join(ROOT, "results", "values.py"))
    V, v = importlib.util.module_from_spec(q), {}
    q.loader.exec_module(V)
    V.savings(v)
    got = {}
    for k in v:
        m = re.fullmatch(r"save\.([AB])\.p([\d.]+)\.D(\d+)\.(matching|correlated|joint)", k)
        if m:
            got[m.group(1), float(m.group(2)), m.group(4), int(m.group(3))] = v[k], v[k + ".d"], v.get(k + ".round")
    D, rows, last = sorted({k[3] for k in got}), [], None
    for c, p in sorted({k[:2] for k in got}):
        for n, name in (("matching", "matching"), ("correlated", "correlated matching"), ("joint", "sign of $J$")):
            if last is not None and (c, p) != last:
                rows.append(None)
            rows.append([c if last != (c, p) else "", "%g" % p if last != (c, p) else "", name] + ["%.0f (%.1f)" % (100 * got[c, p, n, d][0], got[c, p, n, d][1]) if (c, p, n, d) in got else "--" for d in D])
            last = c, p
    table("savings", r"What any decoder can save at most, in per cent of the qubits of a patch, against another decoder at distance $D$ with $D$ rounds. In brackets: the distance $d^*$ at which the best possible decoder errs as often in $d^*$ rounds.",
          "lrl" + "r" * len(D), [r" & noise & & \multicolumn{%d}{c}{$D=$}" % len(D), r"circuit & (\%) & against & " + " & ".join("%d" % d for d in D)], rows)


def qubits():
    """what is needed for a wanted error rate (processors/qubits.json)"""
    y = night("qubits.json")
    if not y:
        return waits("qubits")
    rows, last = [], None
    names = ("one check", "matching", "two checks", "correlated", "joint", "best")
    for r in y:
        if last is not None and r["p"] != last:
            rows.append(None)
        rows.append(["%g" % (100 * r["p"]) if r["p"] != last else "", "$10^{%d}$" % r["target"]] + ["%.1f%s & %.0f" % (r["distance"][n][0], "" if r["inside"][n] else r"\rlap{*}", r["qubits"][n]) if n in r["qubits"] else "-- & --" for n in names] +
                    ["%.0f" % (100 * r["saved by the best"][n][0]) for n in ("matching", "correlated")])
        last = r["p"]
    table("qubits", r"What one error in so many rounds costs, circuit A: the distance, as a continuous number, and the $2d^2-1$ qubits for one logical qubit. Behind one check and behind both: for any decoder whatever (margins 3, and 9 and 3; dash: beyond the distances that were drawn). Star: beyond the largest distance with exact odds, the losses continued as exponentials. "
          r"Last two columns: what the best possible decoder saves, in per cent of the qubits, against matching and against correlated matching.", "rr" + "rr" * 6 + "rr",
          [r"noise & one error & \multicolumn{2}{c}{one check} & \multicolumn{2}{c}{matching} & \multicolumn{2}{c}{both checks} & \multicolumn{2}{c}{correlated} & \multicolumn{2}{c}{sign of $J$} & \multicolumn{2}{c}{best possible} & \multicolumn{2}{c}{saved (\%)}",
           r"(\%) & in rounds & $d$ & qubits & $d$ & qubits & $d$ & qubits & $d$ & qubits & $d$ & qubits & $d$ & qubits & m. & c."], rows)


def two_checks():
    """a wide check with D and a narrow one with J inside it (two_read.json)"""
    T = night("two_read.json")
    if not T:
        return waits("twochecks")
    rows, last = [], None
    for r in sorted((r for r in T if r["p"] > 1e-5), key=lambda r: (r["code"], r["basis"], r["p"], r["d"])):
        v = lambda k: pm(r["value"][k], r["se"][k], 3)                                                                         # noqa: E731
        G = "G%g g3 " % max(r["margins"])
        cells, new = head_cells(r, last)
        if last is not None and new[:2] != last[:2]:
            rows.append(None)
        last = new
        rows.append(cells + ["%g" % max(r["margins"]), sci(r["value"]["P"], 2), v("correlated/P"), v("J/P")] + [v("one g3 " + k) for k in ("worst", "correlated", "best")] + [v(G + k) for k in ("worst", "correlated", "best")])
    table("twochecks", r"One check and two. Errors divided by those of matching, whose error rate is $P$. One check: margin $g=3$ for the gap $D$. Two checks: margin $G$ for $D$ outside and $g=3$ for the joint gap $J$ inside. The worst decoder, correlated matching and the all-knowing decoder behind them. The worst decoder behind two checks errs "
          r"\val{two.over.J.min}{4.1} to \val{two.over.J.max}{4.8} times as often as the sign of $J$ alone at the points of Table~\ref{stab:limit}, and in larger codes up to about ten times, as Eq.~(\ref{M-eq:add}) says.", "lrrrl" + "l" * 8,
          [r" & noise & & & & \multicolumn{2}{c}{without a check} & \multicolumn{3}{c}{one check} & \multicolumn{3}{c}{two checks}",
           r"circuit & (\%) & $d$ & $G$ & $P$ & correlated & sign of $J$ & worst & correlated & all-kn. & worst & correlated & all-kn."], rows)


def grid_certificates():
    """the threshold for computations with patches on a grid (certificates/verify_grid.py)"""
    rows, x, v = [], {r["p"]: r for r in j("certificates", "grid", "checked.json") if r["holds"]}, j("paper", "values.json")
    cut = lambda z: ("%.3f" % z).rstrip("0")                                                                                                                          # noqa: E731
    for p in sorted(x, reverse=True):
        r, k = x[p], "thr.grid.p%g." % (100 * p)
        for i, z in enumerate("ZX"):
            rows.append(["%.2f" % (100 * p) if not i else "", "%.2f" % r["s"] if not i else "", "$%s$" % z] + [a for q in (0, 1) for a in (cut(r["r"][2 * i + q]), "%.3f" % r["C"][2 * i + q])]
                        + ([num(r["inequalities"])] + [str(v[k + q]) for q in ("one", "from")] if not i else ["", "", ""]))
        rows.append(None)
    table("grid", r"The certificates for whole computations, Theorem~\ref{thm:grid}, circuit B: up to the noise $p$, for every $g\ge0$ and every decoder, any of the parities that are fixed without noise is wrong behind the "
          r"check with probability at most $e^{sg/2}\,n(d+1)(R+d)$ times the sum of $C\,r^{\,d-2}+C'\,r'^{\,J-2}$ over the $Z$ and the $X$ checks. Each of the four certificates of a noise has three times "
          r"\val{thr.grid.states}{28252} to \val{thr.grid.states.max}{28260} numbers. Last columns, for $g=3$, joinings of $d$ rounds and computations of $10\,d$ rounds or more: smallest distance from which the formula is below 1, and "
          r"below $10^{-12}$, for one patch and one round.",
          "llllllllll", r"$p$ (\%) & $s$ & checks & $r$ & $C$ & $r'$ & $C'$ & inequalities & below 1 & below $10^{-12}$", rows[:-1])


def joint_measurement():
    """the outcome of a joint measurement of two logical qubits by lattice surgery, on critical runs (joint_read.json)"""
    J = night("joint_read.json")
    if not J:
        return waits("jointmeasurement")
    one, two = {(r["what"], r["p"], r["d"]): r for r in J if "both" not in r}, {(r["what"], r["p"], r["d"]): r for r in J if "both" in r}
    rows, last = [], None
    for what, name in (("outcome", r"outcome $\bar Z_1\bar Z_2$"), ("patch", r"bit $\bar Z_1$ of a patch"), ("memory", "memory, $d$ rounds")):
        for p, d in sorted((p, d) for w, p, d in one if w == what):
            r, b = one[what, p, d], two.get((what, p, d))
            i = [r["margins"].index(g) for g in (1.0, 2.0, 3.0)]
            if last is not None and last[0] != what:
                rows.append(None)
            both = lambda k: pm(*b["both"][k][b["both"]["margins"].index(3.0)], 2 if b["both"][k][b["both"]["margins"].index(3.0)][1] > .0095 else 3) if b else "--"          # noqa: E731
            rows.append([name if last is None or last[0] != what else "", "%g" % (100 * p) if last != (what, p) else "", str(d), sci(r["P"], 2), pm(r["P over memory"], r["P over memory.se"], 2) if "P over memory" in r else "--"]
                        + [pm(r["W/P"][k], r["W/P.se"][k], 2) for k in i] + [pm(r["mean"][k], r["mean.se"][k], 3) for k in i] + [pm(r["correlated/P"][i[2]], r["correlated/P.se"][i[2]], 3), both("worst"), both("correlated")])
            last = (what, p)
    table("jointmeasurement", r"The check for an operation between two logical qubits. Two patches of distance $d$ are apart for $d$ rounds, joined for $d$ rounds and apart for $d$ rounds, with the gates and the noise of circuit B; the outcome of the join is $\bar Z_1\bar Z_2$. $P$: error rate of matching for this bit in the whole operation, also over that of a memory with $d$ rounds. $W$, $B$: the worst and the all-knowing decoder behind the check with margin $g$. Then errors over $P$ of correlated matching behind the check with $g=3$, and of the worst decoder and of correlated matching behind two checks with the margins 9 and 3. Critical runs, drawn for each point. Standard errors of the last digits in brackets.",
          "lrr" + "l" * 11, [r" & noise & & & over & \multicolumn{3}{c}{$W/P$, $g=$} & \multicolumn{3}{c}{$\sqrt{WB}/P$, $g=$} & correlated, & \multicolumn{2}{c}{two checks}",
                            r"bit & (\%) & $d$ & $P$ & memory & 1 & 2 & 3 & 1 & 2 & 3 & one check & worst & correlated"], rows)


def two_main():
    """the table of the main text on two checks: errors over those of matching, from paper/values.json"""
    v = j("paper", "values.json")
    ds, rows, error = (5, 9, 13, 17, 21, 25), [], {"networks": [], "small": [], "large": []}

    def row(name, key, group=None):
        cells = []
        for d in ds:
            k = key % d
            if k not in v:
                cells.append("--")
                continue
            digits = 2 if 1 < v[k] < 1.1 else max(0, 1 - math.floor(math.log10(v[k])))        # two figures
            cells.append(r"\val{%s}{%.*f}" % (k, digits, v[k]))
            error[group or ("small" if d <= 13 else "large")].append(v[k + ".se"] / v[k])
        rows.append(r"\quad %s & " % name + " & ".join(cells) + r" \\")
    title = lambda s: rows.append(r"\multicolumn{7}{@{}l}{%s} \\" % s)                      # noqa: E731
    title(r"worst decoder, behind both checks")
    for c, p in (("A", "0.05"), ("A", "0.1"), ("B", "0.05"), ("B", "0.1"), ("B", "0.2")):
        row(r"%s, %s\,\%%" % (c, p), "two.%s.p%s.d%%d.worst" % (c, p))
    title(r"behind both checks, circuit A, 0.1\,\%")
    row("Fast", "nets.d%d.fast", "networks")
    row("Accurate", "nets.d%d.accurate", "networks")
    row("correlated matching", "two.A.p0.1.d%d.correlated")
    row("sign of $J$", "two.A.p0.1.d%d.sign")
    row("best possible", "best.A.p0.1.d%d.two.G9.g3")
    row("all-knowing", "two.A.p0.1.d%d.best")
    title(r"without a check, circuit A, 0.1\,\%")
    row("correlated matching", "two.A.p0.1.d%d.correlated.alone")
    row("sign of $J$", "two.A.p0.1.d%d.sign.alone")
    pc = lambda x: "%.0f" % math.ceil(100 * x)                                                # noqa: E731
    t = [r"\begin{table}[t]",
         r"\caption{\label{tab:two}Two checks, with the margin 9 for the gap $D$ outside and 3 for the joint gap $J$ inside. Errors in drawn runs with $d$ rounds, divided by those of matching. Standard errors: at most %s\,\%% of the values up to $d=13$, %s\,\%% beyond, and %s to %s\,\%% for the networks. More in Sec.~S5 of \SM.}" % (
             pc(max(error["small"])), pc(max(error["large"])), pc(min(error["networks"])), pc(max(error["networks"]))),
         r"\footnotesize", r"\begin{ruledtabular}", r"\begin{tabular}{@{}l" + "c" * len(ds) + "@{}}", "$d$ & " + " & ".join(map(str, ds)) + r" \\", r"\hline"] + rows + [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table}", ""]
    open(os.path.join(OUT, "twomain.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(t))
    DONE.append(("twomain", len(rows)))


def recorded_checks():
    """two checks on the recorded runs of a processor (processors/two_recorded.json)"""
    D = night("two_recorded.json")
    if not D:
        return waits("recordedtwo")
    rows = []
    for r in sorted((r for r in D if r["tag"] in ("d5rl", "d5ev", "d7", "dq")), key=lambda r: (r["d"], r["tag"] != "d5rl", r["cycles"])):
        a = r["alone"]
        line = [str(r["d"]), str(r["cycles"]), num(r["runs"]) + {"d5rl": " (odd)", "d5ev": " (even)"}.get(r["tag"], ""), num(r["matching"])] + [num(a[k]) for k in ("joint", "corr_rl", "harmony_rl", "odds")]
        for g in ("G9 g3", "G9 g1"):
            b = r["behind"][g]
            line += ["%.1f" % (100 * b["open"]), num(b["worst"]), num(b["all-knowing"]), num(b["decoders"]["corr_rl"]), num(b["decoders"]["odds"])]
        rows.append(line)
    table("recordedtwo", r"Two checks on the recorded runs of the larger processor of 2024: numbers of wrong answers. Alone: matching with fixed weights, the sign of the joint gap, correlated matching, the ensemble of matchings, and the sign of the exact odds. "
          r"Behind the outer check with $D$ and the margin 9 and the inner one with $J$ and the margin 3 or 1: open runs in per cent, the worst and the all-knowing decoder, correlated matching and the exact odds.", "rrl" + "r" * 15,
          [r" & & & \multicolumn{5}{c}{alone} & \multicolumn{5}{c}{margins 9 and 3} & \multicolumn{5}{c}{margins 9 and 1}",
           r"$d$ & cycles & runs & matching & $J$ & corr. & ens. & odds & open & worst & all-kn. & corr. & odds & open & worst & all-kn. & corr. & odds"], rows)


def steep():
    """how the proven sums grow if all faults are likelier than the check assumes (processors/rates_up.json)"""
    D = night("rates_up.json")
    if not D:
        return waits("steep")
    rows, last = [], None
    for r in D:
        c = CIRCUIT[r["code"]]
        if last and last != c:
            rows.append(None)
        rows.append([c if c != last else "", str(r["d"]), "%.2f" % r["faults"]] + ["%.3g" % r["factor"][k] for k in ("1.05", "1.1", "1.2", "1.5", "2")])
        last = c
    table("steep", r"How steep the proven sums are. Experiments with $T=d$ layers of detectors at 0.1\,\% noise, margin 3. ``Faults'': mean number of faults on a path of the list, weighted with the probabilities of the paths. Then the factor by which the sum grows if every fault is "
          r"1.05 to 2 times as likely as the check assumes and its weights stay.", "lrr" + "r" * 5, [r" & & & \multicolumn{5}{c}{rates times}", r"circuit & $d$ & faults & 1.05 & 1.1 & 1.2 & 1.5 & 2"], rows)


def now():
    """one check and two checks at the noise of present machines, by plain counting (processors/now_read.py)"""
    f_ = os.path.join(ROOT, "processors", "now_read.json")
    if not os.path.exists(f_):
        return waits("now")
    rows, last = [], None
    for r in sorted(json.load(open(f_, encoding="utf-8")), key=lambda r: (("ours", "stim", "si1000").index(r["code"]), r["p"], r["d"])):
        what = r"%s, %g\,\%%" % ({"ours": "A", "stim": "B", "si1000": "SI1000"}[r["code"]], 100 * r["p"])
        if last not in (None, what):
            rows.append(None)
        rows.append([what if what != last else "", str(r["d"]), num(r["runs"]), num(round(r["matching"])), pm(*r["root"]), pm(*r["two 3"]), pm(*r["two 1"]), f(r["lead"], 2), pm(*r["rule"]["2"])])
        last = what
    table("now", r"At the noise of present machines: ordinary simulated runs, plain counts. $P$: errors of matching. One check with $g=3$: $\sqrt{WB}/P$. Two checks with the margins 9 and 3 and 9 and 1: errors of the worst decoder over those of matching. "
          r"Last two columns: the lead $r$ of the inner judge, Eq.~(\ref{M-eq:margin}), and the errors of the worst decoder over those of matching if it is heard up to odds of $r^2$. Circuits A and B, and SI1000 with $d$ rounds.", "lrrrlllrl",
          r"noise & $d$ & runs & $P$ & one check & 9 and 3 & 9 and 1 & $r$ & odds $r^2$", rows)


def yardstick():
    """the rule with correlated matching as the yardstick and the odds from all explanations as the judge (processors/rule_any.py)"""
    f_ = os.path.join(ROOT, "processors", "rule_any.json")
    if not os.path.exists(f_):
        return waits("yardstick")
    R = json.load(open(f_, encoding="utf-8"))
    X = {(r["code"], r["p"], r["d"]): r for r in R if r["from"] == "drawn"}
    D, rows = sorted({k[2] for k in X}), []
    for code, name in (("ours", "A"), ("stim", "B")):
        for p in (.0005, .001, .002):
            q = [X.get((code, p, d)) for d in D]
            rows.append([r"%s, %g\,\%%" % (name, 100 * p)] + [pm(*r["worst over correlated"]) + r" [%.1f]" % r["odds"] if r else "--" for r in q])
            rows.append([r"\quad if $|J|\le4$"] + [pm(*r["quick"]["worst over correlated"]) + r" [%s]" % sci(1 / r["quick"]["sums needed"], 0) if r else "--" for r in q])
    table("yardstick", r"The worst decoder behind two checks against correlated matching. Outer margin $G=9$; the inner judge is the logarithm of the odds from all explanations, and its margin is $g_R$. Errors of the worst decoder over those of correlated matching, "
          r"critical runs of the circuits A and B; in brackets the odds $e^{g_R}$ up to which a decoder is heard. "
          r"Second lines: the odds are computed only where $|J|\le4$, elsewhere the sign of $J$ stands; in brackets the number of experiments in which they are needed once.", "l" + "l" * len(D), " & ".join(["noise"] + ["$d=%d$" % d for d in D]), rows)
    name = {"d5ev": "5, second set", "d5rl": "5, first set", "d5si": "5, first set, standard model", "dq": "7, 10 cycles", "d7": "7, 13 cycles", "dq30": "7, 30 cycles"}
    Q = sorted((r for r in R if r["from"] == "recorded"), key=lambda r: (r["d"], r["tag"] if r["d"] == 5 else "", r["cycles"]))
    two = lambda y: "%.2f, %.2f" % tuple(y) if y else "--"                                                                         # noqa: E731
    table("yardrec", r"The same with five sets of recorded runs of the larger processor of 2024, one of them with two noise models. $P_X$, $P_R$: errors of the odds and of correlated matching in the same runs. Worst decoder over correlated matching and over matching with fixed weights; all-knowing decoder over the odds. "
          r"Libra: its errors over those of correlated matching, alone and behind the two checks. Last column: worst decoder over correlated matching if the odds are computed only where $|J|\le4$, and in how many runs they are needed once.",
          "lrrllllll", r"distance & $P_X$ & $P_R$ & $e^{g_R}$ & worst$/P_R$ & worst$/P$ & all-knowing$/P_X$ & Libra & if $|J|\le4$",
          [[name[r["tag"] + ("30" if r["cycles"] == 30 else "")], num(round(r["judge"])), num(round(r["correlated"])), f(r["odds"], 2), pm(*r["worst over correlated"]), f(r["worst over matching"], 2), pm(*r["all-knowing over judge"]), two(r["decoders"].get("libra_rl")), pm(*r["quick"]["worst over correlated"]) + " [%.0f]" % (1 / r["quick"]["sums needed"])] for r in Q])


def rates():
    """the guarantee if all faults are likelier than the check assumes (theory/other_rates.py)"""
    f_ = os.path.join(ROOT, "theory", "bound", "other_rates.jsonl")
    if not os.path.exists(f_):
        return waits("rates")
    Q = {}
    for r in map(json.loads, open(f_, encoding="utf-8")):
        if r["correlated"] and r["p"] == .001:
            for g in ("3.0", "9.0", "10.0"):
                Q.setdefault((r["f"], g), {}).setdefault(r["d"], {})[r["basis"]] = r["correlated"][g]["paths"] + r["correlated"][g]["rest"]
    v = j("paper", "values.json")
    for g in ("3", "10"):
        for d in range(23, 37, 2):
            z = {b: v["any.p0.1.d%d.%s.g%s" % (d, b, g)] for b in "XZ" if "any.p0.1.d%d.%s.g%s" % (d, b, g) in v}
            if len(z) == 2:
                Q.setdefault((1, g + ".0"), {}).setdefault(d, z)
    rows = []
    for f in (1, 1.1, 1.2, 1.5):
        row = ["%g" % f]
        for g in ("3.0", "10.0"):
            q = {d: max(z.values()) for d, z in Q.get((f, g), {}).items() if len(z) == 2}
            good = [d for d in q if q[d] < 1e-12]
            d = min(good) if good else None
            row += [str(d), sci(q[d]), sci(q[d - 2]) if d - 2 in q else "--"] if good else ["--", "--", "--"]
        rows.append(row)
    table("rates", r"The guarantee if all faults are likelier than the check assumes. Circuit A, weights of the certificate for 0.1\,\%. For the margins 3 and 10: the smallest odd distance at which the sum over the list, divided by the number of layers, "
          r"is below $10^{-12}$ in both bases, the sum there, and the sum at the next smaller distance.", "lrllrll", [r"rates & \multicolumn{3}{c}{margin 3} & \multicolumn{3}{c}{margin 10}", r"times & $d$ & sum & before & $d$ & sum & before"], rows)


def reach():
    """the decoder in three steps on ordinary runs (processors/reach_read.json: rb_reach.json of law-reach-b)"""
    f_ = os.environ.get("LAW_REACH", os.path.join(ROOT, "processors", "reach_read.json"))
    if not os.path.exists(f_):
        return waits("reach")
    R = json.load(open(f_, encoding="utf-8"))["points"]
    W = {(r["code"], r["basis"], r["p"], r["d"]): r for r in night("limit_worth.json") or []}
    rows, last = [], None
    for r in R:
        e, n = r["errors"], r["runs"]
        us = {k: 1e6 * x / n / r["T"] for k, x in r["seconds"].items()}
        own = sum(x for k, x in us.items() if k != "correlated")
        w = W.get((r["code"], r["basis"], r["p"], r["d"]))
        if last is not None and last != r["p"]:
            rows.append(None)
        rows.append(["%g" % (100 * r["p"]) if last != r["p"] else "", str(r["d"]), num(n)] + [num(x) for x in e] + [sci(e[3] / n, 2) if e[3] else "--", "%.0f" % (100 / math.sqrt(e[3])) if e[3] else "--", sci(w["best"], 2) if w else "--",
                                                                                                                       "%.2g" % (r["steps"][0] / n), "%.2g" % (r["steps"][1] / n), f(own, 1), f(us["correlated"], 1)])
        last = r["p"]
    table("reach", r"A decoder at the limit, on ordinary runs of circuit B, basis $Z$, $d$ rounds. Errors of matching, of correlated matching, of the sign of the joint gap (asked where $D<13$) and of the decoder in three steps, in the same runs; its error rate with the "
          r"statistical error, and the lowest possible one from critical runs (Table~\ref{stab:limit}). Asked: share of the runs in which the joint gap and the exact odds were needed. Time: mean per round in microseconds, one core, for all three steps and for correlated matching.",
          "rrr" + "r" * 4 + "lrl" + "llrr",
          [r"noise & & & \multicolumn{4}{c}{errors} & \multicolumn{2}{c}{three steps} & lowest & \multicolumn{2}{c}{asked} & \multicolumn{2}{c}{time}",
           r"(\%) & $d$ & runs & matching & correlated & sign of $J$ & three steps & error rate & (\%) & possible & $J$ & $L$ & all & correlated"], rows)


def device():
    """exact odds of the public runs of a processor (device_odds.json)"""
    D = night("device_odds.json")
    if not D:
        return waits("device")
    rows, last = [], None
    pick = lambda d, *w: next((d[k] for a in w for k in sorted(d) if k.startswith(a)), None)                                    # noqa: E731
    again = {k + " ": r for k, r in ((night("device_odds_second.json") or {"groups": {}})["groups"]).items()}                     # a second calculation for the runs with 13 cycles
    for k, r in sorted(list(D["groups"].items()) + list(again.items()), key=lambda x: (int(re.match(r"d=(\d+)", x[0]).group(1)), int((re.search(r"(\d+) cycles", x[0]) or [0, 0])[1]))):
        m = re.match(r"d=(\d+) (\d+) cycles (\w+) (\w+) ?$", k)
        if not m:
            continue
        d, c, prior, half_ = m.groups()
        early = all(f.startswith("dq_") for f in r["files"])                             # these sums stop once |L| is beyond 2.5 for good: the sign is sure, the value is not
        if last and last != d:
            rows.append(None)
        s = r.get("slope 1-4")
        dep = {a: b for a, b in r["deposited"].items() if not a.endswith("_si") or prior == "si"}
        rows.append([d, c, "own" if prior == "rl" else "standard", num(r["runs"]) + {"odd": " (odd)", "even": " (even)", "all": ""}[half_] + (" (again)" if k.endswith(" ") else ""), num(r["matching"]), num(pick(dep, "corr")), num(pick(dep, "harmony")), num(pick(dep, "libra")), num(r["joint"]),
                     num(r["odds"]), pm(s[0], s[1], 2) if s and not early else "--"] + [pm(r["law"][g]["root"][0], r["law"][g]["root"][1], 3) if g != "3" or not early else "--" for g in ("1", "2", "3")])
        last = d
    table("device", r"Exact odds of recorded runs, larger processor of 2024, both bases and all places together. Noise model: that of the owners, fitted for correlated matching, or their standard one. Errors in the same runs of matching, of the deposited decoders (correlated matching, "
          r"the ensemble of matchings and the most accurate one), of the sign of the joint gap, and of the sign of $L$. Slope: logit of the share of right signs per unit of $L$, "
          r"for $|L|$ from 1 to 4; for exact odds it is one. Last: the square-root law for a check with $L$. Dash: the sums of these runs stopped as soon as it was sure that $|L|>2.5$. ``Again'': a second calculation.", "rrlr" + "r" * 6 + "llll",
          [r" & & noise & & & \multicolumn{3}{c}{deposited} & & & & \multicolumn{3}{c}{$\sqrt{WB}/P$, $g=$}",
           r"$d$ & cycles & model & runs & matching & correlated & ensemble & best & sign of $J$ & sign of $L$ & slope & 1 & 2 & 3"], rows)


def ties():
    """what a decoder loses, counted, and from the runs in which its gap is a tie (processors/tie_law.py, tie_device.py)"""
    X, E, Z, Y = (night(n) for n in ("tie_law.json", "tie_law_even.json", "tie_law_zero.json", "tie_device.json"))
    if not (X and E and Z and Y):
        return waits("ties")
    rows, last, V = [], [None, None], json.load(open(os.path.join(HERE, "..", "results", "values.json"), encoding="utf-8"))
    for part in (X, E, Z):
        if part is not X:
            rows.append(None)
            last = [None, None]
        for r in sorted(part, key=lambda r: (r["code"], r["basis"], r["p"], r["d"])):
            c = "%s, $%s$" % (CIRCUIT[r["code"]], r["basis"])
            if last[0] not in (None, c) and part is X:
                rows.append(None)
            a, b = r["joint"], r["matching"]
            if part is Z:                                                            # corrected to the limit (values.py, near_zero)
                f0 = 1 + V.get("zero.%s.%s.d%d.low" % (CIRCUIT[r["code"]], r["basis"], r["d"]), 0.0)
                a, b = ({**q, "loss": q["loss"] * f0, "se": q["se"] * f0} for q in (a, b))
            rows.append([c if last[0] != c else "", ("$10^{-4}$" if part is Z else "%g" % (100 * r["p"])) if last != [c, r["p"]] else "", str(r["d"]), num(a["tie"]["runs"]), pm(a["loss"], a["se"], 2), pm(a["tie"]["loss"], a["tie"]["se"], 2), f(a["tie"]["s2"]),
                         num(b["tie"]["runs"]) if b["tie"] else "--", pm(b["loss"], b["se"], 2 if b["loss"] < 30 else 1), pm(b["tie"]["loss"], b["tie"]["se"], 2 if b["loss"] < 30 else 1) if b["tie"] else "--"])
            last = [c, r["p"]]
    rows.append(None)
    NAME = {"d7 r013": ("own", 7, "13 cycles"), "d5 r010 rl": ("own, odd runs", 5, "10 cycles"), "d5 r010 rl even": ("own, even runs", 5, ""), "d5 r010 si": ("standard, odd runs", 5, "")}
    for k, r in Y["sets"].items():
        n, d, c = NAME[k]
        rows.append(["processor, " + n, c, str(d), num(r["J"]["ties"]), pm(r["J"]["counted"], r["J"]["counted.se"], 2), pm(r["J"]["loss"], r["J"]["se"], 2), "--", num(r["D"]["ties"]), pm(r["D"]["counted"], r["D"]["counted.se"], 2), pm(r["D"]["loss"], r["D"]["se"], 2)])
    table("ties", r"Undecided runs tell what a decoder loses, Eq.~(\ref{eq:ties}). Errors over those of the sign of the exact gap: from all runs that are lost (``counted''), and from the runs in which the decoder's own gap is a tie, $|J|\le\frac12$ and "
          r"$|D|\le\frac14$ ($\frac12$ on the processor), whatever their truth is. $s^2$: mean square of $L$ at a tie of $J$, weighted as in the law. Circuits A and B as in Table~\ref{stab:limit}; then even distances; then $p=10^{-6}$, where the law "
          r"does not hold (counted losses as in Table~\ref{stab:zero}); last, recorded runs of the larger processor of 2024 with the exact odds of the noise model that is named (``own'': that of the owners).", "lrrrllrrll",
          [r" & noise & & \multicolumn{4}{c}{sign of $J$} & \multicolumn{3}{c}{matching}", r"circuit & (\%) & $d$ & ties & counted & from ties & $s^2$ & ties & counted & from ties"], rows, stretch=".80")


def failures():
    """what the failures of decoders say about the limit: in simulated noise (processors/failures_check.json) and on a processor (device_odds.json)"""
    C, D = night("failures_check.json"), night("device_odds.json")
    if not C or not D:
        return waits("failures")
    n, rows = C["runs"], [["simulated, $d=%d$, %g\\,\\%%, %s runs" % (C["d"], 100 * C["p"], num(C["runs"])), "", "", ""]]
    for r in C["rows"]:
        rows.append(["", r["decoder"], num(r["failures"]), "%.0f(%.0f)" % (n * r["limit"], n * r["limit.se"])])
    rows.append(["", "the best possible decoder, counted", num(C["counted"]), ""])
    NAME = {"matching": "matching", "joint": "sign of the joint gap", "corr_rl": "correlated matching, model of the owners", "corr_si": "correlated matching, standard model", "harmony_rl": "ensemble, model of the owners",
            "harmony_si": "ensemble, standard model", "libra_rl": "Libra, model of the owners"}
    for k, name in (("d=5 rl all", "processor, $d=5$, 10 cycles, %s runs"), ("d=7 13 cycles rl all", "processor, $d=7$, 13 cycles, %s runs")):
        g = D["groups"].get(k)
        if not g:
            continue
        e = {"matching": g["matching"], "joint": g["joint"], **g["deposited"]}
        rows += [None, [name % num(g["runs"]), "", "", ""]]
        for a in sorted(g["limit from failures"], key=lambda a: -e[a]):
            x, dx = g["limit from failures"][a]
            rows.append(["", NAME.get(a, a.replace("_", " ")), num(e[a]), "%s(%.0f)" % (num(round(x)), dx)])
        rows.append(["", "the odds of all runs", "", num(round(g["expected"]))])
        rows.append(["", "the sign of $L$, counted", num(g["odds"]), ""])
    table("failures", r"The limit, read off the failures of different decoders. Last column: sum of $\min(1,e^{-L})$ over the failures, Eq.~(\ref{M-eq:unavoidable}), as a number of errors in all runs, with its standard error. In simulated noise all decoders tell the same limit, "
          r"good ones and bad ones. On the processor they do not, because the noise model from which $L$ is computed is not exactly that of the machine.", "llrr", "runs & decoder & failures & limit told by them", rows)


def learned():
    """recorded runs with a noise model learned from the events (processors/device_learn_read.py)"""
    X = night("device_learn.json")
    if not X:
        return waits("learned")
    G, rows, last = X["groups"], [], None
    for k, g in sorted(((tuple(map(int, re.match(r"d=(\d+) (\d+) cycles$", k).groups())), g) for k, g in G.items() if re.match(r"d=\d+ \d+ cycles$", k)), key=lambda q: q[0]):
        if last and last != k[0]:
            rows.append(None)
        dep = g["deposited"]
        z = [v[0] for v in g["limit from failures"].values()]
        old = g.get("old")
        rows.append([str(k[0]), str(k[1]), num(g["runs"]), num(g["matching"])] + [num(dep[a]) if a in dep else "--" for a in ("corr_rl", "harmony_rl", "libra_rl")] +
                    [num(old["deposited noise"]) if old and old["runs"] > .97 * g["runs"] else "--", num(g["joint"]), num(g["odds"]), num(g["expected"]), "%s--%s" % (num(min(z)), num(max(z))), pm(*g["slope 1-4"], 2) if "slope 1-4" in g else "--"])
        last = k[0]
    per = X.get("per cycle", {}).get("d=7")
    if per:
        r = per["per cent for a cycle"]
        cell = lambda a: pm(*r[a]["mean"], 4) if a in r else "--"                                                           # noqa: E731
        rows += [None, ["7", r"\multicolumn{3}{l}{for one cycle, in \%}"] + [cell(a) for a in ("corr_rl", "harmony_rl", "libra_rl")] + ["--", "--", cell("ours"), "--", "--", "--"]]
    table("learned", r"Recorded runs of the larger processor of 2024 with a noise model that was learned from the events of the other half of the runs; both bases and all places together. Errors in the same runs of matching, of the deposited decoders (correlated "
          r"matching, an ensemble of matchings, Libra), of the sign of $L$ with the noise model of the owners, and, with the learned noise, of the sign of the joint gap and of $L$ (of $J$ in the few runs whose sum did not end). Then the errors that the odds "
          r"expect, the limits that the failures of the other decoders tell, Eq.~(\ref{M-eq:unavoidable}), and the logit of the share of right signs per unit of $L$. Last line: error for one cycle from all lengths, $\ln(1-2P)$ against the number of cycles.",
          "rrrrrrrrrrrrr",
          [r" & & & & \multicolumn{3}{c}{deposited} & owners' & \multicolumn{5}{c}{learned noise}",
           r"$d$ & cycles & runs & matching & correlated & ensemble & Libra & sign of $L$ & sign of $J$ & sign of $L$ & expected & limits & slope"], rows)


def margin():
    """how far a decoder may be heard behind two checks: the worst decoder over matching at odds of r, r^2, r^3 (processors/rule_margin.py)"""
    R = [r for r in j("processors", "rule_margin.json") if r["G"] == 9]
    if not R:
        return waits("margin")
    name = {"d5ev": "5, second set", "d5rl": "5, first set", "d5si": "5, first set, standard model", "dq": "7, 10 cycles", "d7": "7, 13 cycles", "dq30": "7, 30 cycles"}
    cells = lambda r: [f(r["lead"], 2 if r["lead"] < 10 else 1 if r["lead"] < 100 else 0), f(r["g0"], 2)] + [pm(r["worst"][s], r["worst se"][s]) for s in "123"]                 # noqa: E731
    rows = []
    for code, p, what in (("ours", .001, r"A, 0.1\,\%"), ("ours", .0005, r"A, 0.05\,\%"), ("stim", .001, r"B, 0.1\,\%")):
        S = sorted((r for r in R if r["from"] == "drawn" and r["code"] == code and abs(r["p"] - p) < 1e-9), key=lambda r: r["d"])
        S = [r for r in S if r["d"] % 4 == 1 or r["d"] == S[-1]["d"]]
        rows += [[what if k == 0 else "", str(r["d"])] + cells(r) for k, r in enumerate(S)] + [None]
    S = sorted((r for r in R if r["from"] == "recorded"), key=lambda r: (r["d"], r["tag"] if r["d"] == 5 else "", r["cycles"]))
    rows += [["recorded" if k == 0 else "", name[r["tag"] + ("30" if r["cycles"] == 30 else "")]] + cells(r) for k, r in enumerate(S)]
    table("margin", r"How far an unknown decoder may be heard. $r$: lead of the inner judge, Eq.~(\ref{M-eq:margin}), for the outer margin $G=9$; $g_0=2\ln r$. Then the errors of the worst decoder over those of matching, if the inner check lets it speak up to odds "
          r"of $r$, $r^2$ and $r^3$. Drawn runs of the circuits A and B, and recorded runs of the larger processor of 2024 with the noise model that the owners had optimized: two sets of 200\,000 runs with 10 cycles at $d=5$, the first one also with the standard noise model, and three of 100\,000 runs at $d=7$.", "llrrlll",
          r"noise & distance & $r$ & $g_0$ & odds $r$ & odds $r^2$ & odds $r^3$", rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    for part in (margin, now, yardstick, rates, proofs, certificate, joint_certificates, grid_certificates, sums, long_rows, concatenated, closed, whole, law, circle, alike, blind, seven, ladder, spoiled, drawn, on_critical, window, tail, ensemble, known, behind, networks, levels, places, color, front, limit, limit_law, any_noise, almost_no_noise, doubtful, published, search, savings, qubits, two_checks, joint_measurement, two_main, recorded_checks, steep, reach, ties, device, failures, learned):
        part()
    for n, k in DONE:
        print("%-14s %3d rows" % (n, k))


if __name__ == "__main__":
    main()
