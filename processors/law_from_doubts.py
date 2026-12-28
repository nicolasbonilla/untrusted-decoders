#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
law_from_doubts.py -- the law on processors, read from the histograms in doubts.jsonl.gz.  Nothing but the Python language is needed.

    python law_from_doubts.py                   the test at the edge of the margin (y against the square root of x), the price at margin 3 and the curve of one more qubit, record by record
    python law_from_doubts.py --decoders        published decoders alone and behind the check with margin 3 (the tables of Sec. S6)
    python law_from_doubts.py --plain           the first table with the weights of the noise model alone: another check, the same law
    python law_from_doubts.py --compare         compares every count with the stored results of the programs that read the runs themselves

What is computed.  D is the doubt with a sign, positive where the reference is right.  With K = Pr(|D| > g) and S = E[sign D; |D| > g] a run of several places loses, per run,
    M = -ln S(0) / 2  (reference),   H = -ln(K S / S(0)) / 2  (what the worst decoder adds),   G = -ln(K S(0) / S) / 2  (what the best one removes);
these numbers add up over independent places (Theorem S7), so they are summed over the experiments of a set.  y = H / G are the odds among all open places, x = dH / dG the odds at the
edge of the margin.  The law: y = sqrt(x), and one more qubit with error rate p leaves 2 sqrt(p (1 - p)) of the errors.  The curve of one more qubit is that of pieces of d cycles
(place_curve.py); it is divided by this half circle and by Eq. (probit) of the paper, which knows the error rate of such a piece and nothing else.
"""
import collections
import gzip
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PS = (.4, .3, .2, .1, .05)


def experiments(path=os.path.join(HERE, "doubts.jsonl.gz")):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for z in f:
            yield json.loads(z)


def upto(h, g):
    """runs with |D| <= g, g a multiple of 1/4"""
    return sum(h[:int(round(4 * g)) + 1])


def add(a, b):
    n = max(len(a), len(b))
    return [x + y for x, y in zip(a + [0] * (n - len(a)), b + [0] * (n - len(b)))]


def costs(right, wrong, g):
    """(H, G) at the margin g, and M"""
    n = sum(right) + sum(wrong)
    S0 = (sum(right) - right[0] - sum(wrong) + wrong[0]) / n
    if g is None:
        return None, None, -.5 * math.log(S0)
    r, w = sum(right) - upto(right, g), sum(wrong) - upto(wrong, g)
    K, S = (r + w) / n, (r - w) / n
    return -.5 * math.log(K * S / S0), -.5 * math.log(K * S0 / S), -.5 * math.log(S0)


def sets(plain=False):
    """{(record, d): {(circuit or place group, cycles, sample): [right, wrong, runs]}}; experiments with the same distance, circuit and number of cycles form one group"""
    out = collections.OrderedDict()
    for r in experiments():
        h = r.get("plain") if plain else (r["right"], r["wrong"])
        if h is None or r["record"].endswith("stability"):
            continue
        x = r["experiment"].split("_")
        kind = x[1] if r["record"] == "2024 dynamic" else x[0] + x[1] if r["record"] == "2024 color code" else ""
        q = out.setdefault((r["record"], r["d"]), collections.OrderedDict()).setdefault((kind, r["cycles"], r.get("sample", 0) if r["record"] == "2024 test" else 0), [[], [], 0])
        q[0], q[1], q[2] = add(q[0], h[0]), add(q[1], h[1]), q[2] + r["shots"]
    return out


def law(groups):
    """sums over the groups whose reference errs in less than 45 per cent of the runs"""
    good = {k: v for k, v in groups.items() if 200 <= (sum(v[1]) - v[1][0] + (v[0][0] + v[1][0]) / 2) <= .45 * v[2]}
    out = {"groups": len(good), "left out": len(groups) - len(good), "runs": sum(v[2] for v in good.values())}
    M = out["M"] = sum(costs(v[0], v[1], None)[2] for v in good.values())
    C = {}
    for k in range(0, 37):                                                                               # margins 0, 1/4, ..., 9 as far as closed runs of both kinds are left
        try:
            q = [costs(v[0], v[1], k / 4) for v in good.values()]
        except ValueError:
            break
        C[k] = (sum(x[0] for x in q), sum(x[1] for x in q))
    out["test"] = {}
    for g in range(1, 6):
        if 4 * g + 2 in C:
            (h0, g0), (h1, g1), (h, b) = C[4 * g - 2], C[4 * g + 2], C[4 * g]
            x, y = (h1 - h0) / (g1 - g0), h / b
            out["test"][g] = (y / math.sqrt(x), x)
    out["worst"], out["best"] = [{g: 1 + s * C[4 * g][i] / M for g in range(1, 6) if 4 * g in C} for i, s in ((0, 1), (1, -1))]
    out["circle"] = [min((1 - p) * (1 - b / M) + p * (1 + h / M) for h, b in C.values()) / (2 * math.sqrt(p * (1 - p))) for p in PS]
    return out


def behind(r, name, g=3.0):
    """errors of a decoder alone, behind the check, and the runs in which the two differ"""
    both, only = r["decoders"][name]
    alone = sum(both) + sum(only)
    repairs, spoils = sum(only) - upto(only, g), (sum(r["wrong"]) - upto(r["wrong"], g)) - (sum(both) - upto(both, g))
    return alone, alone - repairs + spoils, repairs + spoils


def main(a):
    if "--compare" in a:
        return compare()
    if "--decoders" in a:
        T = collections.OrderedDict()
        for r in experiments():
            c = r["cycles"] if r["record"] == "2024" else "all"
            for n in r["decoders"]:
                q = T.setdefault((r["record"], r["d"], c), collections.OrderedDict()).setdefault(n, [0] * 5)
                x = behind(r, n)
                for i, y in enumerate((r["shots"], sum(r["wrong"])) + x):
                    q[i] += y
        for (rec, d, c), D in sorted(T.items(), key=lambda z: (z[0][0], z[0][1], str(z[0][2]).zfill(4))):
            print("\n%s, d = %d, cycles: %s" % (rec, d, c))
            for n, (N, ref, alone, check, moved) in D.items():
                print("    %-24s %9d runs   reference %8d   alone %8d   behind the check %8d   ratio %.4f +- %.4f" % (n, N, ref, alone, check, check / alone, 1.96 * math.sqrt(moved) / alone))
        return 0
    from place_curve import curve
    print("%-22s %3s %6s %10s | y / sqrt(x) at margin 1 to 5          | odds x at the edge             | price at margin 3 | one more qubit, p = %s: over the half circle; over Eq. (probit)" % ("record", "d", "groups", "runs", " ".join("%g" % p for p in PS)))
    for (rec, d), G in sets("--plain" in a).items():
        r = law(G)
        t = [r["test"].get(g) for g in range(1, 6)]
        q = curve([(v[0], v[1], k[1] / d, v[2]) for k, v in G.items() if 200 <= (sum(v[1]) - v[1][0] + (v[0][0] + v[1][0]) / 2) <= .45 * v[2]])
        print("%-22s %3d %6d %10d | %s | %s |   %5.2f   %5.3f   | %s" % (rec, d, r["groups"], r["runs"], " ".join("%6.3f" % x[0] if x else "   -  " for x in t), " ".join("%5.1f" % x[1] if x else "  -  " for x in t),
                                                                        r["worst"].get(3, float("nan")), r["best"].get(3, float("nan")), "%s; %s" % (" ".join("%.3f" % x for x in q[0]), " ".join("%.3f" % (x / y) for x, y in zip(q[0], q[1])))))
    return 0


def compare():
    """every count of open_shots.json, fourth_processor.json and colour_law.json again from the histograms"""
    def load(f):
        return json.load(open(os.path.join(HERE, f), encoding="utf-8"))
    n = bad = 0

    def same(a, b, what):
        nonlocal n, bad
        n += 1
        if abs(a - b) > 1e-9 * max(1, abs(a)):
            bad += 1
            print("different:", what, a, b)
    NAME = {"2024": "willow", "2024 dynamic": "dyn", "other maker": "ibm", "other maker, stability": "ibm stability", "2022": "syc"}
    cells = collections.defaultdict(list)
    for r in experiments():
        if r["record"] in NAME:
            cells["|".join((NAME[r["record"]], str(r["d"]), str(r["cycles"]), r["experiment"].split("_")[1] if r["record"] == "2024 dynamic" else ""))].append(r)
        elif r["record"] == "2024 test":
            cells["%02d d%d c%d" % (r["sample"], r["d"], r["cycles"])].append(r)
        else:
            cells["color %s" % " ".join(r["experiment"].split("_")[:1] + r["experiment"].split("_")[-2:-1] + ["c%d" % r["cycles"]])].append(r)
    x = load("open_shots.json")["fine"]
    for k, q in x.items():
        R = cells[k]
        same(sum(r["shots"] for r in R), q["shots"], k), same(sum(sum(r["wrong"]) for r in R), q["reference"], k)
        for g in ("1.0", "2.0", "3.0", "4.0", "5.0", "6.0"):
            o, w = sum(upto(r["right"], float(g)) for r in R), sum(sum(r["wrong"]) for r in R)
            same(w + o, q["worst"][g], k + " worst " + g), same(w - sum(upto(r["wrong"], float(g)) for r in R), q["best"][g], k + " best " + g)
        for a, D in q["decoders"].items():
            z = [behind(r, "matching of the record" if a == "their_matching" else a) for r in R if ("matching of the record" if a == "their_matching" else a) in r["decoders"]]
            same(sum(y[0] for y in z), D["alone"], k + a), same(sum(y[1] for y in z), D["check"]["3.0"]["errors"], k + a), same(sum(y[2] for y in z), D["check"]["3.0"]["repairs"] + D["check"]["3.0"]["spoils"], k + a)
    for f, tag in (("fourth_processor.json", ""), ("colour_law.json", "color ")):
        y = load(f)
        y = y if tag == "" else y["cal"]
        for k, q in y["groups"].items():
            R = cells[tag + k]
            if not R:
                bad += 1
                print("no experiments for", k)
                continue
            ri, wr = [], []
            for r in R:
                ri, wr = add(ri, r["right"]), add(wr, r["wrong"])
            same(sum(ri) + sum(wr), q["shots"], k), same(sum(wr) - wr[0] + (ri[0] + wr[0]) / 2, q["errors"], k)
            for g, c in q["costs"].items():
                h = costs(ri, wr, float(g))
                for i in range(3):
                    n += 1
                    if abs(h[i] - c[i]) > 2e-5:                                                          # one run in 78 million lies exactly at a margin: open here, closed there
                        bad += 1
                        print("different:", k, g, i, h[i], c[i])
    print("%d numbers compared, %d different" % (n, bad))
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
