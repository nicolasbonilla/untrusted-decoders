#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
two_checks_row.py -- the theorem on two checks in long codes: its conditions in the circuit, its numbers in strips of the surface code, on a line of qubits, and its inequality in small random codes.

An outer check reads the events of one kind (kind 1, those that decide the answer), an inner one reads the events of both kinds and knows the exact odds.  Behind the two the worst decoder errs with a probability between
B(G) and B(G) + W'(g): B(G) is the error rate of the all-knowing decoder behind the outer check, W'(g) = Pr(L <= g) that of the worst decoder behind the inner one alone, at most (1 + e^g) times the error rate P' of the best possible decoder.

    python two_checks_row.py random  OUT.json      the inequality for random small codes, by adding up all sets of faults, with wrong tables in the outer check
    python two_checks_row.py line    OUT.json      a line of qubits with independent depolarizing noise and perfect checks: everything in closed form
    python two_checks_row.py tables  OUT.json      the same line with two kinds of qubits in turn and wrong tables in both checks: how wrong may that of the inner one be?
    python two_checks_row.py rows    OUT.json      strips of the surface code with both kinds of detectors: conditions (a), (b), (c)
    python two_checks_row.py strips  OUT.json [runs batches]      the same strips: P, B(G), P', W'(g) from runs drawn near the tie (method of tilted.py)
    python two_checks_row.py perfect OUT.json [runs batches]      strips with depolarizing noise on the qubits and perfect checks, where both kinds of detectors are complete
"""
import json
import math
import sys

import numpy as np

import tilted


# ------------------------------------------------------------------------------------------------------------- the circuit with both kinds of detectors

def circuit(d, m, T, p):
    """the circuit of tilted.py (memory in X, d columns protect the answer, T layers of X detectors) with the detectors of the Z checks from the second round on; kind 1: X checks, kind 2: Z checks"""
    import stim
    c, X = tilted.circuit(d, m, T, p)
    n = c.num_qubits - d * m                                                                # checks of both kinds
    names = {k: tuple(int(v) for v in q[:2]) for k, q in c.get_final_qubit_coordinates().items()}
    out, first = stim.Circuit(), True
    for ins in c.flattened():
        out.append(ins)
        if ins.name == "MR":
            A = [t.value for t in ins.targets_copy()]
            Z = [(k, names[a]) for k, a in enumerate(A) if names[a] not in set(X)]
            if not first:
                for k, q in Z:
                    out.append("DETECTOR", [stim.target_rec(k - n), stim.target_rec(k - 2 * n)], (q[0], q[1], 2))
            first = False
    return out, X


def mechanisms(d, m, T, p, both=True):
    """list of (probability, detectors, flips the answer), sorted along the row, and the place (column, row, time, kind) of every detector"""
    c, X = circuit(d, m, T, p)
    X, place, seen = set(X), {}, {}
    for k, q in c.get_detector_coordinates().items():
        x, y = int(q[0]), int(q[1])
        kind = 1 if (x, y) in X else 2
        t = seen.get((x, y), 0)
        seen[x, y] = t + 1
        place[k] = (x // 2, y // 2, t, kind)
    acc = {}
    for (det, ob), q in tilted.merged(c.detector_error_model()).items():
        det = tuple(v for v in det if both or place[v][3] == 1)
        if det:
            a = acc.get((det, ob), 0.0)
            acc[det, ob] = a * (1 - q) + q * (1 - a)
        else:
            assert not ob
    mech = [(q, list(det), ob) for (det, ob), q in acc.items()]
    mech.sort(key=lambda e: (min(place[k][0] for k in e[1]), 1 - e[2], max(place[k][0] for k in e[1]), sorted(place[k] for k in e[1])))
    return mech, place


# ------------------------------------------------------------------------------------------------------------------------------------ conditions

def rank(rows):
    base = {}
    for v in rows:
        while v:
            h = v.bit_length()
            if h not in base:
                base[h] = v
                break
            v ^= base[h]
    return len(base)


def structure(d, m, T, p, wide=2):
    """(a) and (b) for the row whose groups are `wide` columns wide, cells of 2 `wide` columns.  A mechanism that lies inside one group is split into two independent ones with the same effect, one for the cell on either side
    (the probability q becomes (1 - sqrt(1 - 2 q)) / 2 each), so that it counts for both"""
    mech, place = mechanisms(d, m, T, p)
    odd = [(e, sum(place[v][3] == 1 for v in e[1]) % 2) for e in mech]
    reach = max(max(place[v][0] for v in e[1]) - min(place[v][0] for v in e[1]) for e in mech)
    left = [e for e, o in odd if o and min(place[v][0] for v in e[1]) <= 1]
    ok = {"d": d, "m": m, "T": T, "p": p, "detectors": [sum(q[3] == k for q in place.values()) for k in (1, 2)], "mechanisms": len(mech), "largest number of detectors": max(len(e[1]) for e in mech), "columns reached": reach + 1}
    ok["odd ones only at the ends"] = all(min(place[v][0] for v in e[1]) <= 1 or max(place[v][0] for v in e[1]) >= d - 1 for e, o in odd if o)
    ok["the answer flips exactly for odd ones at the left"] = all((e[2] == 1) == (o == 1 and min(place[v][0] for v in e[1]) <= 1 and max(place[v][0] for v in e[1]) < d - 1) for e, o in odd) and len(left) > 0
    # the pattern repeats after two columns
    pat = {}
    for q, det, ob in mech:
        x = min(place[v][0] for v in det)
        pat.setdefault(x, set()).add((tuple(sorted((place[v][0] - x,) + place[v][1:] for v in det)), ob, round(q, 13)))
    first = next(x for x in range(1, d) if all(pat[y] == pat[y + 2] for y in range(x, d - 5 - x)))
    ok["same from column"] = first
    cells = {}
    for n0 in (1, 2, 3):
        good = True
        for x in range(first + first % 2, d - first - 2 * wide * n0 - wide, 2):
            cols = set(range(x, x + 2 * wide * n0 + wide))
            nodes = {k: i for i, k in enumerate(k for k, q in place.items() if q[0] in cols)}
            rows = [sum(1 << nodes[v] for v in e[1]) for e in mech if all(v in nodes for v in e[1])]
            good &= rank(rows) == len(nodes) - 1
        if good:
            cells["n0"] = n0
            break
    ok.update(cells)
    if "n0" in ok:
        n0 = ok["n0"]
        for name, cols in (("left end", set(range(0, first + first % 2 + 2 * wide * n0 + wide))), ("right end", set(range(d - first - 2 * wide * n0 - wide, d + 1)))):
            nodes = {k: i for i, k in enumerate(k for k, q in place.items() if q[0] in cols)}
            rows = [sum(1 << nodes[v] for v in e[1]) for e in mech if all(v in nodes for v in e[1])]
            ok["every set at the " + name] = rank(rows) == len(nodes)
    return ok


def odds_of(mech, events):
    """ln(Z_0/Z_1) for given events (a set of detectors)"""
    steps, width = tilted.plan(mech)
    last, act, order = {}, [], []
    for k, e in enumerate(mech):
        for v in e[1]:
            last[v] = k
    for k, e in enumerate(mech):
        for v in e[1]:
            if v not in act:
                act.append(v)
        for v in sorted(e[1], key=lambda v: -act.index(v)):
            if last[v] == k:
                order.append(v)
                act.remove(v)
    return float(tilted.population(steps, 1, np.random.default_rng(1), events=np.array([[1 if v in events else 0 for v in order]]))[2][0]), width


def growth(m, T, p, every=4, lengths=(25, 33, 41)):
    """(c): two patterns of events that are the same for kind 1: in every `every`-th column the kind-1 events of one mechanism, once without anything on kind 2 and once with the events that a mechanism of the same kind-1 part leaves there.
    Growth of ln(Z_0/Z_1) per period, with the odds from kind 1 alone and from both kinds"""
    out = {}
    for d in lengths:
        mech, place = mechanisms(d, m, T, p)
        one, _ = mechanisms(d, m, T, p, both=False)
        by = {}
        for q, det, ob in mech:
            a = tuple(v for v in det if place[v][3] == 1)
            b = tuple(v for v in det if place[v][3] == 2)
            if len(a) == 2 and place[a[0]][0] != place[a[1]][0]:
                by.setdefault(a, {})[b] = q
        shape = lambda a, x: tuple(sorted((place[v][0] - x,) + place[v][1:3] for v in a))      # noqa: E731
        x0 = 8
        pick = None
        for a in sorted(by, key=lambda a: sorted(place[v] for v in a)):
            if min(place[v][0] for v in a) == x0 and () in by[a] and len(by[a]) > 1:
                b = max((b for b in by[a] if b), key=lambda b: by[a][b])
                pick = (shape(a, x0), shape(b, x0), by[a][()], by[a][b])
                break
        where = {(q[0], q[1], q[2], q[3]): k for k, q in place.items()}
        plain, trace, n = set(), set(), 0
        for x in range(x0, d - 8, every):
            A = {where[x + s[0], s[1], s[2], 1] for s in pick[0]}
            plain |= A
            trace |= A | {where[x + s[0], s[1], s[2], 2] for s in pick[1]}
            n += 1
        out[d] = {"periods": n, "kind 1 alone": odds_of(one, plain)[0], "nothing on kind 2": odds_of(mech, plain)[0], "with a trace": odds_of(mech, trace)[0], "open detectors": odds_of(mech, set())[1],
                  "rates of the two mechanisms": [pick[2], pick[3]]}
    a, b = out[lengths[-2]], out[lengths[-1]]
    g = {k: (b[k] - a[k]) / (b["periods"] - a["periods"]) for k in ("kind 1 alone", "nothing on kind 2", "with a trace")}
    return {"m": m, "T": T, "p": p, "period in columns": every, "growth per period": g, "difference": g["nothing on kind 2"] - g["with a trace"], "lengths": out}


def rows(path):
    res = {"structure": [], "growth": []}
    for m, T in ((3, 3), (3, 4)):
        s = structure(29, m, T, 0.003)
        res["structure"].append(s)
        print(s, flush=True)
    for m, T in ((3, 3),):
        for p in (0.0005, 0.001, 0.002, 0.005, 0.01):
            g = growth(m, T, p)
            res["growth"].append(g)
            print("m=%d T=%d p=%g: growth of ln(Z_0/Z_1) per period: kind 1 alone %.5f, both kinds without a trace %.5f, with a trace %.5f (open detectors %d)" % (
                m, T, p, *g["growth per period"].values(), g["lengths"][41]["open detectors"]), flush=True)
            json.dump(res, open(path, "w"), indent=1)
    json.dump(res, open(path, "w"), indent=1)


# ----------------------------------------------------------------------------------------------------------------------------------- the line

def line(path, margins=((3, 1), (6, 1), (9, 1), (9, 3))):
    """d qubits in a row, X, Y, Z with p/3 each, perfect parity checks: the outer check sees the flips up to the whole line, the inner one also where a phase was flipped"""
    res = []
    for p in (0.001, 0.01, 0.05):
        q = 2 * p / 3
        w, w0 = math.log((1 - q) / q), math.log((1 - p) / (p / 3))
        for d in (5, 9, 13, 17, 21, 25, 41, 61, 81, 101):
            lg = [math.lgamma(k + 1) for k in range(d + 1)]
            # a: phase and bit flipped (Y), b: phase alone (Z), k: bit alone (X), rest nothing
            r = {"p": p, "d": d}
            P = best = 0.0
            W2, B, Win = np.zeros(len(margins)), np.zeros(len(margins)), np.zeros(len(margins))
            for a in range(d + 1):
                for b in range(d + 1 - a):
                    n = d - a - b
                    for k in range(n + 1):
                        x = math.exp(lg[d] - lg[a] - lg[b] - lg[k] - lg[n - k] + (a + b + k) * math.log(p / 3) + (n - k) * math.log(1 - p))
                        D, L = w * (d - 2 * (a + k)), w0 * (n - 2 * k)
                        P += x * (1.0 if D < 0 else 0.5 if D == 0 else 0.0)
                        best += x * (1.0 if L < 0 else 0.5 if L == 0 else 0.0)
                        for i, (G, g) in enumerate(margins):
                            G, g = G * w / 2, g * w0 / 2                                    # margins in halves of a fault, so that no value lies on them
                            out = D < -G
                            B[i] += x * out
                            Win[i] += x * (L <= g)
                            W2[i] += x * (out or abs(D) <= G and L <= g)
            r.update({"P": P, "best": best, "best/P": best / P, "per qubit": [2 * math.sqrt(q * (1 - q)), q + 2 * math.sqrt(p * (1 - p) / 3)],
                      "margins in halves of a fault": margins, "W2/P": (W2 / P).tolist(), "B/P": (B / P).tolist(), "Winner/P": (Win / P).tolist(), "largest W2/(B+Winner)": float((W2 / (B + Win)).max())})
            assert all(b <= x * (1 + 1e-9) and x <= (b + y) * (1 + 1e-9) for x, b, y in zip(W2, B, Win))
            res.append(r)
            print("p=%g d=%3d: P %.3g, best/P %.3g; worst decoder behind two checks over the reference %s; all-knowing one %s" % (
                p, d, P, best / P, " ".join("%.4g" % x for x in W2 / P), " ".join("%.4g" % x for x in B / P)), flush=True)
            json.dump(res, open(path, "w"), indent=1)


def tables(path, factors=(1.0, 1.5, 2.0, 3.0, 5.0), G=6.0, g=1.0, step=0.01):
    """a line of qubits, two kinds in turn, X, Y, Z errors with rates of their own, perfect parity checks.  The table of the outer check is wrong by a factor of 3 at every rate, up for one kind and down for the other,
    that of the inner check by the given factors.  The laws of the two gaps are sums over the qubits, computed on a grid of the log-odds"""
    true = [(0.98, 0.006, 0.006, 0.008), (0.955, 0.02, 0.01, 0.015)]                         # no error, X, Y, Z

    def spoiled(f):
        t = []
        for (_i, x, y, z), a in zip(true, (f, 1 / f)):
            x, y, z = x * a, y / a, z * a
            t.append((1 - x - y - z, x, y, z))
        return t

    def steps(table, both):                                                                  # what every qubit adds to the gap if its answer-flipping part (X, Y) is absent or present
        if both:                                                                             # the inner check sees where a phase was flipped (Z, Y)
            return [(math.log(i / x), -math.log(i / x), -math.log(z / y), math.log(z / y)) for i, x, y, z in table]
        return [(a, -a, -a, a) for a in (math.log((i + z) / (x + y)) for i, x, y, z in table)]

    def law(d, s):
        a = np.ones(1)
        for k in range(d):
            t = [int(round(x / step)) for x in s[k % 2]]
            top = max(map(abs, t))
            b = np.zeros(len(a) + 2 * top)
            for p, x in zip(true[k % 2], t):
                b[top + x:top + x + len(a)] += p * a
            a = b
        return (np.arange(len(a)) - (len(a) - 1) // 2) * step, a
    res, outer = [], steps(spoiled(3.0), False)
    for f in factors:
        for d in (5, 13, 25, 41, 61, 81, 101):
            (x, a), (y, b) = law(d, outer), law(d, steps(spoiled(f), True))
            P = a[x < -step / 4].sum() + a[abs(x) < step / 4].sum() / 2
            res.append({"inner table wrong by": f, "d": d, "P": P, "B/P": a[x < -G - step / 4].sum() / P, "Pr(L<=g)/P": b[y <= g + step / 4].sum() / P})
        print("inner table wrong by a factor of %g: Pr(L<=%g)/P " % (f, g) + " ".join("%.3g" % r["Pr(L<=g)/P"] for r in res[-7:]) + "; B/P " + " ".join("%.3g" % r["B/P"] for r in res[-7:]), flush=True)
    json.dump({"G": G, "g": g, "outer table wrong by": 3.0, "rows": res}, open(path, "w"), indent=1)


# ------------------------------------------------------------------------------------------------------------------------------- random codes

def random(path, codes=3000):
    """all sets of faults of small random codes: the outer check with a wrong table and a part of the detectors, the inner one with the exact odds of all"""
    R, tests, tight, worst_z = np.random.default_rng(20261226), 0, 0.0, 0.0
    for _ in range(codes):
        n, k1, k2 = int(R.integers(4, 12)), int(R.integers(1, 4)), int(R.integers(0, 4))
        q = R.uniform(0.01, 0.45, n)
        t = np.clip(q * np.exp(R.normal(0, 1.0, n)), 1e-3, 0.49)                              # the table of the outer check
        s1, s2, ob = R.integers(0, 1 << k1, n), R.integers(0, 1 << k2, n), R.integers(0, 2, n)
        pr, pt, a1, a2, o = np.ones(1), np.ones(1), np.zeros(1, int), np.zeros(1, int), np.zeros(1, int)
        for e in range(n):
            pr, pt = np.concatenate((pr * (1 - q[e]), pr * q[e])), np.concatenate((pt * (1 - t[e]), pt * t[e]))
            a1, a2, o = np.concatenate((a1, a1 ^ s1[e])), np.concatenate((a2, a2 ^ s2[e])), np.concatenate((o, o ^ ob[e]))
        Z, V = np.zeros((1 << k1, 1 << k2, 2)), np.zeros((1 << k1, 2))
        np.add.at(Z, (a1, a2, o), pr)
        np.add.at(V, (a1, o), pt)
        with np.errstate(all="ignore"):
            D = np.log(V[:, 0] / V[:, 1])[:, None] * np.ones((1, 1 << k2))                   # for the answer 0
            L = np.log(Z[:, :, 0] / Z[:, :, 1])
        seen = Z.sum(axis=2) > 0
        D, L, z0, z1 = np.nan_to_num(D[seen], nan=0.0, posinf=1e9, neginf=-1e9), np.nan_to_num(L[seen], posinf=1e9, neginf=-1e9), Z[:, :, 0][seen], Z[:, :, 1][seen]
        best = np.minimum(z0, z1).sum()
        bz = [2 * np.sqrt(Z[:, :, 0] * Z[:, :, 1]).sum(), 2 * np.sqrt(Z[:, :, 0].sum(axis=1) * Z[:, :, 1].sum(axis=1)).sum()]
        worst_z = max(worst_z, bz[0] - bz[1])
        for G, g in R.uniform(0, 4, (5, 2)):
            B = (z0 * (D < -G)).sum() + (z1 * (D > G)).sum()
            W2 = (z0 * ((D < -G) | (np.abs(D) <= G) & (L <= g))).sum() + (z1 * ((D > G) | (np.abs(D) <= G) & (-L <= g))).sum()
            bound = B + (1 + math.exp(g)) * best
            assert W2 <= bound * (1 + 1e-12) + 1e-15 and W2 >= B - 1e-15
            tests += 1
            if best > 1e-9:
                tight = max(tight, (W2 - B) / (bound - B))
    assert worst_z < 1e-12
    res = {"codes": codes, "tests": tests, "largest share of the bound that is reached": tight}
    print(res)
    json.dump(res, open(path, "w"), indent=1)


# ------------------------------------------------------------------------------------------------------------------------------------- strips

def strips(path, runs="300", batches="6"):
    """P and B(G) from the events of kind 1, P' and W'(g) from those of both kinds; exact odds, runs drawn near the tie"""
    runs, batches, res = int(runs), int(batches), []
    for d in (5, 9, 13, 17, 21, 25, 33):
        for p in (0.001, 0.005):
            r = {"p": p, "d": d, "m": 3, "T": 3}
            for name, both in (("one kind", False), ("both kinds", True)):
                mech, _ = mechanisms(d, 3, 3, p, both=both)
                r[name] = tilted.run(mech, runs, batches, seed=1000 * d + int(1e4 * p) + both)
            a, b = r["one kind"], r["both kinds"]
            q = math.exp(b["lnP"] - a["lnP"])
            r["best/P"] = [q, q * math.hypot(a["lnP.se"], b["lnP.se"])]
            res.append(r)
            json.dump({"margins": list(tilted.G), "rows": res}, open(path, "w"), indent=1)
            print("p=%g d=%2d: ln P %.2f, errors of the best decoder with both kinds over those with one kind %.4g(%.2g); open detectors %d and %d; W'/P' %s; B/P %s" % (
                p, d, a["lnP"], *r["best/P"], a["width"], b["width"], " ".join("%.2f" % x for x in b["W/P"][:4]), " ".join("%.3f" % x for x in a["B/P"][:4])), flush=True)


def sheet(d, m, p, both=True):
    """mechanisms of a d x m patch with one round of perfect checks: X, Y, Z on every qubit with p/3 each, written as independent mechanisms; kind 1 sees Z and Y, kind 2 sees X and Y; logical X crosses the m rows, so that
    a chain of Z along the d columns spoils the answer, which is read off the qubits of the first column"""
    c, X = tilted.circuit(d, m, 2, 0.001)
    Q = {k: tuple(int(v) for v in q[:2]) for k, q in c.get_final_qubit_coordinates().items()}
    X = set(X)
    Z = {q for q in Q.values() if q[0] % 2 == 0} - X
    q = (1 - math.sqrt(1 - 4 * p / 3)) / 2                                                  # three independent flips that give p/3 to each of X, Y, Z
    number, mech = {v: k for k, v in enumerate(sorted(X | Z))}, []
    for x, y in sorted(v for v in Q.values() if v[0] % 2 == 1):
        near = [(x + a, y + b) for a in (-1, 1) for b in (-1, 1)]
        one, two = [number[v] for v in near if v in X], [number[v] for v in near if v in Z] if both else []
        for a, b in ((one, []), ([], two), (one, two)):
            ob = int(bool(a) and x == 1)
            if a or b:
                mech.append((q, sorted(a + b), ob))
    acc = {}
    for q1, det, ob in mech:
        z = acc.get((tuple(det), ob), 0.0)
        acc[tuple(det), ob] = z * (1 - q1) + q1 * (1 - z)
    place = {k: v for v, k in number.items()}
    out = [(q1, list(det), ob) for (det, ob), q1 in acc.items()]
    out.sort(key=lambda e: (min(place[k][0] for k in e[1]), 1 - e[2], max(place[k][0] for k in e[1]), sorted(place[k] for k in e[1])))
    return out


def perfect(path, runs="2000", batches="10"):
    runs, batches, res = int(runs), int(batches), []
    for p in (0.01, 0.05):
        for m in (3, 5):
            for d in (5, 9, 13, 17, 21, 25, 33, 41, 61, 81):
                r = {"p": p, "d": d, "m": m}
                for name, both in (("one kind", False), ("both kinds", True)):
                    r[name] = tilted.run(sheet(d, m, p, both), runs, batches, seed=1000 * d + int(1e4 * p) + both + 7 * m)
                a, b = r["one kind"], r["both kinds"]
                q = math.exp(b["lnP"] - a["lnP"])
                r["best/P"] = [q, q * math.hypot(a["lnP.se"], b["lnP.se"])]
                res.append(r)
                json.dump({"margins": list(tilted.G), "rows": res}, open(path, "w"), indent=1)
                print("p=%g m=%d d=%2d: ln P %.2f, best with both kinds over best with one kind %.4g(%.2g); open detectors %d and %d; W'/P' %s; B/P %s" % (
                    p, m, d, a["lnP"], *r["best/P"], a["width"], b["width"], " ".join("%.2f" % x for x in b["W/P"][:4]), " ".join("%.3f" % x for x in a["B/P"][:4])), flush=True)


if __name__ == "__main__":
    {"random": random, "line": line, "tables": tables, "rows": rows, "strips": strips, "perfect": perfect}[sys.argv[1]](*sys.argv[2:])
