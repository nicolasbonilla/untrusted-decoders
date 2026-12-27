#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_grid.py -- checks the certificates for whole computations with surface-code patches on a grid (patch_grid.py).  Python alone, no other library; all comparisons are between whole numbers.

    python verify_grid.py [FOLDER [P]]      FOLDER (default: grid, next to this program) holds kinds_grid.json and, for every noise P, grid_K_A_P.json for the kind of detectors K = 0 (Z checks), 1 (X checks) and
                                          the direction A = across, layer; without P all of them are checked, and the result is written to checked.json there

THE STATEMENT.  n patches of odd distance d >= 7 stand on a grid for R rounds.  Each starts in |0...0> or |+...+> and is read out in the Z or the X basis.  Neighbours side by side are joined to measure Z Z, neighbours
above each other to measure X X, in any order and any number of times, each time for J >= 7 rounds or more, with one round or more before the first joining of a patch and after its last one, between two joinings of a
pair and between two joinings of a patch in different directions.  Every parity of Z outcomes, or of X outcomes, that is fixed without noise gets its own check, with the weights of the files.  Then for every margin
g >= 0 and every decoder the probability that ANY of these parities is wrong is at most

        exp(s g / 2) * n (d + 1) (R + d) * sum over the two kinds of [ C r^(d-2) + C' r'^(J-2) ],        C and r of "across", C' and r' of "layer".

THE PROOF is that of verify.py with these changes (Z checks; for the X checks rows and columns are exchanged).
(1) SIDES are all missing places: those of verify_joint.py, and the first (last) layer of a patch that starts in |+...+> (is read out in the X basis).  An edge across the gap between two patches above each other exists
    if and only if the two are joined and both its layers lie between the round before the joining and its last round.
(2) SHORT CHAINS.  Errors that trigger nothing and whose detectors span less than d - 2 columns and less than J - 2 layers change no parity that is fixed.  (They are a chain that bounds: edges across a gap can be slid to
    the wall, because a patch that is joined upwards is not joined sideways in the rounds around; what is left lies in two patches side by side and touches one piece of their seam.)  Tested in grid_lemma.py.
(3) THE RULE.  A way H that replaces a part R of up to four steps may cross the gap only between the lowest and the highest layer of steps of R that cross it and share a layer: these belong to one joining, so the
    edges of H exist.  Steps to missing places are edges to a side, steps between missing places are left out.  R and H span at most 4 < d - 2 columns and 4 < J - 2 layers, so by (2) they change the same parities.
(4) THREE TABLES.  By (2) a path or loop that changes a parity spans at least d - 2 columns or J - 2 layers.  It is followed from a detector next to a side, or, a loop, from a step across a gap, in the direction in
    which its first column comes before its last one.  For every state and every kind of detector at which it can end, with S(X) for the sum over the next steps of letter * X(next state) and S_r(X) with r^(-advance):
        T >= 1 + S(T)   (all that can still follow),     V >= T, V >= S_r(V)   (while the columns are crossed),     U >= V + S(U)   (before).
    Then the walks from one detector add up to at most U * r^(d-2), the first K - 1 steps being summed one by one.
(5) STARTS.  Next to the sides of a patch there are at most (d + 1)(R + d) detectors.  A step across a gap starts in one of four rows of (d - 1)/2 places each, in at most R layers, and there are no more gaps than patches.
    So C is the constant for the starts at a side plus half the sum of the constants for the four rows.
Taken from grid_kinds.py, and not checked again here: that the list of surroundings is complete, and that the edges are those of (1).
"""
import itertools
import json
import math
import os
import sys
import time
from decimal import Decimal, ROUND_CEILING, getcontext

if not __debug__:
    raise SystemExit("every check in here is an assert, and python -O would switch them off: run without -O")
HERE = os.path.dirname(os.path.abspath(__file__))
getcontext().prec = 50
L1, V1 = 1 << 28, 1 << 30
K = 4
FAR = 50                                                                                                       # an offset far from every gap: the rows (columns) next to the gap have the offsets 0 and 1
NEAR = (-1, 0, 1, 2)


def up(x):
    """a whole number that is at least x * 2^28"""
    return int((x * L1).to_integral_value(rounding=ROUND_CEILING)) + 1


class Rule:
    """which marked words of up to K steps are allowed when some of the steps cross the gap"""

    def __init__(self, v, cls, W, A, gap):
        self.v, self.gap, self.n = v, gap, len(v)
        n = self.n
        M1, M2 = 1 << 20, 1 << 46
        base = [W[cls[j]] * M2 + 17 ** cls[j] * M1 for j in range(n)]
        self.walks, self.ways = {}, {}
        for l in range(1, K + 1):
            for seq in itertools.product(range(n), repeat=l):
                x, lo, hi, keys, at = (0, 0, 0), (0, 0, 0), (0, 0, 0), [], [(0, 0)]
                for j in seq:
                    y = tuple(a + b for a, b in zip(x, v[j]))
                    keys.append(base[j] + sum(a * (b + c) for a, b, c in zip(A[cls[j]], x, y)))
                    x, lo, hi = y, tuple(map(min, lo, y)), tuple(map(max, hi, y))
                    at.append((x[gap], x[2]))
                self.walks[seq] = (x, lo, hi, keys, tuple(at))
                self.ways.setdefault(x, []).append((sum(keys), lo, hi, seq))
        for x in self.ways:
            self.ways[x].sort()
        self.best, self.ok, self.cr = {}, {}, {}

    def crossings(self, seq, e0):
        """the layers (lower, upper) of the steps that cross the gap, for a way that starts at the offset e0"""
        k = (seq, e0)
        if k not in self.cr:
            at = self.walks[seq][4]
            self.cr[k] = tuple((min(a[1], b[1]), max(a[1], b[1])) for a, b in zip(at, at[1:]) if (e0 + a[0] <= 0) != (e0 + b[0] <= 0))
        return self.cr[k]

    def groups(self, seq, e0):
        """crossing steps that share a layer belong to one joining: the unions of their layers"""
        out = []
        for a, b in sorted(self.crossings(seq, e0)):
            if out and a <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], b))
            else:
                out.append((a, b))
        return tuple(out)

    def least(self, x, lo, hi, e0, g):
        k = (x, lo, hi, e0, g) if g else (x, lo, hi)
        if k not in self.best:
            self.best[k] = next(key for key, a, b, seq in self.ways[x] if all(p >= q for p, q in zip(a, lo)) and all(p <= q for p, q in zip(b, hi))
                                and (not g or all(any(c <= p and q <= d for c, d in g) for p, q in self.crossings(seq, e0))))
        return self.best[k]

    def marks(self, seq, e0):
        """the marks (1: fault) with which the way seq from the offset e0 is allowed as a whole"""
        g = self.groups(seq, e0)
        k = (seq, e0 if g else None)
        if k not in self.ok:
            x, lo, hi, keys, _at = self.walks[seq]
            if x == (0, 0, 0):
                self.ok[k] = frozenset()                                                                       # a path does not come back to a detector
            else:
                m = self.least(x, lo, hi, e0, g)
                self.ok[k] = frozenset(z for z in itertools.product((0, 1), repeat=len(seq)) if sum(-a if b else a for a, b in zip(keys, z)) <= m)
        return self.ok[k]

    def words(self):
        """states[l]: the allowed words of l letters (2 j + mark), as (word, offset of its end) if one of its steps crosses the gap and (word, None) if none does"""
        n, v, gap = self.n, self.v, self.gap
        out = [{((), None)}]
        for l in range(1, K):
            new = set()
            for seq in itertools.product(range(n), repeat=l):
                D = self.walks[seq][0][gap]
                for e0 in [None] + list(range(-2 * l + 1, 2 * l + 1)):                                         # offsets from which a way of l steps can cross
                    e = FAR if e0 is None else e0
                    if (e0 is None) == bool(self.crossings(seq, e)):
                        continue
                    for m in self.marks(seq, e):
                        if all(m[a:b] in self.marks(seq[a:b], e + self.walks[seq][4][a][0]) for a in range(l) for b in range(a + 1, l + 1) if b - a < l):
                            new.add((tuple(2 * j + z for j, z in zip(seq, m)), None if e0 is None else e0 + D))
            out.append(new)
        return out


def start_of(w, h, v, gap):
    """offset at which the word w starts if it ends at h"""
    return h - sum(v[a >> 1][gap] for a in w)


def crosses(w, h, v, gap):
    x = h
    for a in reversed(w):
        y = x - v[a >> 1][gap]
        if (x <= 0) != (y <= 0):
            return True
        x = y
    return False


def goes_on(rule, w, end, states):
    """the letters that can follow the word w that ends at the offset end (a number; FAR if it is far), with the state after them; states: the words of the length of the new state"""
    v, gap, out = rule.v, rule.gap, []
    st = start_of(w, end, v, gap)
    keep = min(len(w) + 1, K - 1)
    for a in range(2 * rule.n):
        u = w + (a,)
        if len(u) == K and tuple(b & 1 for b in u) not in rule.marks(tuple(b >> 1 for b in u), st):
            continue
        z, h = u[-keep:], end + v[a >> 1][gap]
        s = (z, h if crosses(z, h, v, gap) else None)
        if s in states:
            out.append((a, s))
    return out


def maximal(kinds):
    """a detector whose edges are all at most as probable as those of another one needs no inequality of its own"""
    k = sorted(set(kinds), reverse=True)
    return [a for a in k if not any(a != b and all(x <= y for x, y in zip(a, b)) for b in k)]


def check(name, quiet=False):
    t, x = time.time(), json.load(open(name, encoding="utf-8"))
    v = [tuple(a) for a in x["displacements"]]
    n = len(v)
    neg = [v.index(tuple(-a for a in u)) for u in v]
    cls, classes = [None] * n, 0
    for j in range(n):
        if cls[j] is None:
            cls[j] = cls[neg[j]] = classes
            classes += 1
    W, A, side, gap, axis = x["weights"], x["order"], x["side_weight"], x["gap"], x["axis"]
    p, s, r = Decimal(x["p"]), Decimal(x["s"]), Decimal(x["r"])
    assert n == 12 and classes == 6 and all(a > 0 for a in W) and 0 < side <= min(W) and 0 < r < 1 and 0 < s <= 1
    assert max(abs(a) for u in A for a in u) * 3 * 2 * 3 * K * K < 1 << 19 and 17 ** 5 * 2 * K < 1 << 25
    assert max(abs(u[gap]) for u in v) <= 2 and all(max(abs(a) for i, a in enumerate(u) if i != gap) <= 1 for u in v)
    kinds = {}
    for k in x["kinds"]:                                                                                       # k: offset or null, 12 edges, the edge to a side (units p / 15)
        assert len(k) == n + 2 and min(k[1:]) >= 0 and (k[0] is None or k[0] in NEAR)
        kinds.setdefault(k[0], []).append(tuple(k[1:]))
    kinds = {e: maximal(k) for e, k in kinds.items()}
    assert set(kinds) == {None} | set(NEAR)
    w = [Decimal(a) / 1000 for a in W]

    def letters(rate):
        e = {(j, m): ((s * w[cls[j]] / 2).exp() if m else (-s * w[cls[j]] / 2).exp()) * rate ** (-v[j][axis]) for j in range(n) for m in (0, 1)}
        return {at: [[0 if not k[j] else up(e[j, 1] * k[j] * p / 15) if m else up(e[j, 0]) for j in range(n) for m in (0, 1)] for k in kk] for at, kk in kinds.items()}
    one, fast = letters(Decimal(1)), letters(r)
    u = s * Decimal(side) / 2000
    last = {e: [up((-u).exp() + u.exp() * k[n] * p / 15) if k[n] else 0 for k in kk] for e, kk in kinds.items()}
    assert all(a <= L1 for kk in last.values() for a in kk), "the edge to a side is worth more than one: stop"
    rule = Rule(v, cls, W, A, gap)
    states = rule.words()
    order = sorted(states[K - 1], key=lambda z: (z[0], FAR if z[1] is None else z[1]))
    T, V, U = ({z: a for z, a in zip(order, x[k])} for k in ("T", "V", "U"))
    assert len(order) == len(x["T"]) == len(x["V"]) == len(x["U"]) and min(x["T"]) > 0 and all(V[z] >= T[z] for z in order)
    count = 0

    def places(z):
        """offsets at which the word can end"""
        if z[1] is not None:
            return [z[1]]
        return [e for e in (FAR,) + NEAR if not crosses(z[0], e, v, gap)]
    of = lambda e: e if e in NEAR else None                                                                     # noqa: E731
    for z in order:
        for e in places(z):
            go = goes_on(rule, z[0], e, states[K - 1])
            back = neg[z[0][-1] >> 1]
            t_, v_, u_ = [T[q] for _a, q in go], [V[q] for _a, q in go], [U[q] for _a, q in go]
            for i, k in enumerate(kinds[of(e)]):
                if not k[back]:
                    continue
                l1, lr = one[of(e)][i], fast[of(e)][i]
                assert L1 * V1 + sum(l1[a] * b for (a, _q), b in zip(go, t_)) <= L1 * T[z], "the first table fails"
                assert sum(lr[a] * b for (a, _q), b in zip(go, v_)) <= L1 * V[z], "the second table fails"
                assert L1 * V[z] + sum(l1[a] * b for (a, _q), b in zip(go, u_)) <= L1 * U[z], "the third table fails"
                count += 3
    # the first K - 1 steps, from the detector where a path or a loop starts
    down = lambda a: -(-a // L1)                                                                               # noqa: E731
    V_, U_ = V, U
    C, loop = [0, 0], dict.fromkeys(NEAR, 0)
    for l in range(K - 2, -1, -1):
        v2, u2 = {}, {}
        for z in states[l]:
            for e in places(z):
                go = goes_on(rule, z[0], e, states[l + 1])
                for i, k in enumerate(kinds[of(e)]):
                    if l and not k[neg[z[0][-1] >> 1]]:
                        continue
                    a = down(sum(fast[of(e)][i][c] * V_[q] for c, q in go))
                    b = a + down(sum(one[of(e)][i][c] * U_[q] for c, q in go))
                    if l:
                        v2[z], u2[z] = max(v2.get(z, 1), a), max(u2.get(z, 1), b)
                    else:
                        C[0] = max(C[0], down(b * last[of(e)][i]))                                             # behind an edge from a side
                        if e in NEAR:
                            go = [(c, q) for c, q in go if (e <= 0) != (e + v[c >> 1][gap] <= 0)]
                            a = down(sum(fast[of(e)][i][c] * V_[q] for c, q in go))
                            loop[e] = max(loop[e], a + down(sum(one[of(e)][i][c] * U_[q] for c, q in go)))     # a loop, from a step across the gap
        V_, U_ = v2, u2
    C[1] = -(-sum(loop.values()) // 2)                                                                         # (d - 1) / 2 detectors for every layer and each of the four rows next to a gap; one gap for every patch
    C = [Decimal(a) / V1 for a in C]
    assert sum(C) <= Decimal(x["C"]), "the constant is larger than the one that is stated"
    if not quiet:
        print("%s: p = %s, %d kinds of detectors (%d needed), %d states, %d inequalities hold;  s = %s, r = %s, C = %s (computed: %.4f behind a side and %.4f for loops);  %.0f s" % (
            x["name"], x["p"], len(x["kinds"]), sum(len(k) for k in kinds.values()), len(order), count, x["s"], x["r"], x["C"], C[0], C[1], time.time() - t), flush=True)
    return count, C


ACROSS = ("across", "layer")


def check_noise(folder, p):
    """the four certificates for one noise strength"""
    M = json.load(open(os.path.join(folder, "kinds_grid.json"), encoding="utf-8"))
    n, C, r, s, states = 0, [], [], None, []
    for kind in (0, 1):
        names = [os.path.join(folder, "grid_%d_%s_%s.json" % (kind, a, p)) for a in ACROSS]
        X = [json.load(open(f, encoding="utf-8")) for f in names]
        assert all(x[k] == X[0][k] for x in X for k in ("p", "s", "displacements", "weights", "side_weight", "order", "gap")), "the certificates are not for one check: stop"
        U = X[0]["displacements"]
        assert [[u[1], u[0], u[2]] for u in U] == M["displacements"][str(kind)] and X[0]["gap"] == kind and [x["axis"] for x in X] == [1 - kind, 2], "a certificate for another direction: stop"
        assert s in (None, X[0]["s"]) and X[0]["p"] == p
        s = X[0]["s"]
        for f, x in zip(names, X):
            assert {tuple(k) for k in x["kinds"]} == {tuple(k) for k in M["kinds"][str(kind)]}, "other kinds: stop"
            m, c = check(f)
            assert float(x["C"]) - float(sum(c)) < 0.002, "a stated constant is not the one that the numbers give: stop"
            n, C, r, states = n + m, C + [float(x["C"])], r + [float(x["r"])], states + [len(x["T"])]
    print("PATCHES ON A GRID, p = %s: every odd d >= 7 and J >= 7, g >= 0 and every decoder, all fixed parities at once:\n    exp(%g g) n (d+1) (R+d) [%s];  %d inequalities" % (
        p, float(s) / 2, " + ".join("%g * %g^(%s-2)" % (c, q, "dJ"[i % 2]) for i, (c, q) in enumerate(zip(C, r))), n), flush=True)
    return {"p": float(p), "s": float(s), "r": r, "C": C, "inequalities": n, "states": states, "holds": True}


if __name__ == "__main__":
    folder = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(HERE, "grid")
    P = sorted({f[:-5].split("_")[3] for f in os.listdir(folder) if f.startswith("grid_") and f.endswith(".json")})
    out = [check_noise(folder, p) for p in P if len(sys.argv) < 3 or sys.argv[2] == p]
    assert out, "nothing to check: stop"
    if len(sys.argv) < 3:
        with open(os.path.join(folder, "checked.json"), "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(out, indent=1) + "\n")
    print("%d noise levels, %d inequalities, all hold" % (len(out), sum(x["inequalities"] for x in out)))
