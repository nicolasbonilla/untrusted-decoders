#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_rule.py -- does the list of allowed words of verify.py hold on real wrong paths?  Random sets of faults S on the graph of a circuit; for the wrong answer a the FIRST
explanation R_a in the order of the proof (weight, sum of 17^class, sum of A . twice the midpoint), found exactly with whole numbers of any size (Dijkstra and a sum over
subsets of the events); then a random path from side to side in S + R_a.  Tested: its cost is at most key(R_a) - key(R_other), and every window of up to K marked steps
is an allowed word.  Controls that must find forbidden words: the list for the opposite order, and the list with one unit of weight less.

    python test_rule.py CERTIFICATE.json CIRCUIT BASIS D T SHOTS BOOST SEED

CIRCUIT "joint": patches in a row, joined and separated (patch_row.py).  CERTIFICATE is then joint_right_P.json, and T is ROUNDS:PHASES:SIDES, for example 11:3-5,7-9/2-4:0.0+0.1 for 11 rounds, three
patches, the first two joined in the rounds 3 to 5 and 7 to 9, the last two in the rounds 2 to 4, and the bit that is the parity of the faults at the pieces 0 and 1 of the seam 0 (the outcome of its second
joining); the outer sides are called left and right.  RAISE=2000 in the environment makes the edges to the sides heavier by 2; the rule does not allow that, and forbidden words must appear.
"""
import heapq
import json
import os
import sys
import time

import numpy as np

import find as F
import verify as VF

BIG1, BIG2 = 1 << 40, 1 << 80
MOST = 10                                                                                      # events in a run


def joint(name, d, spec, x):
    """the edges of patches in a row between places in the coordinates of the certificate, or to a side: [(place, place or side), units of p/15, weight of an edge to a side]"""
    import joint_kinds as JK
    rounds, phases, S = spec.split(":")
    seams = [[tuple(int(q) for q in z.split("-")) for z in s.split(",") if z] for s in phases.split("/")]
    S = {"seam %s piece %s" % tuple(q.split(".")) if "." in q else q for q in S.split("+")}       # an edge to one of these sides flips the bit
    K = json.load(open(os.path.join(os.path.dirname(os.path.abspath(name)), "kinds_joint.json"), encoding="utf-8"))
    w = x["side_weights"][0] + int(os.environ.get("RAISE", "0"))
    sx, sy = K["rows turned"], K["columns"]["toward right"]
    at = lambda q: (sx * q[1], sy * q[0], q[2])                                                    # noqa: E731
    out = {}
    for (p, q), k in sorted(JK.graph(d, int(rounds), seams)[1].items(), key=str):
        e = (at(p), ("S0" if q in S else "S1") if isinstance(q, str) else at(q))
        out[e] = (out.get(e, (0, None))[0] + k, w if isinstance(q, str) else None)
    return [(e, k, w) for e, (k, w) in out.items()]


def main(a):
    t0, x = time.time(), json.load(open(a[1], encoding="utf-8"))
    which, basis, d, T, shots, boost, seed = a[2], a[3], int(a[4]), a[5], int(a[6]), float(a[7]), int(a[8])
    T = T if which == "joint" else int(T)
    v, K, W, A, side = [tuple(q) for q in x["displacements"]], x["K"], x["weights"], x["order"], x["side_weights"]
    neg = [v.index(tuple(-q for q in u)) for u in v]
    cls, n = [None] * 12, 0
    for j in range(12):
        if cls[j] is None:
            cls[j] = cls[neg[j]] = n
            n += 1
    words = VF.allowed_words(v, cls, W, A, K)
    other = VF.allowed_words(v, cls, W, [[-q for q in u] for u in A], K)                       # control: the opposite order
    lists = {"the list": words, "control, opposite order": other}
    near, E, P = {}, [], []
    if which == "joint":
        for e, k, w in joint(a[1], d, T, x):
            if w is None:
                c = cls[v.index(tuple(b - c for c, b in zip(*e)))]
                w = W[c] * BIG2 + 17 ** c * BIG1 + sum(f * (g + h) for f, g, h in zip(A[c], *e))
            else:
                w *= BIG2
            E.append((e, w))
            P.append(k)
            for f, g in (e, e[::-1]):
                near.setdefault(f, []).append((g, len(E) - 1, w))
        G = {}
    else:
        _X, G = F.graph(which, d, T, basis)
        raw = sorted({k[0] for k in G} | {k[1] for k in G if not isinstance(k[1], str)})
        cols = [sorted({q[i] for q in raw}) for i in (0, 1)]
        unit = [min(b - c for c, b in zip(cols[i], cols[i][1:])) for i in (0, 1)]
        unit = [u if all((q - cols[i][0]) % u == 0 for q in cols[i]) else 1 for i, u in enumerate(unit)]
        place = {q: ((q[0] - cols[0][0]) // unit[0], (q[1] - cols[1][0]) // unit[1], q[2]) for q in raw}
        kinds_file = json.load(open("kinds_%s_%s.json" % (which, basis), encoding="utf-8"))
        swap = kinds_file["direction"] != x["direction"]                                       # which side is the first one
    for (p, q), k in sorted(G.items(), key=str):
        if isinstance(q, str):
            s = int(q[-1]) ^ int(swap)
            key = side[s] * BIG2
            e = (place[p], "S%d" % s)
        else:
            u = tuple(b - c for c, b in zip(place[p], place[q]))
            c = cls[v.index(u)]
            key = W[c] * BIG2 + 17 ** c * BIG1 + sum(f * (g + h) for f, g, h in zip(A[c], place[p], place[q]))
            e = (place[p], place[q])
        E.append((e, key))
        P.append(k)
        for f, g in (e, e[::-1]):
            near.setdefault(f, []).append((g, len(E) - 1, key))
    P = np.minimum(np.array(P) * float(x["p"]) / 15 * boost, 0.4)
    nodes = [q for q in near if not isinstance(q, str)]
    order = {q: i for i, q in enumerate(nodes)}

    def dijkstra(s):
        """least key from s to every detector and to the two sides (a side is an end)"""
        D, back, heap = {s: 0}, {}, [(0, 0, s)]
        c = 0
        while heap:
            z, _c, q = heapq.heappop(heap)
            if z > D[q] or isinstance(q, str):
                continue
            for g, e, key in near[q]:
                if g not in D or z + key < D[g]:
                    D[g], back[g] = z + key, (q, e)
                    c += 1
                    heapq.heappush(heap, (z + key, c, g))
        return D, back
    memo = {}

    def way(s, g):
        if s not in memo:
            memo[s] = dijkstra(s)
        D, back = memo[s]
        out, q = [], g
        while q != s:
            q, e = back[q]
            out.append(e)
        return D[g], out
    # the least path from side to side
    through = min((way(q, "S0")[0] + way(q, "S1")[0], order[q]) for q in nodes)
    cross = (through[0], way(nodes[through[1]], "S0")[1] + way(nodes[through[1]], "S1")[1])
    rng = np.random.default_rng(seed)
    done = wrong = windows = skipped = 0
    bad = {k: 0 for k in lists}
    bad["control, one unit of weight less"] = 0
    longest = 0
    # the list with one unit less: a word is forbidden if its cost is above the least way minus one unit; tested on the words themselves
    memo2 = {}

    def one_less(w):
        if w not in memo2:
            y, keys = (0, 0, 0), 0
            for l in w:
                keys += (-1 if l & 1 else 1) * W[cls[l // 2]]
                y = tuple(b + c for b, c in zip(y, v[l // 2]))
            memo2[w] = keys <= least.get(y, 1 << 60) - 1
        return memo2[w]
    least, walk = {}, {(0, 0, 0): 0}
    for _ in range(K):
        nxt = {}
        for y, z in walk.items():
            for j in range(12):
                u = tuple(b + c for b, c in zip(y, v[j]))
                nxt[u] = min(nxt.get(u, 1 << 60), z + W[cls[j]])
        walk = nxt
        for u, z in walk.items():
            least[u] = min(least.get(u, 1 << 60), z)
    for _ in range(shots):
        S = set(np.flatnonzero(rng.random(len(E)) < P).tolist())
        odd, par = set(), 0
        for e in S:
            for q in E[e][0]:
                if isinstance(q, str):
                    par ^= q == "S0"
                else:
                    odd ^= {q}
        ev = sorted(odd)
        if len(ev) > MOST:
            skipped += 1
            continue
        done += 1
        m = len(ev)
        best = [[None, None] for _ in range(1 << m)]
        best[0][0] = (0, None)
        best[0][1] = (cross[0], ("cross",))
        for mask in range(1, 1 << m):
            i = (mask & -mask).bit_length() - 1
            rest = mask & (mask - 1)
            for b in (0, 1):
                o = []
                for s, f in (("S0", 1), ("S1", 0)):
                    o.append((best[rest][b ^ f][0] + way(ev[i], s)[0], (i, s, rest, b ^ f)))
                r = rest
                while r:
                    j = (r & -r).bit_length() - 1
                    r &= r - 1
                    o.append((best[rest & ~(1 << j)][b][0] + way(ev[i], ev[j])[0], (i, j, rest & ~(1 << j), b)))
                best[mask][b] = min(o, key=lambda z: z[0])
        full = (1 << m) - 1
        ans = int(par) ^ 1                                                                     # the wrong answer
        R, mask, b = set(), full, ans
        while True:
            z = best[mask][b][1]
            if z is None:
                break
            if z[0] == "cross":
                R ^= set(cross[1])
                break
            i, j, mask, b = z
            R ^= set(way(ev[i], j if isinstance(j, str) else ev[j])[1])
        kR = sum(E[e][1] for e in R)
        assert kR <= best[full][ans][0]
        L = S ^ R
        # a random path from the first side to the second one inside L
        adj = {}
        for e in L:
            for f, g in (E[e][0], E[e][0][::-1]):
                adj.setdefault(f, []).append((g, e))
        back, seen, heap = {}, {"S0"}, [(0.0, 0, "S0")]
        c = 0
        while heap:
            _z, _c, q = heapq.heappop(heap)
            if q == "S1":
                break
            for g, e in adj.get(q, ()):
                if g not in seen:
                    seen.add(g)
                    back[g] = (q, e)
                    c += 1
                    heapq.heappush(heap, (rng.random(), c, g))
        assert "S1" in seen, "no path from side to side: stop"
        path, q = [], "S1"
        while q != "S0":
            q0, e = back[q]
            path.append((q0, q, e))
            q = q0
        path.reverse()
        wrong += 1
        longest = max(longest, len(path))
        cost = sum(-E[e][1] if e in S else E[e][1] for _q, _g, e in path)
        assert cost <= kR - best[full][ans ^ 1][0], "the path costs more than the margin of the run: stop"
        w = [2 * v.index(tuple(b - c for c, b in zip(p, q))) + (e in S) for p, q, e in path[1:-1]]
        for l in range(1, K + 1):
            for i in range(len(w) - l + 1):
                z = tuple(w[i:i + l])
                windows += 1
                for k, o in lists.items():
                    bad[k] += z not in o[l]
                bad["control, one unit of weight less"] += not one_less(z)
    print("%s %s d=%d T=%s: %d runs (%d with more than %d events left out), longest path %d edges, %d windows of up to %d steps; forbidden: %s; %.0f s" % (
        which, basis, d, T, done, skipped, MOST, longest, windows, K, ", ".join("%s %d" % q for q in bad.items()), time.time() - t0), flush=True)
    return 1 if bad["the list"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
