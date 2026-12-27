#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
joint_kinds.py -- the surroundings of the detectors of the Z checks for surface-code patches in a row, joined and separated any number of times (patch_row.py), for certificates that hold for all of them.

    python joint_kinds.py OUT.json

Checked for every circuit that is read:
(1) no error triggers more than two of these detectors; one that triggers two, or none, flips no side observable; one that triggers one flips exactly one: every edge to a side belongs to one side;
(2) the detectors fill every second place of a box, but for the two columns of new checks of each seam, which have detectors only from the second round of a joint phase to its last one;
(3) the displacements between two detectors joined by an edge are those of the memory, and any two detectors with such a displacement are joined;
(4) a detector with a missing place at such a displacement has an edge to the side of this place, the piece of the seam in whose time it lies;
(5) from a detector with an edge to a piece of a seam it is at least d - 2 columns to any detector with an edge to an outer side or to another seam, and at least J - 2 layers to one with an edge to a piece
    on the other side of a joint phase of J rounds;
(6) if every joining lasts three rounds or more, no detector has edges to two sides, and those with an edge to a piece of one seam are at most (d+1)(rounds + 2m + 1), m the number of its joinings; those with an edge
    to an outer side are (d+1)/2 (rounds + 1);
(7) nothing else can happen round a detector of a larger circuit: complete().
"""
import json
import os
import sys
import time

if not __debug__:
    raise SystemExit("every check in here is an assert, and python -O would switch them off: run without -O")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import patch_row as PR  # noqa: E402


def graph(d, rounds, seams):
    """places of the detectors (column, row, layer) and {(place, place or side): k}, total probability in units of p/15 of the single errors with this whole effect"""
    p = 1.5e-6
    c = PR.circuit(d, rounds, seams, p)
    names = PR.sides(rounds, seams)
    at = {i: tuple(int(round(a)) for a in x) for i, x in c.get_detector_coordinates().items()}
    X = {i: (x[0] // 2, x[1] // 2, x[2]) for i, x in at.items() if x[3] == 0}
    G = {}
    for e in c.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True).flattened():
        if e.type != "error":
            continue
        q, D, flips = e.args_copy()[0], [], []
        for t in e.targets_copy():
            if t.is_relative_detector_id():
                if t.val in X:
                    D.append(X[t.val])
            elif t.is_logical_observable_id():
                flips.append(names[t.val])
        assert len(D) <= 2, "an error triggers more than two detectors of the kind: stop"
        assert len(flips) == (len(D) == 1), "an edge without one side, or another error that flips a side: stop"
        if D:
            key = tuple(sorted(D)) if len(D) == 2 else (D[0], flips[0])
            G[key] = G.get(key, 0.0) + q
    K = {}
    for e, q in G.items():
        k = int(round(q * 15 / p))
        assert abs(q * 15 / p - k) < 0.02, "not a multiple of p/15: stop"
        K[e] = k
    return set(X.values()), K


def read(d, rounds, seams, V):
    places, K = graph(d, rounds, seams)
    n = len(seams) + 1
    last_column = n * (d + 1) - 2
    lost = {}
    for j, q in enumerate(seams):
        there = {l for a, b in q for l in range(a, b)}                                             # the detectors of round t have layer t - 1; those of the first round of a phase are missing
        for i in (j * (d + 1) + d, j * (d + 1) + d + 1):
            for r in range(d + 1):
                if (i + r) % 2 == 0:
                    for l in range(rounds + 1):
                        if l not in there:
                            lost[(i, r, l)] = "seam %d piece %d" % (j, sum(b <= l for _a, b in q))
    box = {(i, r, l) for i in range(1, last_column + 1) for r in range(d + 1) for l in range(rounds + 1) if (i + r) % 2 == 0}
    assert places == box - set(lost), "the detectors are not the box without the missing places: stop"
    near = {a: {} for a in places}
    side = {a: {} for a in places}
    for (a, b), k in K.items():
        if isinstance(b, str):
            side[a][b] = k
        else:
            near[a][tuple(y - x for x, y in zip(a, b))] = k
            near[b][tuple(x - y for x, y in zip(a, b))] = k
    for a in places:
        assert set(near[a]) <= set(V), "a displacement that the memory does not have: stop"
        for u in V:
            b = tuple(x + y for x, y in zip(a, u))
            assert (b in places) == (u in near[a]), "an edge is missing: stop"
            assert b not in lost or lost[b] in side[a], "a missing place without an edge to its side: stop"
    # where the edges to the sides are
    who = {}
    for a in places:
        for s in side[a]:
            who.setdefault(s, []).append(a)
    group = lambda s: s if s in ("left", "right") else s.split(" piece")[0]                                          # noqa: E731
    columns = {}
    for s, q in who.items():
        columns.setdefault(group(s), set()).update(a[0] for a in q)
    for s in columns:
        for t in columns:
            if s != t:
                assert min(abs(x - y) for x in columns[s] for y in columns[t]) >= d - 2, "two sides are closer than d - 2 columns: stop"
    half = (d + 1) // 2
    assert len(who["left"]) == len(who["right"]) == half * (rounds + 1)
    for j, q in enumerate(seams):
        L = [{a[2] for a in who["seam %d piece %d" % (j, k)]} for k in range(len(q) + 1)]
        for k, (a, b) in enumerate(q):
            assert min(min(l) for l in L[k + 1:]) - max(max(l) for l in L[:k + 1]) >= (b - a + 1) - 2, "a way through a joint phase is shorter than thought: stop"
        if all(b - a >= 2 for a, b in q):
            assert sum(len(who["seam %d piece %d" % (j, i)]) for i in range(len(q) + 1)) <= (d + 1) * (rounds + 2 * len(q) + 1), "more starts than thought: stop"
    if all(b - a >= 2 for q in seams for a, b in q):
        assert all(len(s) <= 1 for s in side.values()), "a detector with edges to two sides: stop"
    return near, side


def one_joining():
    """two patches, one joining: d = 3, 5, 7 with 1 to 4 rounds before and after it and 2 to 5 joint rounds, and three larger ones"""
    small = [(a, b, c) for a in (1, 2, 3, 4) for b in (2, 3, 4, 5) for c in (1, 2, 3, 4)]
    return [(d, sum(T), [[(T[0] + 1, T[0] + T[1])]]) for d, T in [(d, T) for d in (3, 5, 7) for T in small] + [(9, (2, 3, 2)), (11, (3, 4, 3)), (7, (6, 7, 6))]]


def more_joinings():
    """two joinings of a pair with 1 to 3 rounds between them; two seams whose joinings begin 3 rounds earlier to 4 rounds later; and a few more"""
    out = []
    for d in (3, 5):
        for a in (1, 2):
            for J in (2, 3, 4):
                for gap in (1, 2, 3):
                    for H in (2, 3, 4):
                        for e in (1, 2):
                            q = [(a + 1, a + J), (a + J + gap + 1, a + J + gap + H)]
                            out.append((d, q[-1][1] + e, [q]))
        for J in (2, 3):                                                                           # two seams, the second one earlier or later by 0 to 4 rounds
            for H in (2, 3):
                for s in range(2, 10):
                    out.append((d, 12, [[(5, 4 + J)], [(s, s + H - 1)]]))
    out += [(3, 13, [[(2, 3), (5, 6), (8, 11)]]), (7, 9, [[(3, 4), (6, 7)]]), (3, 10, [[(2, 4), (6, 7)], [(3, 5), (7, 9)], [(5, 6)]]), (5, 9, [[(2, 4), (6, 7)], [(3, 5), (7, 8)]])]
    # what is still missing for all the cases of complete(): short runs without a joining, a pause of two rounds at distance 7, and three patches of distance 3 with many joinings
    out += [(d, r, [[]]) for d in (5, 7) for r in (1, 2)] + [(3, r, [[], []]) for r in (1, 2)] + [(7, 8, [[(2, 3), (6, 7)]])]
    out += [(3, 14, q) for q in (
        [[(2, 4), (6, 7), (11, 13)], [(2, 3), (5, 6), (8, 9), (11, 13)]], [[(2, 3), (5, 6), (9, 12)], [(5, 8), (10, 11)]], [[(2, 5), (7, 9), (11, 12)], [(2, 3), (6, 7), (9, 12)]],
        [[(2, 3), (5, 8), (10, 12)], [(2, 5), (7, 8), (10, 13)]], [[(2, 3), (5, 6), (10, 13)], [(4, 7), (9, 12)]], [[(3, 4), (6, 9)], [(2, 3), (8, 9), (11, 12)]],
        [[(3, 4), (6, 7), (10, 11)], [(3, 4), (8, 11)]], [[(2, 3), (6, 7), (10, 13)], [(3, 4), (7, 10)]], [[(2, 3), (5, 6)], [(2, 3), (6, 9), (11, 12)]],
        [[(3, 4), (7, 8), (10, 13)], [(2, 3), (5, 6), (11, 13)]], [[(2, 5), (7, 8), (11, 12)], [(5, 7), (10, 11)]], [[(4, 7)], [(2, 3), (6, 7), (10, 13)]],
        [[(3, 4), (6, 9), (12, 13)], [(2, 3), (6, 9), (11, 12)]], [[(2, 3), (6, 7), (10, 13)], [(3, 4), (6, 7)]], [[(3, 4), (8, 9), (12, 13)], [(4, 5), (8, 9), (12, 13)]],
        [[(5, 8), (12, 13)], [(2, 5), (8, 9)]], [[(5, 6), (9, 12)], [(2, 4), (9, 10), (12, 13)]], [[(3, 4), (7, 8), (10, 11)], [(2, 3), (8, 9), (12, 13)]],
        [[(2, 5), (7, 8)], [(2, 3), (8, 9), (12, 13)]])]
    return out


def history(rounds, q):
    """for every layer l what a seam does in the rounds l - 1, l, l + 1, l + 2: joined (1), apart (0), before the start (s), after the end (e).  A detector of layer l compares the rounds l and l + 1; every error
    that triggers it lies there, and the detectors that such an error triggers as well lie in the layers l - 1, l and l + 1: whether they exist is decided within the four rounds"""
    on = {t for a, b in q for t in range(a, b + 1)}
    state = lambda t: "s" if t < 1 else "e" if t > rounds else "1" if t in on else "0"                # noqa: E731
    return ["".join(state(t) for t in range(l - 1, l + 3)) for l in range(rounds + 1)]


def complete(circuits):
    """nothing else can happen: every history that a seam can have occurs at distance 3, 5 and 7, and at distance 3, where an error can be next to two seams, every pair of histories of neighbouring seams"""
    def ways(t, last, q):
        yield q
        for a in range(t, last):
            for b in range(a + 1, last):
                yield from ways(b + 2, last, q + [(a, b)])
    can = {h for rounds in range(1, 10) for q in ways(2, rounds, []) for h in history(rounds, q)}      # joinings of two rounds or more, one round apart or more, not in the first round and not in the last
    ends = lambda h: "".join(x if x in "se" else "." for x in h)                                      # noqa: E731
    pairs = {(a, b) for a in can for b in can if ends(a) == ends(b)}
    for d, rounds, seams in circuits:
        H = [history(rounds, q) for q in seams]
        assert all(set(h) <= can for h in H), "a history that was not thought of: stop"
    for d in (3, 5, 7):
        there = {h for e, rounds, seams in circuits if e == d for q in seams for h in history(rounds, q)}
        assert there == can, "a history is missing: stop"
    there = {x for e, rounds, seams in circuits if e == 3 for q, z in zip(seams, seams[1:]) for x in zip(history(rounds, q), history(rounds, z))}
    assert there == pairs, "a pair of histories is missing: stop"
    return len(can), len(pairs)


def main(out):
    t = time.time()
    m = json.load(open(os.path.join(HERE, "kinds_stim_Z.json"), encoding="utf-8"))
    U = [tuple(u) for u in m["displacements"]]                                                    # coordinates of the memory: row, column, layer
    inner = next(k for k in m["kinds"] if all(k[:12]))
    found = None
    for sx in (1, -1):                                                                            # the memory's coordinates against ours: rows and columns change places, perhaps one of them is turned around
        for sy in (1, -1):
            V = [(sy * u[1], sx * u[0], u[2]) for u in U]
            try:
                near, _side = read(5, 10, [[(4, 7)]], V)
            except AssertionError:
                continue
            if any([z.get(v, 0) for v in V] == inner[:12] for z in near.values()):
                found = (sx, sy, V)
    assert found, "the interior is not that of the memory: stop"
    sx, sy, V = found
    seen, new, first, read_ = {}, {}, None, [one_joining(), more_joinings()]
    histories = complete(read_[0] + read_[1])
    for part in read_:
        for d, rounds, seams in part:
            near, side = read(d, rounds, seams, V)
            name = "%d, %d rounds, %s" % (d, rounds, " / ".join(", ".join("%d-%d" % q for q in s) for s in seams))
            for a, z in near.items():
                f = tuple(z.get(v, 0) for v in V) + (sum(side[a].values()),)
                if f not in seen:
                    seen[f] = name
                    new[name] = new.get(name, 0) + 1
        first = first or len(seen)
    old = {tuple(k[:12]) for k in m["kinds"]}
    res = {"circuit": "patches in a row, joined and separated", "basis": "Z", "unit": "p/15", "displacements": [list(u) for u in U], "rows turned": sx, "columns": {"axis": 1, "toward right": sy},
           "layers": {"axis": 2, "toward after": 1}, "kinds": sorted(seen), "new_kinds_by_circuit": new, "circuits with one joining": len(read_[0]), "circuits with more": len(read_[1]), "kinds in circuits with one joining": first,
           "histories of a seam": histories[0], "pairs of histories": histories[1]}
    json.dump(res, open(out, "w", encoding="utf-8"))
    print("%d histories of a seam and %d pairs, all of them read" % histories)
    print("%d circuits with one joining and %d with more: %d kinds of surroundings, %d of them already with one joining, %d with other edges than any detector of the memory; new ones by circuit: %s; "
          "largest probability of an edge %d p/15, of the edges to sides %d; %.0f s" % (len(read_[0]), len(read_[1]), len(seen), first, len({k[:12] for k in seen} - old), new, max(max(k[:12]) for k in seen),
                                                                                       max(k[12] for k in seen), time.time() - t))


if __name__ == "__main__":
    main(sys.argv[1])
