#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
threshold_check.py -- does the decoding graph of a finite patch sit inside the endless one?  This is what carries the growth of the walks in the
interior (bulk_memory.py, threshold.py) over to every distance and every number of rounds.

For every patch: (i) every edge between two detectors has the displacement of an edge of the interior; (ii) its probability is not larger than
the one of the interior; (iii) two detectors whose displacement is that of an edge of the interior ARE joined by an edge; (iv) the largest
probability of an edge to a side, and the number of such edges per round.

    python threshold_check.py P D:T [D:T ...]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import explicit_bound as EB  # noqa: E402


def placed(d, T, basis, p):
    """graph of the patch and the coordinates (x, y, t) of its detectors"""
    g = EB.circuit_graph(d, T, basis, p)
    from common import C
    import reopen as RO
    lat, geo = RO.Lattice(d, T, basis), C.geometry(d)
    xy = np.asarray(geo.x_coords if lat.own == 0 else geo.z_coords, dtype=float)
    node_of = np.full(lat.nd, -1, dtype=np.int64)
    node_of[lat.det[lat.has]] = lat.has
    node = node_of[g.dets]
    if (node // ((T + 1) * lat.h) != lat.own).any():
        raise SystemExit("a detector of the other kind in the graph: stop")
    return g, np.concatenate([xy[node % lat.h], ((node // lat.h) % (T + 1))[:, None].astype(float)], axis=1)


def interior(p, basis="X", d=9):
    steps, ax = EB.bulk(p, basis, d)
    return {tuple(int(round(2 * x)) for x in s[0]): s[1] for s in steps}, ax


def check(d, T, basis, p, inner):
    g, xyt = placed(d, T, basis, p)
    X = np.rint(2 * xyt).astype(np.int64)
    r = {"edges": 0, "strange displacement": 0, "larger probability": 0, "missing edge": 0, "sides": 0}
    worst, side, start, joined = 0.0, 0.0, 0, set()
    for a, b, q in zip(g.a.tolist(), g.b.tolist(), g.p.tolist()):
        if a >= g.n or b >= g.n:
            r["sides"] += 1
            side = max(side, q)
            start += (a == g.S0) or (b == g.S0)
            continue
        r["edges"] += 1
        D = tuple((X[b] - X[a]).tolist())
        joined.add((a, b))
        joined.add((b, a))
        if D not in inner:
            r["strange displacement"] += 1
            continue
        worst = max(worst, q / inner[D])
        r["larger probability"] += q > inner[D] * (1 + 1e-9)
    at = {tuple(x): i for i, x in enumerate(X.tolist())}
    if len(at) != g.n:
        raise SystemExit("two detectors at one place")
    miss = {}
    for i, x in enumerate(X.tolist()):
        for D in inner:
            j = at.get((x[0] + D[0], x[1] + D[1], x[2] + D[2]))
            if j is not None and (i, j) not in joined:
                r["missing edge"] += 1
                miss[D] = miss.get(D, 0) + 1
    print("d=%d T=%d %s p=%g: %r, largest probability over the interior's %.6f, to a side %.4g (interior largest %.4g), edges to the first side per layer %.3f %s" % (
        d, T, basis, p, r, worst, side, max(inner.values()), start / (T + 1.0), miss if miss else ""), flush=True)
    return r


def main(a):
    p = float(a[1])
    bad = 0
    for basis in ("X", "Z"):
        inner, ax = interior(p, basis)
        print(basis, "interior, crossing axis", ax, {k: "%.4g" % v for k, v in sorted(inner.items())})
        for x in a[2:]:
            d, T = (int(y) for y in x.split(":"))
            r = check(d, T, basis, p, inner)
            bad += r["strange displacement"] + r["larger probability"] + r["missing edge"]
    print("exceptions:", bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
