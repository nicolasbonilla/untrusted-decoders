#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
same_check.py -- the sums of dangerous_ways.py for any number of rounds ("strip-any") with exactly the weights of a certificate: one weight for each of the six directions of an
edge and one for each side, the same at every place.  So the sums for small distances and the closed formula of the certificate for large ones belong to one and the same check.

    python same_check.py TABLE.json D BASIS P K UNIT STEPS OUT.jsonl          TABLE: a certificate (circuit "ours") whose weights are multiples of UNIT
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dangerous_ways as DW  # noqa: E402


def class_weights(table, d, basis, E, h, unit):
    """the weight of every edge of the strip in units of UNIT, looked up by its direction"""
    from common import C
    import reopen as RO
    x = json.load(open(table, encoding="utf-8"))
    v = [tuple(a) for a in x["displacements"]]
    cls, n = [None] * 12, 0
    for j in range(12):
        if cls[j] is None:
            cls[j] = cls[v.index(tuple(-a for a in v[j]))] = n
            n += 1
    lat, geo = RO.Lattice(d, 7, basis), C.geometry(d)
    xy = np.rint(np.asarray(geo.x_coords if lat.own == 0 else geo.z_coords, dtype=float)).astype(int)
    assert len(xy) == h
    scale = [min(b - a for a, b in zip(sorted(set(xy[:, i].tolist())), sorted(set(xy[:, i].tolist()))[1:])) for i in (0, 1)]
    W = np.zeros(len(E), dtype=np.int64)
    for i, (a, b, s) in enumerate(E.tolist()):
        if b >= h:
            w = x["side_weights"][b - h]
        else:
            k = ((xy[b][0] - xy[a][0]) // scale[0], (xy[b][1] - xy[a][1]) // scale[1], s)
            w = x["weights"][cls[v.index(tuple(int(q) for q in k))]]
        assert w % round(1000 * unit) == 0, "the weights are no multiples of the unit: stop"
        W[i] = w // round(1000 * unit)
    return W, x


def main(a):
    t = time.time()
    table, d, basis, p, K, unit, steps = a[1], int(a[2]), a[3], float(a[4]), int(a[5]), float(a[6]), int(a[7])
    h, E, q = DW.strip_edges(d, basis, p, anywhere=True)
    W, x = class_weights(table, d, basis, E, h, unit)
    S = DW.Ways(h, E, q, unit)
    own = S.W.copy()
    # put the weights of the certificate in the place of those of the single edges
    S.W = W
    S.key = S.W * DW.ONE + S.b
    S.cost = np.stack([S.W[S.edge], -S.W[S.edge]], axis=1)
    S.keys = np.stack([S.key[S.edge], -S.key[S.edge]], axis=1)
    inner = ~S.first & ~S.last
    o = np.argsort(S.tail[inner], kind="stable")
    S.ev = S.key[S.edge][inner][o]
    S.tables = {}
    # the certificate assumes at most these probabilities
    w = float(np.max(S.W)) * unit
    low = high = 12 + 1.6 * w * math.sqrt(d)
    rec = {"d": d, "basis": basis, "p": p, "K": K, "unit": unit, "edges_per_round": len(E), "ends": True, "table": os.path.basename(table), "changed": int((own != W).sum()), "range": [round(low, 1), round(high, 1)]}
    r = rec["correlated"] = S.count(K, low, high, steps, small=os.environ.get("SMALL") == "1")
    rec["weights"], rec["seconds"] = sorted(set(S.W.tolist())), time.time() - t
    with open(a[8], "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    print("d=%d %s p=%g: " % (d, basis, p) + ("no convergence" if r is None else ", ".join("g=%s %.3g" % (g, DW.value(r, g)) for g in ("0.0", "3.0", "6.0")) + " (rest %.0g)" % r["3.0"]["rest"])
          + "; %d of %d edges with a weight of their own before; %.0f s" % (rec["changed"], len(E), rec["seconds"]), flush=True)


if __name__ == "__main__":
    main(sys.argv)
