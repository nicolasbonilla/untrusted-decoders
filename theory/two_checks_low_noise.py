#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
two_checks_low_noise.py -- what the theorem on two checks for square codes at low noise, Theorem S3(iii), asks of the circuits, read off every fault of whole experiments.

A crossing of the code goes over one gap between two columns after the other.  The theorem asks for this:

  near       the events of the other kind that a fault causes are at most one column away from the gap that it crosses (`far`), or from its column if it stays there (`far, stay`), and those of a
             fault that causes no event of the first kind lie in at most three neighboring columns (`span` 2);
  different  every edge that goes one column ahead can be caused by faults with different events of the other kind.  `other` is one minus the share of the most frequent pattern of such events in the
             probability of the edge, the least value over all edges.  Edges within the first or the last layer are listed on their own: the other kind of checks has no events before the first layer
             (and in circuit B none after the last), so that some of them leave no trace at all (`single` counts them).

What an edge can be caused by depends on its surroundings only.  `kinds` counts the different surroundings of the edges ahead: displacement, events of the other kind relative to it, probabilities.  From
some size on there are no new ones, so that the numbers hold for every larger code (`new` counts the kinds that the largest smaller experiment of the list does not have).

usage: python two_checks_low_noise.py OUT.json [largest distance]
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "runs"), os.path.join(HERE, "..", "runs"), HERE]
P = 1e-5


def faults(code, basis, d, T):
    """{(events of the kind that sees the answer, events of the other kind): probability over p}; place (column, row, layer) of every detector; the detectors of the first kind"""
    import stim
    from one_kind_graph import Graph
    if code == "A":
        import circuit as C
        c = C.build_circuit(d, T, basis, p=P)
        dem, w = C.dem_for_matching(c), C.detector_layout(d, T, basis)
        xyt = np.c_[w["x"], w["y"], w["round"]].astype(float)
    else:
        c = stim.Circuit.generated("surface_code:rotated_memory_" + basis.lower(), distance=d, rounds=T - 1, after_clifford_depolarization=P, before_measure_flip_probability=P,
                                   after_reset_flip_probability=P, before_round_data_depolarization=P)
        dem = c.detector_error_model(decompose_errors=True)
        w = c.get_detector_coordinates()
        xyt = np.array([w[i] for i in range(len(w))], dtype=float)
    g, out = Graph(dem), {}
    mine = sorted(int(x) for x in g.detectors)
    one = set(mine)
    for q, pieces in g.mechanisms:
        s = set()
        for a, _f in pieces:
            s ^= set(int(x) for x in a)
        k = (tuple(sorted(s & one)), tuple(sorted(s - one)))
        out[k] = out.get(k, 0.0) + q / P
    # the crossing goes along the axis on which the detectors of this kind keep off the two sides
    on = [i for i in (0, 1) if xyt[mine, i].min() > 0 and xyt[mine, i].max() < 2 * d]
    assert len(on) == 1, "no single direction of the crossing"
    place = np.c_[xyt[:, on[0]] / 2, xyt[:, 1 - on[0]] / 2, xyt[:, 2]]
    assert np.allclose(place, np.round(place)), "a detector between two columns"
    return out, place, one


def look(code, basis, d, T, before):
    F, at, one = faults(code, basis, d, T)
    first, last = at[sorted(one), 2].min(), at[sorted(one), 2].max()
    ahead, far, stay, span = {}, 0.0, 0.0, 0.0
    for (a, b), w in F.items():
        assert len(a) <= 2 and len(b) <= 2
        if not a:
            span = max(span, float(np.ptp(at[list(b), 0])))
            continue
        lo, hi = min(at[x, 0] for x in a), max(at[x, 0] for x in a)
        if len(a) == 1:                                                               # to the side next to it
            assert lo in (1.0, d - 1.0), "an edge to a side from the middle of the code"
            lo, hi = (0.0, 1.0) if lo == 1.0 else (d - 1.0, float(d))
        assert hi - lo in (0.0, 1.0), "an edge over more than one gap"
        out = max([0.0] + [max(lo - at[x, 0], at[x, 0] - hi) for x in b])
        if hi > lo:
            ahead.setdefault(a, []).append((w, b))
            far = max(far, float(out))
        else:
            stay = max(stay, float(out))
    inner, edge, single, kinds = [], [], 0, set()
    for a, z in ahead.items():
        w = np.array([q for q, _ in z])
        o = 1 - float(w.max() / w.sum())
        t = [at[x, 2] for x in a]
        if max(t) == first or min(t) == last:                                         # within the first or the last layer
            edge.append(o)
            single += o < 1e-9
        else:
            inner.append(o)
        base = at[min(a, key=lambda x: tuple(at[x]))]
        kinds.add((tuple(sorted(tuple(at[x] - base) for x in a)), len(a) == 1 and base[0] == 1, max(t) == first, min(t) == last,
                   tuple(sorted((tuple(sorted(tuple(at[x] - base) for x in b)), round(float(q), 3)) for q, b in z))))
    r = {"code": code, "basis": basis, "d": d, "layers": T, "edges ahead": len(ahead), "far": far, "far, stay": stay, "span": span, "other": min(inner), "other, mean": float(np.mean(inner)),
         "within the first or last layer": len(edge), "single": int(single), "kinds": len(kinds), "new": len(kinds - before)}
    print(r, flush=True)
    return r, kinds


if __name__ == "__main__":
    top = int(sys.argv[2]) if len(sys.argv) > 2 else 11
    out = []
    for c in "AB":
        for b in "XZ":
            seen = set()
            for d, T in [(d, T) for d in range(3, top + 1, 2) for T in (d, d + 2)]:
                r, k = look(c, b, d, T, seen)
                seen |= k
                out.append(r)
    json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1)
    print("far %g, far of those that stay %g, span %g, other %.4f" % tuple(f(r[k] for r in out) for f, k in ((max, "far"), (max, "far, stay"), (max, "span"), (min, "other"))))
