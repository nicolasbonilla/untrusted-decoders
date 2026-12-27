#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
joint_measurement.py -- the check for an operation between two logical qubits: the product Z1 Z2 of two surface-code patches is measured by lattice surgery.

Two patches of d x d qubits lie side by side with one empty column between them.  They are watched for T1 rounds; then the column is prepared in |+> and the checks of the joined patch of
2d + 1 columns are measured for T2 rounds; then the column is measured in the X basis and the patches are watched for T3 rounds more, until all their qubits are read out in the Z basis.
The product of the d + 1 new Z checks in their first round is the outcome, Z1 Z2.  It is wrong if a chain of faults crosses the seam in time, from the round of joining to the round of
splitting, or comes to the seam from an outer side.  This is an error that no memory experiment has.  The patches start in |00>, so that the right outcome is known.

Bits: 0 the outcome Z1 Z2, 1 and 2 the bits Z1 and Z2 of the patches at the end.  The noise is that of Stim's own memory circuits with all four strengths equal to p (circuit B of the paper),
with the same gates; without the join each patch is such a memory (the test compares them).

    python joint_measurement.py test
    python joint_measurement.py count D P RUNS SEED OUT.json                  ordinary runs
    python joint_measurement.py draw  D P MARGIN KEPT SEED OUT.json [MEMORY]  critical runs, drawn as in exact_draw.py; MEMORY: "memory" for one patch alone with T2 rounds
Job task, kind "joint": tag, points [{"d", "p", "G", "kept", "limit_s", "bit", "T", "two"}], workers, seed.  "two": the second check too, inside the margin G of the first one.
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import exact_draw as ED                                                              # noqa: E402

MARGINS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
ORDER_X = ((1, 1), (1, -1), (-1, 1), (-1, -1))                                        # the last two qubits of an X check lie on a column: such a pair of flips does not help a chain along a row
ORDER_Z = ((1, 1), (-1, 1), (1, -1), (-1, -1))


def plaquettes(x0, x1, d):
    """checks of a patch with the columns x0 .. x1 - 1 and d rows: {(i, j): kind}, kind 0 for Z and 1 for X; X checks at the left and right sides, Z checks above and below"""
    out = {}
    for i in range(x0, x1 + 1):
        for j in range(d + 1):
            kind = (i + j) % 2
            if (i in (x0, x1) and kind == 0) or (j in (0, d) and kind == 1):
                continue
            out[(i, j)] = kind
    return out


def circuit(d, p, T=None, join=True):
    """T: rounds before, during and after the join (d, d, d).  join=False: the same patches, never joined"""
    import stim
    T1, T2, T3 = T or (d, d, d)
    left, right, seam = [[(x, y) for x in q for y in range(d)] for q in (range(d), range(d + 1, 2 * d + 1), (d,))]
    apart = {**plaquettes(0, d, d), **plaquettes(d + 1, 2 * d + 1, d)}
    joined = plaquettes(0, 2 * d + 1, d)
    number = {}
    for q in left + seam + right:
        number[("q", q)] = len(number)
    for q in sorted(set(apart) | set(joined)):
        number[("c", q)] = len(number)
    c = stim.Circuit()
    for (what, (a, b)), k in number.items():
        c.append("QUBIT_COORDS", [k], (2 * a + 1, 2 * b + 1) if what == "q" else (2 * a, 2 * b))
    records = [0]

    def measure(gate, targets, *noise):
        c.append(gate, targets, *noise)
        first = records[0]
        records[0] += len(targets)
        return range(first, first + len(targets))

    def rec(ks):
        return [stim.target_rec(k - records[0]) for k in ks]

    def round_(checks, qubits):
        """one round of Stim's standard circuit on these checks; returns {check: record}"""
        have = set(qubits)
        X = [number[("c", q)] for q in checks if checks[q] == 1]
        c.append("TICK")
        c.append("DEPOLARIZE1", [number[("q", q)] for q in qubits], p)
        c.append("H", X)
        c.append("DEPOLARIZE1", X, p)
        c.append("TICK")
        for k in range(4):
            pairs = []
            for (i, j), kind in checks.items():
                dx, dy = (ORDER_X if kind else ORDER_Z)[k]
                q = (i - 1 + (dx + 1) // 2, j - 1 + (dy + 1) // 2)
                if q in have:
                    a, b = number[("c", (i, j))], number[("q", q)]
                    pairs += [a, b] if kind else [b, a]
            c.append("CX", pairs)
            c.append("DEPOLARIZE2", pairs, p)
            c.append("TICK")
        c.append("H", X)
        c.append("DEPOLARIZE1", X, p)
        c.append("TICK")
        A = [number[("c", q)] for q in checks]
        c.append("X_ERROR", A, p)
        r = measure("MR", A)
        c.append("X_ERROR", A, p)
        return dict(zip(checks, r))

    def detector(q, t, kind, ks):
        c.append("DETECTOR", rec(ks), (2 * q[0], 2 * q[1], t, kind))

    data = left + right
    start = [number[("q", q)] for q in data] + [number[("c", q)] for q in apart]
    c.append("R", start)
    c.append("X_ERROR", start, p)
    last, t = {}, 0
    for k in range(T1):
        now = round_(apart, data)
        for q, kind in apart.items():
            if q in last:
                detector(q, t, kind, [now[q], last[q]])
            elif kind == 0:
                detector(q, t, kind, [now[q]])
        last, t = now, t + 1
    if join:
        new = [number[("q", q)] for q in seam]
        c.append("RX", new)
        c.append("Z_ERROR", new, p)
        fresh = [q for q in joined if q not in apart]
        if any(joined[q] for q in fresh):
            raise SystemExit("a new X check: stop")
        c.append("R", [number[("c", q)] for q in fresh])
        c.append("X_ERROR", [number[("c", q)] for q in fresh], p)
        for k in range(T2):
            now = round_(joined, left + seam + right)
            for q, kind in joined.items():
                if q in last:
                    detector(q, t, kind, [now[q], last[q]])
            if k == 0:
                product = [now[q] for q in joined if joined[q] == 0 and q[0] in (d, d + 1)]
                c.append("OBSERVABLE_INCLUDE", rec(product), 0)
            last, t = now, t + 1
        c.append("Z_ERROR", new, p)
        out = dict(zip(seam, measure("MX", new)))
    else:
        for k in range(T2):
            now = round_(apart, data)
            for q, kind in apart.items():
                detector(q, t, kind, [now[q], last[q]])
            last, t = now, t + 1
    for k in range(T3):
        now = round_(apart, data)
        for q, kind in apart.items():
            more = [out[(d, y)] for y in (q[1] - 1, q[1])] if join and k == 0 and kind == 1 and q[0] in (d, d + 1) else []
            detector(q, t, kind, [now[q], last[q]] + more)
        last, t = now, t + 1
    ends = [number[("q", q)] for q in data]
    c.append("X_ERROR", ends, p)
    out = dict(zip(data, measure("M", ends)))
    for (i, j), kind in apart.items():
        if kind == 0:
            detector((i, j), t, kind, [last[(i, j)]] + [out[q] for q in ((i - 1, j - 1), (i - 1, j), (i, j - 1), (i, j)) if q in out])
    c.append("OBSERVABLE_INCLUDE", rec([out[(0, y)] for y in range(d)]), 1)
    c.append("OBSERVABLE_INCLUDE", rec([out[(2 * d, y)] for y in range(d)]), 2)
    return c


class Bit(ED.Exact):
    """one bit of any circuit whose events are chains between two sides; the interface of exact_draw.Exact"""

    def __init__(self, c, bit=0):
        import stim
        from one_kind_graph import Graph
        self.circuit = c
        dem = c.detector_error_model(decompose_errors=True)
        alone = stim.DetectorErrorModel()                                            # only this bit, under the number 0
        for line in dem.flattened():
            if line.type == "error":
                keep = [q for q in line.targets_copy() if not q.is_logical_observable_id() or q.val == bit]
                keep = [stim.target_logical_observable_id(0) if q.is_logical_observable_id() else q for q in keep]
                while keep and keep[-1].is_separator():
                    keep.pop()
                while keep and keep[0].is_separator():
                    keep.pop(0)
                if keep:
                    alone.append("error", line.args_copy(), keep)
            elif line.type == "detector":
                alone.append(line)
        g = Graph(alone)
        self.graph, self.n, self.m, self.p, self.w = g, g.n, g.m, g.p.astype(float), g.w.astype(float)
        swap = lambda x: np.where(x == g.n + 1, g.n, np.where(x == g.n, g.n + 1, x))                                    # noqa: E731    side 1 comes first
        self.u, self.v = swap(np.asarray(g.u)), swap(np.asarray(g.v))
        self.build()


def model(pt):
    d, p = pt["d"], pt["p"]
    if pt.get("memory"):
        import stim
        c = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=pt.get("T", [d] * 3)[1], after_clifford_depolarization=p, before_measure_flip_probability=p,
                                   after_reset_flip_probability=p, before_round_data_depolarization=p)
        return Bit(c)
    return Bit(circuit(d, p, pt.get("T")), pt.get("bit", 0))


def shares(D, G=None):
    """numbers of runs: errors of matching (a tie counts half), open runs in which it is right or wrong, for every margin"""
    tie = int((np.abs(D) < 1e-9).sum())
    ms = [g for g in MARGINS if G is None or g <= G + 1e-9]
    return {"margins": ms, "tie": tie, "P": int((D < -1e-9).sum()) + 0.5 * tie, "W": [int((D <= g + 1e-9).sum()) for g in ms], "B": [int((D < -g - 1e-9).sum()) for g in ms]}


def behind(D, wrong, margins):
    """errors of a decoder behind the check, for every margin: the check insists on a wrong answer, or the run is open and the decoder errs"""
    return [int(((D < -g - 1e-9) | ((np.abs(D) <= g + 1e-9) & wrong)).sum()) for g in margins]


def two(D, J, wrong, G, margins=(1.0, 2.0, 3.0)):
    """both checks: beyond the margin G the sign of D, inside it the sign of J (the gap of correlated matching, both kinds of events) unless |J| <= g.  Numbers of runs"""
    out, far = (np.abs(D) > G + 1e-9), D < -G - 1e-9
    tie = ~out & (np.abs(J) < 1e-9)
    return {"far": int(far.sum()), "J": int((far | (~out & (J < -1e-9))).sum()) + 0.5 * int(tie.sum()), "margins": list(margins),
            "W": [int((far | (~out & (J <= g + 1e-9))).sum()) for g in margins], "B": [int((far | (~out & (J < -g - 1e-9))).sum()) for g in margins],
            "correlated": [int((far | (~out & ((J < -g - 1e-9) | ((np.abs(J) <= g + 1e-9) & wrong)))).sum()) for g in margins]}


def _draw(a):
    import pymatching
    import drawn_decoders as DD
    pt, seed, kept, limit = a
    M = model(pt)
    t0 = time.time()
    draw = ED.Draw(M, pt["G"], seed)
    whole = DD.Whole(M)
    both = pymatching.Matching.from_detector_error_model(M.circuit.detector_error_model(decompose_errors=True), enable_correlations=True)          # correlated matching, all events
    inner = None
    if pt.get("two"):
        import inner as IN
        inner = IN.Inner(M)
    ready, pairs, D, bad, J = time.time() - t0, 5000, [], [], []
    while draw.kept < kept and time.time() - t0 < limit:
        t1 = time.time()
        row, edge, dd, side = draw.some(pairs)
        if len(dd):
            dets, truth = whole.events(*whole.complete(row, edge, len(dd), draw.rng), len(dd))
            D.append(dd)
            bad.append(both.decode_batch(dets, enable_correlations=True)[:, pt.get("bit", 0)].astype(np.int64) != truth.astype(np.int64))
            if inner:
                J.append(inner.joint(dets, side[:, -1].astype(np.int64), dd)[0])
        pairs = int(min(max(pairs * 10 / max(time.time() - t1, 0.5), 2000), 400000))
    D, bad = (np.concatenate(D), np.concatenate(bad)) if D else (np.zeros(0), np.zeros(0, dtype=bool))
    s = shares(D, pt["G"])
    if inner:
        s["both"] = two(D, np.concatenate(J) if J else np.zeros(0), bad, pt["G"])
    return {**pt, "seed": seed, "nodes": M.n, "edges": M.m, "scale": draw.walks.scale, "tilt": draw.walks.s, "states": draw.walks.states, "pairs": draw.pairs, "kept": draw.kept,
            "seconds": round(time.time() - t0, 1), "seconds to list": round(ready, 1), "correlated": behind(D, bad, s["margins"]), **s}


def _count(a):
    pt, seed, runs = a
    M = model(pt)
    t0 = time.time()
    D = ED.counted(M, runs, seed, batch=min(20000, max(200, int(4e7 // max(M.m, 1)))))
    return {**pt, "seed": seed, "nodes": M.n, "edges": M.m, "runs": len(D), "seconds": round(time.time() - t0, 1), **shares(D)}


def reading(rows):
    """W/P, P/B, sqrt(WB)/P and their standard errors from rows of the same point"""
    q = rows[0]
    P, W, B, tie = sum(r["P"] for r in rows), np.sum([r["W"] for r in rows], axis=0, dtype=float), np.sum([r["B"] for r in rows], axis=0, dtype=float), sum(r["tie"] for r in rows)
    if "pairs" in q:
        a = 1 / sum(r["pairs"] / r["scale"] for r in rows)
    else:
        a = 1 / sum(r["runs"] for r in rows)
    out = {k: q[k] for k in ("d", "p", "T", "bit", "memory", "G", "nodes", "edges") if k in q}
    out.update({"failures of matching": P, "P": a * P, "P.se": a * math.sqrt(max(P - tie / 4, 1)), "margins": q["margins"], "bound": q.get("scale"), "W/P": [], "P/B": [], "mean": [], "mean.se": []})
    for w, b in zip(W, B):
        right, wrong = w - P, P - b                                                  # the three groups B, P - B and W - P are independent, up to the ties
        out["W/P"].append(w / P if P else None)
        out["P/B"].append(P / b if b else None)
        out["mean"].append(math.sqrt(w * b) / P if P and b else None)
        # ln(W B / P^2) / 2 : derivatives with respect to the three counts
        se = 0.5 * math.sqrt(b * (1 / w + 1 / b - 2 / P) ** 2 + wrong * (1 / w - 2 / P) ** 2 + right / w ** 2) if P and b else None
        out["mean.se"].append(se)
    if "correlated" in q:
        C = np.sum([r["correlated"] for r in rows], axis=0, dtype=float)
        out["correlated/P"] = [c / P if P else None for c in C]
        out["correlated/P.se"] = [math.sqrt(c * (1 + c / P) / P ** 2) if P else None for c in C]
    return out


def run(job, task, out_dir, log=print):
    w, seed = task.get("workers", 4), task.get("seed", 1)
    rows = []
    for k, pt in enumerate(task["points"]):
        todo = [(pt, seed + 1000 * k + i, math.ceil(pt["kept"] / w), pt.get("limit_s", 3600)) for i in range(w)]
        with mp.get_context("spawn").Pool(w) as pool:
            got = pool.map(_draw, todo, chunksize=1)
        rows += got
        with open(os.path.join(out_dir, "%s_joint.json" % task["tag"]), "w", encoding="utf-8") as f:
            json.dump(rows, f)
        r = reading(got)
        log("%s d %d p %g %s: P %.4g, W/P %s, mean %s, %d kept, %.0f s" % (task["tag"], pt["d"], pt["p"], "memory" if pt.get("memory") else "bit %d" % pt.get("bit", 0), r["P"],
            ["%.2f" % x for x in r["W/P"][:6]], ["%.3f" % x if x else "-" for x in r["mean"][:6]], sum(q["kept"] for q in got), max(q["seconds"] for q in got)))
    return rows


def test():
    import stim
    for d in (3, 5):
        c = circuit(d, 0.001)
        dem = c.detector_error_model(decompose_errors=True)                          # fails if a detector or a bit is not fixed without noise
        for bit in (0, 1, 2):
            one = stim.Circuit(str(c).replace("OBSERVABLE_INCLUDE(%d)" % bit, "OBSERVABLE_INCLUDE(9)"))
            keep = "\n".join(x for x in str(one).split("\n") if "OBSERVABLE_INCLUDE" not in x or "(9)" in x)
            n = len(stim.Circuit(keep).shortest_graphlike_error(canonicalize_circuit_errors=True))
            if n != d:
                raise SystemExit("bit %d at d = %d needs %d faults: stop" % (bit, d, n))
        print("d %d: %d qubits, %d detectors, %d mechanisms; each of the three bits needs %d faults" % (d, c.num_qubits, c.num_detectors, dem.num_errors, d))
    # without noise: no events, and the outcome is the product of the two bits for all four pairs of bits
    for d in (3, 5):
        c = circuit(d, 0.0)
        text = str(c).split("\n")
        k = next(i for i, x in enumerate(text) if x.startswith("R "))
        for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
            flips = [x * d for x in range(d)] * a + [d * d + d + x * d for x in range(d)] * b            # logical X: the first row of a patch
            m = stim.Circuit("\n".join(text[:k + 1] + (["X " + " ".join(map(str, flips))] if flips else []) + text[k + 1:])).compile_sampler(seed=7).sample(100)
            events, bits = c.compile_m2d_converter(skip_reference_sample=True).convert(measurements=m, separate_observables=True)
            if events.any() or (bits != np.array([a ^ b, a, b], dtype=bool)).any():
                raise SystemExit("the outcome is not Z1 Z2: stop")
    print("without noise the outcome is Z1 Z2 for all four pairs of bits (d = 3, 5)")
    # patches that are never joined are two of Stim's memories
    for d in (3, 5):
        a, b = Bit(circuit(d, 0.002, (d, d, d), join=False), 1), model({"d": d, "p": 0.002, "memory": 1, "T": [0, 3 * d, 0]})
        x, y = np.sort(a.w), np.sort(b.w)
        if a.m != b.m or a.n != b.n or np.abs(x - y).max() > 1e-9:
            raise SystemExit("a patch alone is not Stim's memory: stop (%d and %d edges)" % (a.m, b.m))
        print("d %d: one patch that is never joined has the graph of Stim's memory: %d detectors of one kind, %d edges, the same weights" % (d, a.n, a.m))
    # drawn against counted
    for pt, runs, kept in (({"d": 3, "p": 0.002}, 2_000_000, 200_000), ({"d": 5, "p": 0.003}, 600_000, 200_000)):
        a, b = reading([_draw(({**pt, "G": 4.0}, 5, kept, 600))]), reading([_count((pt, 6, runs))])
        z = (a["P"] - b["P"]) / math.hypot(a["P.se"], b["P.se"])
        print("d %d, %g: P drawn %.4g(%.2g), counted %.4g(%.2g): %.1f standard errors; W/P %s and %s; mean %s and %s" % (pt["d"], pt["p"], a["P"], a["P.se"], b["P"], b["P.se"], z,
              ["%.3f" % q for q in a["W/P"][:6]], ["%.3f" % q for q in b["W/P"][:6]], ["%.3f" % q for q in a["mean"][:6]], ["%.3f" % q for q in b["mean"][:6]]))
        if abs(z) > 4:
            raise SystemExit("drawn and counted do not agree: stop")
    print("ok")


def main(a):
    if not a or a[0] == "test":
        return test()
    d, p = int(a[1]), float(a[2])
    if a[0] == "count":
        row = _count(({"d": d, "p": p}, int(a[4]), int(float(a[3]))))
        path = a[5]
    else:
        pt = {"d": d, "p": p, "G": float(a[3])}
        if len(a) > 7 and a[7] == "memory":
            pt["memory"] = 1
        row = _draw((pt, int(a[5]), int(float(a[4])), 3600))
        path = a[6]
    with open(path, "w", encoding="utf-8") as f:
        json.dump([row], f)
    r = reading([row])
    print({k: r[k] for k in ("d", "p", "nodes", "edges", "failures of matching", "P", "P.se", "bound")}, row["seconds"], "s")
    for g, w, b, m, s in zip(r["margins"], r["W/P"], r["P/B"], r["mean"], r["mean.se"]):
        k = r["margins"].index(g)
        print("g %-4g W/P %.3f  P/B %s  sqrt(WB)/P %s%s" % (g, w, "%.3f" % b if b else "-", "%.3f(%.3f)" % (m, s) if m else "-",
              "  correlated matching behind the check %.3f(%.3f)" % (r["correlated/P"][k], r["correlated/P.se"][k]) if "correlated/P" in r else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
