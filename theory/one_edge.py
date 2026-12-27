"""The whole check is one more edge.

The check with margin Gamma does what the best decoder would do with one more bit that shows the right answer and is wrong with probability 1 / (1 + Gamma).
In a decoding graph this bit is one more edge.  One side of the code becomes a detector (as for the difference between the two answers in arXiv:2312.04522); its
outcome is the answer of the untrusted decoder; the new edge hangs on it and has the weight ln Gamma.  A single matching then uses the new edge exactly if the
lightest explanation of the other answer is lighter by more than ln Gamma.

This program compares, on simulated memory experiments, the answers of that one matching with those of two matchings and a margin, and its time with the time of
ordinary matching of all events.

usage: python one_edge.py PACKAGE_FOLDER OUT.json     (PACKAGE_FOLDER holds the package `untrusted`)
"""
import json
import sys
import time

import numpy as np
import pymatching
import scipy.sparse as sp
import stim

sys.path.insert(0, sys.argv[1])
from untrusted.graph import Graph                                       # noqa: E402

MARGINS = (1.0, 2.0, 3.0, 4.0, 6.0)
POINTS = [(basis, d, d, p) for basis in "xz" for d in (3, 5, 7, 9, 13, 17, 21) for p in (0.001, 0.003, 0.005)]
POINTS += [("x", 7, 30, 0.003), ("x", 7, 100, 0.003), ("z", 13, 100, 0.003), ("x", 7, 300, 0.003), ("x", 7, 1000, 0.003)]


def with_edge(graph, margin):
    new = sp.csc_matrix((np.ones(1, dtype=np.uint8), ([graph.n], [0])), shape=(graph.n + 1, 1))
    used = np.zeros((1, graph.m + 1), dtype=np.uint8)
    used[0, graph.m] = 1
    return pymatching.Matching.from_check_matrix(sp.hstack([graph.H, new]).tocsc(), weights=np.append(graph.w, margin), faults_matrix=used)


def quickest(f, times=3):
    best = None
    for _ in range(times):
        t0 = time.perf_counter()
        out = f()
        t = time.perf_counter() - t0
        best = t if best is None else min(best, t)
    return best, out


def main():
    rng, rows = np.random.default_rng(20261224), []
    for basis, d, rounds, p in POINTS:
        c = stim.Circuit.generated("surface_code:rotated_memory_" + basis, distance=d, rounds=rounds, after_clifford_depolarization=p,
                                   before_round_data_depolarization=p, before_measure_flip_probability=p, after_reset_flip_probability=p)
        dem = c.detector_error_model(decompose_errors=True)
        graph, ordinary = Graph(dem), pymatching.Matching.from_detector_error_model(dem)
        n = int(min(40000, max(200, 6e5 / (d * d * rounds * (p / 0.005)) ** 1.15 * 8)))
        shots, truth = c.compile_detector_sampler(seed=d * 1000 + rounds + int(p * 1e5)).sample(n, separate_observables=True)
        shots, truth = shots.astype(np.uint8), truth[:, 0].astype(np.uint8)
        ordinary.decode_batch(shots[:20])
        t_ordinary, ref = quickest(lambda: ordinary.decode_batch(shots)[:, 0].astype(np.uint8))
        late = np.array([dem_t[-1] for _k, dem_t in sorted(c.get_detector_coordinates().items())])
        short = shots.copy()
        short[:, late == late.max()] = 0
        decoders = {"reference": ref, "incomplete": ordinary.decode_batch(short)[:, 0].astype(np.uint8), "coin": rng.integers(0, 2, n).astype(np.uint8), "liar": 1 - truth}
        x = np.zeros((n, graph.n + 1), dtype=np.uint8)
        x[:, :graph.n] = shots[:, graph.detectors]
        base = ((x[:, :graph.n].astype(np.int64) @ graph.parity) % 2).astype(np.uint8)
        two, weight = pymatching.Matching.from_check_matrix(graph.H, weights=graph.w), []
        for a in (0, 1):
            x[:, graph.n] = a ^ base
            weight.append(two.decode_batch(x, return_weights=True)[1])
        best, gap = (weight[1] < weight[0]).astype(np.uint8), np.abs(weight[1] - weight[0])
        row = {"basis": basis, "d": d, "layers": rounds + 1, "p": p, "runs": n, "ordinary_us": 1e6 * t_ordinary / n, "compared": 0, "different": 0, "time": {}, "errors": {}}
        for g in MARGINS:
            one = with_edge(graph, g)
            for name, answer in decoders.items():
                x[:, graph.n] = answer ^ base
                if g == 3.0:
                    one.decode_batch(x[:20])
                    t, used = quickest(lambda: one.decode_batch(x)[:, 0].astype(np.uint8))
                    row["time"][name] = t / t_ordinary
                    row["errors"][name] = [int((answer != truth).sum()), int(((answer ^ used) != truth).sum())]
                else:
                    used = one.decode_batch(x)[:, 0].astype(np.uint8)
                row["compared"] += n
                row["different"] += int(((answer ^ used) != np.where(gap <= g, answer, best)).sum())
        rows.append(row)
        print(basis, d, rounds, p, n, "different", row["different"], "time", {k: round(v, 2) for k, v in row["time"].items()}, flush=True)
    short = [r for r in rows if r["layers"] <= 101]
    total = {"runs": sum(r["runs"] for r in rows), "compared": sum(r["compared"] for r in rows), "different": sum(r["different"] for r in rows),
             "time": {k: [min(r["time"][k] for r in short), max(r["time"][k] for r in short)] for k in rows[0]["time"]}}
    json.dump({"margins": MARGINS, "rows": rows, "total": total}, open(sys.argv[2], "w", encoding="utf8", newline="\n"), indent=1)
    print(json.dumps(total))


if __name__ == "__main__":
    main()
