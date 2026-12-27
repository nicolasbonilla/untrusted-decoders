"""One more row: the check while a computation runs.

A decoder that works in real time says after every round which answer it would give if the run ended now.  In the picture of one more qubit this qubit is then
measured in every round.  In the decoding graph side 1 of the code becomes one detector per layer.  Its outcome says whether the running answer has flipped in this
layer.  Each of these detectors has an edge of weight g of its own (the answer is overruled here), and neighbours in time are joined by an edge of weight h (a flip
reported a little early or late).  One matching gives the checked answer.

Whatever the decoder says, a wrong answer needs a path L across the code with w(L without F) - w(L in F) <= g, where F are the faults: else the matching would be
lighter without L and with the edge g at the end of L.  So the sum over paths that bounds every decoder is the same as for a check of the final bit.

Compared here, on simulated memory experiments: decoders alone, behind one more edge (the final bit), behind one more row.

usage: python one_row.py PACKAGE_FOLDER OUT.json     (PACKAGE_FOLDER holds the package `untrusted`)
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

MARGIN, STEP = 3.0, 1.0
POINTS = [(5, 50, 0.005, 100000), (7, 50, 0.005, 40000), (9, 50, 0.005, 20000), (7, 250, 0.005, 8000), (7, 1000, 0.003, 1500)]      # distance, rounds, noise, runs
CHUNK = {50: 10000, 250: 2000, 1000: 500}


def column(rows, n):
    return sp.csc_matrix((np.ones(len(rows), dtype=np.uint8), (rows, [0] * len(rows))), shape=(n, 1))


class Machine:
    def __init__(self, d, rounds, p):
        self.c = stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=rounds, after_clifford_depolarization=p,
                                        before_round_data_depolarization=p, before_measure_flip_probability=p, after_reset_flip_probability=p)
        self.dem = self.c.detector_error_model(decompose_errors=True)
        g = self.g = Graph(self.dem)
        X = self.c.get_detector_coordinates()
        self.layer_of = {i: int(X[i][-1]) for i in range(self.dem.num_detectors)}
        layer = np.array([self.layer_of[int(v)] for v in g.detectors])
        self.T = int(layer.max()) + 1
        at1 = np.flatnonzero((g.u == g.n + 1) | (g.v == g.n + 1))        # edges at side 1, and the layer of their detector
        inner = np.where(g.v[at1] == g.n + 1, g.u[at1], g.v[at1])
        self.B = sp.csc_matrix((np.ones(len(at1), dtype=np.uint8), (layer[inner], at1)), shape=(self.T, g.m))
        self.H = g.H[:g.n]                                              # without side 1
        self.free = self.matching(g.w)                                  # the reference: both sides free
        hub = sp.csc_matrix(g.H)
        self.forced = pymatching.Matching.from_check_matrix(hub, weights=g.w, faults_matrix=self.B)                     # the lightest explanation of a given answer
        one = np.zeros((1, g.m + 1), dtype=np.uint8)
        one[0, g.m] = 1
        self.edge = pymatching.Matching.from_check_matrix(sp.hstack([hub, column([g.n], g.n + 1)]).tocsc(), weights=np.append(g.w, MARGIN), faults_matrix=one)
        k = self.T
        new = sp.vstack([sp.csc_matrix((g.n, 2 * k - 1), dtype=np.uint8), sp.hstack([sp.identity(k, dtype=np.uint8), sp.diags([np.ones(k - 1), np.ones(k - 1)], [0, -1], shape=(k, k - 1), dtype=np.uint8)])])
        used = np.zeros((1, g.m + 2 * k - 1), dtype=np.uint8)
        used[0, g.m:g.m + k] = 1
        self.row = pymatching.Matching.from_check_matrix(sp.hstack([sp.vstack([self.H, self.B]), new]).tocsc(), weights=np.r_[g.w, np.full(k, MARGIN), np.full(k - 1, STEP)], faults_matrix=used)
        self.ordinary = pymatching.Matching.from_detector_error_model(self.dem)

    def matching(self, w):
        return pymatching.Matching.from_check_matrix(self.H, weights=w, faults_matrix=self.B)

    def correlated(self):
        """correlated matching of both kinds of events, with one observable for each layer of side 1"""
        out = stim.DetectorErrorModel()
        for line in self.dem.flattened():
            if line.type != "error":
                out.append(line)
                continue
            piece, targets = [], []
            for t in line.targets_copy() + [None]:
                if t is None or t.is_separator():
                    dets = [q.val for q in piece if q.is_relative_detector_id()]
                    if any(q.is_logical_observable_id() for q in piece):
                        piece = [q for q in piece if q.is_relative_detector_id()] + [stim.target_logical_observable_id(self.layer_of[dets[0]])]
                    targets += piece + ([] if t is None else [t])
                    piece = []
                else:
                    piece.append(t)
            out.append("error", line.args_copy(), targets)
        return pymatching.Matching.from_detector_error_model(out, enable_correlations=True)


def quickest(f, times=3):
    best = None
    for _ in range(times):
        t0 = time.perf_counter()
        f()
        t = time.perf_counter() - t0
        best = t if best is None else min(best, t)
    return best


def main():
    rows = []
    for d, rounds, p, runs in POINTS:
        M, rng = Machine(d, rounds, p), np.random.default_rng(77)
        g, corr = M.g, M.correlated()
        assert (g.parity == 0).all()                                     # the logical operator lies along side 1
        wrong_table = M.matching(np.where(rng.random(g.m) < 0.1, 0.3, g.w))                                              # one edge in ten is far too cheap
        chunk, row, sampler = CHUNK[rounds], None, M.c.compile_detector_sampler(seed=100 * d + rounds)
        for i in range(runs // chunk):
            shots, truth = sampler.sample(chunk, separate_observables=True)
            truth, ev = truth[:, 0].astype(np.uint8), shots[:, g.detectors].astype(np.uint8)
            ref, other = M.free.decode_batch(ev), np.roll(ev, 1, axis=0)
            says = {"reference": ref, "one round late": np.column_stack([np.zeros(chunk, np.uint8), ref[:, :-2], ref[:, -2] ^ ref[:, -1]]),
                    "correlated matching": corr.decode_batch(shots, enable_correlations=True)[:, :M.T].astype(np.uint8),
                    "another run": np.roll(ref, 1, axis=0) ^ M.free.decode_batch(ev ^ other), "wrong table": wrong_table.decode_batch(ev),
                    "liar": M.forced.decode_batch(np.column_stack([ev, 1 - truth]))}
            if row is None:
                row = {"d": d, "rounds": rounds, "p": p, "runs": runs, "errors": {k: [0, 0, 0] for k in says}, "time": {}}
                t0 = quickest(lambda: M.ordinary.decode_batch(shots))
                row["ordinary_us"] = 1e6 * t0 / chunk
            for name, s in says.items():
                assert s.shape == (chunk, M.T)
                answer = (s.sum(axis=1) % 2).astype(np.uint8)
                x, z = np.column_stack([ev, answer]), np.column_stack([ev, s])
                if i == 0:
                    row["time"][name] = [quickest(lambda: M.edge.decode_batch(x)) / t0, quickest(lambda: M.row.decode_batch(z)) / t0]
                for k, a in enumerate((answer, answer ^ M.edge.decode_batch(x)[:, 0], answer ^ M.row.decode_batch(z)[:, 0])):
                    row["errors"][name][k] += int((a != truth).sum())
        rows.append(row)
        P = row["errors"]["reference"][0]
        print("d=%d, %d rounds, %.1f %%, %d runs, reference %d, ordinary matching %.0f us" % (d, rounds, 100 * p, runs, P, row["ordinary_us"]))
        for name, (a, b, c) in row["errors"].items():
            print("   %-20s alone %7.3f   one edge %6.3f   one row %6.3f      time %.2f %.2f" % (name, a / P, b / P, c / P, *row["time"][name]), flush=True)
        json.dump({"margin": MARGIN, "step": STEP, "rows": rows}, open(sys.argv[2], "w", encoding="utf8", newline="\n"), indent=1)


if __name__ == "__main__":
    main()
