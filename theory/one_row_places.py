"""The third level next to one more edge and one more row (one_row.py), on the same runs: a decoder that delivers its correction, checked place by place.

The correction and the lightest explanation differ in connected pieces (a side does not connect).  The check goes over to the decoder on every piece that changes the
answer and weighs at most g more there.  Only for the two broken decoders of one_row.py that are made from matchings, because their corrections are known.

usage: python one_row_places.py PACKAGE_FOLDER OUT.json
"""
import json
import sys

import numpy as np
import pymatching
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

import one_row as R

PART = 2000


def crossing(g, Z):
    """pieces of the edge sets Z (runs, edges): run and edge of every chosen edge, its piece, run of every piece, does it change the answer"""
    i, e = Z.nonzero()
    e = e.astype(np.int64)
    u, v = g.u[e], g.v[e]
    inner, other = np.where(u < g.n, u, v), np.where(u < g.n, v, u)
    two = other < g.n
    a, b = i * g.n + inner, (i * g.n + other)[two]
    nodes, inv = np.unique(np.concatenate([a, b]), return_inverse=True)
    A = sp.coo_matrix((np.ones(int(two.sum()), dtype=np.int8), (inv[:len(a)][two], inv[len(a):])), shape=(len(nodes), len(nodes)))
    k, lab = connected_components(A, directed=False)
    c = lab[inv[:len(a)]]
    run = np.zeros(k, dtype=np.int64)
    run[c] = i
    return i, e, c, run, np.bincount(c, weights=(other == g.n + 1), minlength=k).astype(np.int64) & 1


def main():
    rows = []
    for d, rounds, p, runs in R.POINTS[:4]:
        M, rng = R.Machine(d, rounds, p), np.random.default_rng(77)
        g, every = M.g, sp.identity(M.g.m, dtype=np.uint8, format="csc")
        wrong = np.where(rng.random(g.m) < 0.1, 0.3, g.w)
        best, bad = (pymatching.Matching.from_check_matrix(M.H, weights=w, faults_matrix=every) for w in (g.w, wrong))
        chunk, sampler = R.CHUNK[rounds], M.c.compile_detector_sampler(seed=100 * d + rounds)
        row = {"d": d, "rounds": rounds, "p": p, "runs": runs, "errors": {k: [0, 0] for k in ("reference", "another run", "wrong table")}}
        for _ in range(runs // chunk):
            shots, truth = sampler.sample(chunk, separate_observables=True)
            truth, ev = truth[:, 0].astype(np.uint8), shots[:, g.detectors].astype(np.uint8)
            before = np.roll(ev, 1, axis=0)
            for at in range(0, chunk, PART):
                y, y0, t = ev[at:at + PART], before[at:at + PART], truth[at:at + PART]
                E = best.decode_batch(y)
                a0 = (E @ (g.v == g.n + 1).astype(np.int64) + E @ (g.u == g.n + 1).astype(np.int64)) & 1
                for name, C in (("reference", E), ("another run", best.decode_batch(y0) ^ best.decode_batch(y ^ y0)), ("wrong table", bad.decode_batch(y))):
                    i, e, c, run, flips = crossing(g, sp.csr_matrix(E ^ C))
                    mine = C[i, e] > 0
                    more = np.bincount(c, weights=np.where(mine, g.w[e], -g.w[e]), minlength=len(run))
                    assert len(more) == 0 or more.min() > -1e-3
                    total = np.bincount(run[flips == 1], minlength=len(t)) & 1
                    take = (flips == 1) & (more <= R.MARGIN + 1e-9)
                    row["errors"][name][0] += int(((a0 ^ total) != t).sum())
                    row["errors"][name][1] += int(((a0 ^ (np.bincount(run[take], minlength=len(t)) & 1)) != t).sum())
        rows.append(row)
        P = row["errors"]["reference"][0]
        print("d=%d, %d rounds: reference %d; " % (d, rounds, P) + "; ".join("%s alone %.3f, places %.3f" % (k, a / P, b / P) for k, (a, b) in row["errors"].items()), flush=True)
        json.dump({"margin": R.MARGIN, "rows": rows}, open(sys.argv[2], "w", encoding="utf8", newline="\n"), indent=1)


if __name__ == "__main__":
    main()
