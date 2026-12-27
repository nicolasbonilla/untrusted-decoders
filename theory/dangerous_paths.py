#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dangerous_paths.py -- the expected number of DANGEROUS paths on the decoding graph of a circuit: simple paths between the two sides whose cost

    c(P) = weight of the edges of P that are not faults - weight of its faults

is at most g, and that no single edge shortens.  Every wrong answer that passes the check with margin g comes with at least one such path
(Theorem 4), so this number bounds the probability of a wrong answer of EVERY decoder behind the check.

minimal_paths.py bounds it with one exponential function of the cost.  Here the distribution of the cost is carried along, step by step, so
that only paths with cost <= g are counted.  The weights of the check are whole multiples of UNIT nats (any weights are allowed in the theorem;
the probabilities of the faults are the true ones).  What falls off the range of costs, or has not arrived after the last step, is bounded with
the exponential function and added.

    python dangerous_paths.py D T BASIS P UNIT STEPS OUT       -> json line with the bound for a list of margins
"""
import json
import math
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import explicit_bound as EB  # noqa: E402
import minimal_paths as MP  # noqa: E402

MARGINS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0)


class Dangerous(MP.Minimal):
    """transitions between (directed edge, fault bit); nothing may turn back, and no piece of two steps may be shortened by an edge"""

    def __init__(self, n, a, b, p, unit, kind="correlated"):
        """correlated: p becomes at least the sum of the probabilities of all errors that are the edge, and an edge without a fault has the
        factor 1 (see strip_paths.py); independent: edges that fail independently, as in the sampled shots"""
        self.unit, self.kind = unit, kind
        super().__init__(n, a, b, p)

    def set_weights(self):
        self.W = np.maximum(np.rint(np.log((1 - self.p) / self.p) / self.unit).astype(np.int64), 1)
        self.w = self.W * self.unit
        self.cost = np.stack([self.W[self.edge], -self.W[self.edge]], axis=1)
        h = self.chord(self.tail[self.pi], self.head[self.pj])
        has = h >= 0
        wh = np.where(has, self.W[np.maximum(h, 0)], 0)
        for x in (0, 1):
            for y in (0, 1):
                self.A[:, x, y] = ~(has & (self.cost[self.pi, x] + self.cost[self.pj, y] >= wh))
        rows, cols = [], []
        for x in (0, 1):
            for y in (0, 1):
                q = np.flatnonzero(self.A[:, x, y] & ~self.last[self.pi])
                rows.append(2 * self.pj[q] + y)
                cols.append(2 * self.pi[q] + x)
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        self.M = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(2 * self.k, 2 * self.k))

    def run(self, steps, reach, s=0.46, margins=MARGINS, log=None):
        pe = self.p[self.edge]
        prob = (np.stack([1 - pe, pe], axis=1) if self.kind == "independent" else np.stack([np.ones(len(pe)), -0.5 * np.log1p(-2 * pe)], axis=1)).ravel()
        cost = self.cost.ravel()
        last, first = np.repeat(self.last, 2), np.repeat(self.first, 2)
        # V: sum over all ways to go on from a state to the other side of prob * exp(-s * cost), the state itself not counted
        letter = prob * np.exp(-s * self.unit * cost)
        Mt = self.M.T.tocsr()
        end = np.where(last, 1.0, 0.0)
        step = lambda z: Mt @ (letter * z)                                             # noqa: E731
        V, u = end.copy(), np.ones(len(end))
        for it in range(20000):                                                        # from below
            N, nu = end + step(V), 1.0 + step(u)
            done = max(np.max(np.abs(N - V)), np.max(np.abs(nu - u) / nu)) < 1e-10
            V, u = N, nu
            if done:
                break
        assert done and np.all(1.0 + step(1.001 * u) <= 1.001 * u), "the sum does not converge"
        V = V + 1e-9 * 1.001 * u                                                       # a super-solution ...
        assert np.all(end + step(V) <= V), "not a super-solution"
        for it in range(3000):                                                         # ... stays one when the map is applied, and comes down
            N = end + step(V)
            done = np.max(1 - N / np.maximum(V, 1e-300)) < 1e-10
            V = N
            if done:
                break
        V = V * (1 + 1e-9)
        lo, hi = -int(reach / self.unit), int(reach / self.unit)
        nb = hi - lo + 1
        groups = [(v, np.flatnonzero(cost == v)) for v in np.unique(cost)]
        fact = np.exp(-s * self.unit * (np.arange(nb) + lo))
        T = np.zeros((2 * self.k, nb))
        at = np.flatnonzero(first)
        T[at, cost[at] - lo] = prob[at]
        out, lost, t0 = np.zeros(nb), 0.0, time.time()
        for n in range(1, steps + 1):
            out += T[last].sum(axis=0)
            T[last] = 0.0
            alive = float(((T @ fact) * V).sum())
            if n == steps or alive < 1e-30:
                lost += alive
                break
            R = self.M @ T
            T = np.zeros_like(R)
            for v, rows in groups:
                X = R[rows] * prob[rows, None]
                if v > 0:
                    T[rows, v:] = X[:, :nb - v]
                    cut, base = X[:, nb - v:], np.arange(nb - v, nb) + lo + v
                else:
                    T[rows, :nb + v] = X[:, -v:]
                    cut, base = X[:, :-v], np.arange(0, -v) + lo + v
                lost += float(((cut @ np.exp(-s * self.unit * base)) * V[rows]).sum())
            if log and n % 10 == 0:
                log("step %d: %.0f s, on the way %.3g" % (n, time.time() - t0, alive))
        cum = np.cumsum(out)
        rec = {}
        for g in margins:
            k = int(math.floor(g / self.unit + 1e-9))
            rec[str(g)] = {"paths": float(cum[k - lo]), "rest": float(lost * math.exp(s * g))}
        rec["chernoff_0"] = float((letter[first] * V[first]).sum())
        return rec


def main(a):
    d, T, basis, p, unit, steps, t = int(a[1]), int(a[2]), a[3], float(a[4]), float(a[5]), int(a[6]), time.time()
    g = EB.circuit_graph(d, T, basis, p)
    rec = {"d": d, "T": T, "basis": basis, "p": p, "unit": unit, "steps": steps}
    say = "d=%d T=%d %s p=%g: " % (d, T, basis, p)
    for kind in ("correlated", "independent"):
        M = Dangerous(g.n, g.a, g.b, g.p, unit, kind)
        M.set_weights()
        r = rec[kind] = M.run(steps, reach=float(os.environ.get("REACH", "120")))
        say += kind + " " + ", ".join("g=%s %.3g" % (x, r[x]["paths"] + r[x]["rest"]) for x in ("0.0", "3.0", "6.0")) + " (rest %.0g, one exponential %.3g); " % (r["3.0"]["rest"], r["chernoff_0"])
    rec["weights"], rec["seconds"] = sorted(set(M.W.tolist())), time.time() - t
    with open(a[7], "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(say + "%.0f s" % rec["seconds"], flush=True)


if __name__ == "__main__":
    main(sys.argv)
