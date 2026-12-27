"""Where the share phi of the law of the trace comes from: it is read off the circuit, without any decoding.

    python -X utf8 -B trace_circuit.py OUT.json

At vanishing noise matching with one kind of events errs, for odd d, when t = (d + 1)/2 faults lie on a shortest path between the
two sides (the other t - 1 places of the path are the lighter explanation).  A fault leaves a TRACE if it also triggers events of the
other kind.  With no trace the best decoder errs as well, with one trace the two explanations weigh the same number of faults, with two
or more the true one is lighter.  The program sums the first-order probabilities of all choices of t places on all shortest paths,
split by the number of traces (none, one, more), layer by layer.  From the share of the first two it solves the law of the trace

    phi^t + t (1 - phi) phi^(t-1) = (none + one) / all

for phi.  Left out: paths that are one longer (a draw for matching), sets of faults that lie on several shortest paths (they are
counted once for every path), and the part of the draws that the best decoder wins.
"""
import sys, json, os, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "runs"), HERE]
import ladder as LA
import trace_law as TL

P = 1e-6
PLAN = (("ours", "X", range(3, 27, 2)), ("stim", "Z", range(3, 27, 2)), ("stim", "X", range(3, 27, 2)))


def count(code, basis, d):
    """sums over (shortest path, t of its places): [without a trace, with one, all], in units of P^t"""
    pt = {"code": code, "d": d, "T": d if code == "ours" else d + 1, "basis": basis, "p": P}
    if code == "ours":
        pt["unit"] = 0.5
    m = LA.Model(pt)
    g, e = m.graph, np.asarray(m.graph.of_mechanism, dtype=np.int64)
    mine, trace = set(int(x) for x in g.detectors), []
    for _q, pieces in g.mechanisms:
        s = set()
        for a, _f in pieces:
            s ^= set(a)
        trace.append(bool(s - mine))
    p, trace = np.array([q for q, _ in g.mechanisms]) / P, np.array(trace)
    q, q0, on = np.zeros(m.m), np.zeros(m.m), e >= 0
    np.add.at(q, e[on], p[on])
    np.add.at(q0, e[on & ~trace], p[on & ~trace])
    n, near = m.n, [[] for _ in range(m.n + 2)]
    for k, (a, b) in enumerate(zip(np.asarray(m.u).tolist(), np.asarray(m.v).tolist())):
        near[a].append((b, k))
        near[b].append((a, k))
    left, right = n + 1, n
    dist, layers = {left: 0}, [[left]]
    while right not in dist:
        new = []
        for a in layers[-1]:
            for b, _k in near[a]:
                if b not in dist:
                    dist[b] = dist[a] + 1
                    new.append(b)
        layers.append(new)
    assert dist[right] == d, (dist[right], d)
    t = (d + 1) // 2
    F = {left: np.zeros((t + 1, 3))}
    F[left][0, 0] = 1.0
    for layer in layers[:-1]:
        for a in layer:
            x = F.pop(a, None)
            if x is None:
                continue
            for b, k in near[a]:
                if dist.get(b) == dist[a] + 1:
                    y = F.setdefault(b, np.zeros((t + 1, 3)))
                    w = q[k] - q0[k]
                    y += x
                    y[1:, :] += q0[k] * x[:-1, :]
                    y[1:, 1] += w * x[:-1, 0]
                    y[1:, 2] += w * (x[:-1, 1] + x[:-1, 2])
    z = F[right][t]
    return z[0], z[1], z.sum(), q0.sum() / q.sum()


if __name__ == "__main__":
    out = []
    for code, basis, sizes in PLAN:
        for d in sizes:
            t0 = time.time()
            none, one, both, plain = count(code, basis, d)
            share = (none + one) / both
            out.append({"code": code, "basis": basis, "d": d, "loss": 1 / share, "phi": TL.solve(d, share), "one over none": one / none, "none": none / both, "share of all edges": plain})
            print("%s %s d=%d: loss %.3f, phi %.4f, one/none %.3f, share over all edges %.3f (%.0f s)" % (code, basis, d, 1 / share, out[-1]["phi"], one / none, plain, time.time() - t0), flush=True)
            json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1)
