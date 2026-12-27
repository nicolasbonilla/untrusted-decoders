"""Weights that depend on the run, from the other kind of detectors (Appendix B of the paper).

The detectors that do not decide the bit are matched first.  A mechanism of probability p that is an edge e here and f there then counts for e with
SURE * p / P(f) if f is in that matching (P(f): the total probability of f) and with MISS * p if it is not.  The two constants were fixed on simulations
before processor data were read, and never tuned.  The guarantee holds for any weights that do not depend on the decoder's answer.
"""
import numpy as np
import pymatching

from .graph import odd

SURE, MISS = 0.9, 0.1
LEAST_WEIGHT, MOST_PROBABLE = 0.02, 0.49


class RunWeights:
    def __init__(self, graph):
        ids, ps, groups = {}, {}, {}
        for (p, _pieces), rest in zip(graph.mechanisms, graph.rest):
            for f in rest:
                ps.setdefault(ids.setdefault(f, len(ids)), []).append(p)
            if rest:
                groups[rest] = groups.get(rest, 0.0) + p
        P = np.array([odd(ps[k]) for k in range(len(ids))])
        self.there = np.array(sorted({d for f in ids for d in f}), dtype=int)
        place = {int(d): i for i, d in enumerate(self.there)}
        self.other = pymatching.Matching()
        for f, k in ids.items():
            w = np.log((1 - P[k]) / P[k])
            if len(f) == 2:
                self.other.add_edge(place[f[0]], place[f[1]], fault_ids={k}, weight=w)
            else:
                self.other.add_boundary_edge(place[f[0]], fault_ids={k}, weight=w)
        # contributions to ln(1 - 2 p) of every edge: without the other kind, if the partner was not matched, and if it was
        self.base, self.groups = np.zeros(graph.m), {}
        for (p, _pieces), e, rest in zip(graph.mechanisms, graph.of_mechanism, graph.rest):
            if e < 0:
                continue
            if not rest:
                self.base[e] += np.log(1 - 2 * p)
                continue
            unmatched = np.log(1 - 2 * MISS * p)
            self.base[e] += unmatched
            total = P[ids[rest[0]]] if len(rest) == 1 else groups[rest] + float(np.prod([P[ids[f]] for f in rest]))
            matched = np.log(1 - 2 * min(MOST_PROBABLE, SURE * p / total))
            self.groups.setdefault(tuple(ids[f] for f in rest), []).append((e, matched - unmatched))
        self.touch = {}
        for key in self.groups:
            for k in key:
                self.touch.setdefault(k, []).append(key)

    def __call__(self, run):
        """weights of the edges for one run, from the events of all detectors"""
        s = np.asarray(run)[self.there].astype(np.uint8)
        F = set(np.flatnonzero(self.other.decode(s[:self.other.num_detectors])).tolist())
        x, seen = self.base.copy(), set()
        for k in F:
            for key in self.touch.get(k, ()):
                if key not in seen and all(q in F for q in key):
                    seen.add(key)
                    for e, more in self.groups[key]:
                        x[e] += more
        y = np.minimum(np.exp(np.minimum(x, 0.0)), 1 - 1e-9)        # 1 - 2 p of every edge
        return np.maximum(np.log((1 + y) / (1 - y)), LEAST_WEIGHT)
