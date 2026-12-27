"""The decoding graph of one logical bit, as a graph with two sides.

A detector error model says which detectors every mechanism triggers and whether it flips the logical bit.  In a surface-code memory the detectors
fall into two kinds.  One kind decides the bit, and on it every mechanism is at most one edge: between two detectors, or between a detector and one of
the two sides of the code.  An explanation of the events flips the bit if it reaches side 1 an odd number of times (up to a parity that the events fix).
"""
import numpy as np
import scipy.sparse as sp


def mechanisms(dem, observable=0):
    """[(probability, [(detectors, flips the bit), ...]), ...]; the pieces of a mechanism are those separated by ^ in the model"""
    out = []
    for line in dem.flattened():
        if line.type != "error":
            continue
        pieces, dets, flip = [], set(), 0
        for t in line.targets_copy():
            if t.is_separator():
                pieces.append((tuple(sorted(dets)), flip))
                dets, flip = set(), 0
            elif t.is_relative_detector_id():
                dets ^= {t.val}
            elif t.is_logical_observable_id() and t.val == observable:
                flip ^= 1
        pieces.append((tuple(sorted(dets)), flip))
        out.append((line.args_copy()[0], pieces))
    return out


def odd(probabilities):
    """probability that an odd number of independent things happens"""
    x = 1.0
    for p in probabilities:
        x *= 1.0 - 2.0 * p
    return (1.0 - x) / 2.0


class Graph:
    """Nodes 0..n-1 are the detectors that decide the bit (`detectors`: their numbers in the model), n is side 0 and n + 1 is side 1.
    Edge e joins u[e] and v[e], has probability p[e] and weight w[e] = ln((1 - p) / p)."""

    def __init__(self, dem, observable=0):
        self.mechanisms = mechanisms(dem, observable)
        root = {}                                                   # the two kinds of detectors: an edge joins detectors of the same kind

        def find(a):
            while root.setdefault(a, a) != a:
                root[a] = root[root[a]]
                a = root[a]
            return a
        for _p, pieces in self.mechanisms:
            for dets, _flip in pieces:
                if len(dets) > 2:
                    raise ValueError("a piece with more than two detectors: make the model with decompose_errors=True")
                for d in dets:
                    root[find(d)] = find(dets[0])
        kinds = {find(dets[0]) for _p, pieces in self.mechanisms for dets, flip in pieces if flip and dets}
        if len(kinds) != 1:
            raise ValueError("the logical bit is not decided by one connected graph")
        kind = kinds.pop()
        self.detectors = np.array(sorted(d for d in root if find(d) == kind))
        self.n = len(self.detectors)
        node = {int(d): i for i, d in enumerate(self.detectors)}
        edges, self.of_mechanism, self.rest = {}, [], []            # `rest`: the pieces of a mechanism on the other kind
        for _p, pieces in self.mechanisms:
            here, flip, rest = set(), 0, []
            for dets, f in pieces:
                if dets and dets[0] in node:
                    here ^= {node[d] for d in dets}
                    flip ^= f
                elif dets:
                    rest.append(dets)
            if len(here) > 2 or (flip and not here):
                raise ValueError("a mechanism is not an edge of the graph of the logical bit")
            k = -1
            if here:
                k, f = edges.setdefault(tuple(sorted(here)), (len(edges), flip))
                if f != flip:
                    raise ValueError("two parallel edges with different effects on the logical bit")
            self.of_mechanism.append(k)
            self.rest.append(tuple(sorted(r for r in set(rest) if rest.count(r) % 2)))
        self.m = len(edges)
        ps = [[] for _ in range(self.m)]
        for (p, _pieces), k in zip(self.mechanisms, self.of_mechanism):
            if k >= 0:
                ps[k].append(p)
        self.p = np.array([odd(x) for x in ps])
        self.w = np.log((1 - self.p) / self.p)
        near = [[] for _ in range(self.n)]                          # parity of every detector along the graph; it tells the side of a boundary edge
        for key, (_k, flip) in edges.items():
            if len(key) == 2:
                near[key[0]].append((key[1], flip))
                near[key[1]].append((key[0], flip))
        self.parity = np.full(self.n, -1)
        self.parity[0], todo = 0, [0]
        while todo:
            a = todo.pop()
            for b, flip in near[a]:
                if self.parity[b] < 0:
                    self.parity[b] = self.parity[a] ^ flip
                    todo.append(b)
                elif self.parity[b] != self.parity[a] ^ flip:
                    raise ValueError("a loop flips the logical bit: this graph has no two sides")
        self.u, self.v = np.zeros(self.m, dtype=int), np.zeros(self.m, dtype=int)
        for key, (k, flip) in edges.items():
            self.u[k] = key[0]
            self.v[k] = key[1] if len(key) == 2 else self.n + (flip ^ self.parity[key[0]])
        # check matrix: one row per detector and one for side 1, so that a matching can be asked for either answer
        rows, cols = np.concatenate([self.u, self.v]), np.tile(np.arange(self.m), 2)
        keep = rows != self.n
        rows = np.where(rows == self.n + 1, self.n, rows)
        self.H = sp.csc_matrix((np.ones(keep.sum(), dtype=np.uint8), (rows[keep], cols[keep])), shape=(self.n + 1, self.m))
