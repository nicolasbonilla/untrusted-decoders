#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
inner.py -- the difference of the weights of the two answers when matching looks at both kinds of detectors (two passes, PyMatching with correlations).

The answer is made a detector: every fault that touches side 1 of the graph of the bit also triggers one more detector, and matching is asked twice, for either value of it.  With correlations the
weight that comes back is the sum over both kinds in the second pass, T(a) = W_bit(a | other kind) + W_other(X_a), where the other kind is weighed given the explanation X_a of the first pass.  The
cost of the answer a for both kinds together is W_other + W_bit(a | other kind) or, the other way round, W_bit(a) + W_other(X_a); the mean of the two is (T(a) + W_other + W_bit(a)) / 2.  So

     J = [T(wrong) - T(right) + D] / 2

estimates the difference of the joint weights; D is the difference that the graph of the bit alone gives.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


class Inner(object):
    def __init__(self, model):
        import pymatching
        import stim
        g, m = model.graph, model
        self.nd, self.bit, self.n, self.parity = m.circuit.num_detectors, np.asarray(g.detectors), m.n, np.asarray(g.parity)
        out = []
        for (p, _pieces), e, rest in zip(g.mechanisms, g.of_mechanism, g.rest):
            parts = []
            if e >= 0:
                a, b = int(m.u[e]), int(m.v[e])                                       # node n is side 1, n + 1 side 0
                z = ["D%d" % self.bit[a]] + (["D%d" % self.bit[b]] if b < m.n else ["D%d" % self.nd] if b == m.n else [])
                parts.append(" ".join(z))
            parts += [" ".join("D%d" % a for a in piece) for piece in rest]
            if parts:
                out.append("error(%.17g) %s" % (p, " ^ ".join(parts)))
        out.append("detector D%d" % self.nd)
        self.match = pymatching.Matching.from_detector_error_model(stim.DetectorErrorModel("\n".join(out)), enable_correlations=True)

    def weights(self, dets):
        """T for the two values of the parity of the faults at side 1"""
        Z = np.zeros((len(dets), self.nd + 1), dtype=np.uint8)
        Z[:, :-1] = dets
        T = []
        for a in (0, 1):
            Z[:, -1] = a
            T.append(np.asarray(self.match.decode_batch(Z, return_weights=True, enable_correlations=True)[1], dtype=float))
        return np.stack(T, axis=1)

    def joint(self, dets, side, D):
        """J with the sign of the truth: `side` is the true parity of the faults at side 1, D the difference on the graph of the bit with the sign of the truth"""
        T = self.weights(dets)
        i = np.arange(len(T))
        return (T[i, 1 - side] - T[i, side] + D) / 2, T[i, 1 - side] - T[i, side]
