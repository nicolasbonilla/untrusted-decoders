"""Critical runs: test any decoder at an error rate of 10^-4 or 10^-14 with the same few thousand questions.

Behind the check with margin g a decoder can do harm only in runs in which the signed gap D (weight of the lightest explanation with the wrong answer minus that of the lightest one with the right
answer) is at most g.  A file of the collection holds such runs, drawn one by one and independently from the noise given D <= G, with all their events, the right answer and D; and W, the
probability that a run of the circuit is one of them.  The error rate of a decoder behind the check is W times the share of these runs in which the final answer is wrong.

With `inner` a second check stands inside the first one (two.py): beyond that margin the joint gap of both kinds of detectors decides.  examples/12_draw_critical_runs.py draws runs for other
circuits, noise strengths and margins; for two checks draw them with the margin 9.

The answers of the decoder are the only thing that is asked from it.  The limits hold for every decoder that was fixed before it saw the file; a decoder that was trained on these runs has seen
the questions of its own examination.
"""
import json

import numpy as np
from scipy.stats import beta

from .answers import bits


class CriticalRuns:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.point = json.loads(str(z["point"]))                                               # circuit, distance, rounds, basis, noise
        self.circuit_text = bytes(z["circuit"]).decode()
        self.G, self.W, self.W_error = float(z["margin"]), float(z["W"]), float(z["W_error"])  # W_error: relative standard error of W
        self.truth, self.gap = z["truth"].astype(np.uint8), z["gap"].astype(float)
        self.detectors, self._events, self.weights = int(z["detectors"]), z["events"], z["check_weights"].astype(float)
        self.answers = {str(n): (z["wrong"][:, k] ^ self.truth).astype(np.uint8) for k, n in enumerate(z["names"])}     # two decoders of the library PyMatching, for comparison
        self._joint = None

    def __len__(self):
        return len(self.truth)

    @property
    def circuit(self):
        import stim
        return stim.Circuit(self.circuit_text)

    @property
    def events(self):
        """array (runs, detectors) of bool, in the order of the detectors of the circuit: what a decoder may see"""
        return np.unpackbits(self._events, axis=1, count=self.detectors).astype(bool)

    def check(self, margin=None):
        """the check that these runs are critical for, ready to guard a decoder on runs of the same circuit"""
        from .check import Check
        return Check(self.circuit.detector_error_model(decompose_errors=True), self._margin(margin), weights=lambda graph: self.weights)

    def _margin(self, margin):
        g = self.G if margin is None else float(margin)
        if not 0 <= g <= self.G:
            raise ValueError("the runs were drawn for margins from 0 to %g" % self.G)
        return g

    @property
    def joint(self):
        """the joint gap J of every run, positive if it speaks for the right answer (two.py).  Calculated once: some milliseconds for each run"""
        if self._joint is None:
            from .two import TwoChecks
            two = TwoChecks(self.circuit.detector_error_model(decompose_errors=True), outer=self.G, weights=lambda graph: self.weights)
            self._joint = np.where(self.truth == 0, 1, -1) * two.gaps(self.events)[1]
        return self._joint

    def _behind(self, wrong, margin, inner):
        g, out = self._margin(margin), wrong
        if inner is not None:
            out = np.where(np.abs(self.joint) > float(inner), self.joint < 0, out)
        return np.where(np.abs(self.gap) > g, self.gap < -g, out)

    def final(self, answers, margin=None, inner=None):
        """is the answer behind the check, or behind both, wrong?  One bool for every run"""
        return self._behind(bits(answers, len(self)) != self.truth, margin, inner)

    def _rate(self, k, confidence):
        n, a = len(self), (1 - confidence) / 2
        lo, hi = 0.0 if k == 0 else beta.ppf(a, k, n - k + 1), 1.0 if k == n else beta.ppf(1 - a, k + 1, n - k)
        return self.W * k / n, self.W * lo * (1 - 2 * self.W_error), self.W * hi * (1 + 2 * self.W_error)

    def error(self, answers, margin=None, confidence=0.95, inner=None):
        """error rate per experiment of the decoder behind the check, with its confidence limits"""
        return self._rate(int(np.count_nonzero(self.final(answers, margin, inner))), confidence)

    def worst(self, margin=None, confidence=0.95, inner=None):
        """no decoder whatever errs more often behind the check"""
        return self._rate(int(np.count_nonzero(self._behind(np.ones(len(self), dtype=bool), margin, inner))), confidence)

    def all_knowing(self, margin=None, confidence=0.95, inner=None):
        """no decoder whatever errs less often behind the check, not even one that is told the right answers"""
        return self._rate(int(np.count_nonzero(self._behind(np.zeros(len(self), dtype=bool), margin, inner))), confidence)

    def reference(self, confidence=0.95):
        """matching with the weights of the check, a tie counts one half"""
        k = np.count_nonzero(self.gap < 0) + 0.5 * np.count_nonzero(self.gap == 0)
        return self._rate(k, confidence)
