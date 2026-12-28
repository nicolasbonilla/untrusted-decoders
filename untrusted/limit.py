"""The best possible decoder: the answer that is likelier given ALL explanations of the events, on both kinds of detectors.

    decoder = BestPossible(circuit)          a stim.Circuit: memory experiment of a surface code whose detectors have coordinates (x, y, round)
    answers = decoder(events)                one bit for each run
    L = decoder.odds(events)                 ln [ Pr(bit = 0 | events) / Pr(bit = 1 | events) ], run by run

How far is ANOTHER decoder from this limit?  Its own failures tell, and nothing else is needed:

    left, error = decoder.left(events, truth)     the runs in which the other decoder was WRONG, and their right answers

The best possible decoder makes `left` times as many errors as the other one, whatever that is: the mean of min(1, e^-L), L the odds for the right answer (extended version of the paper, Sec. VII).  A thousand failures give it within 0.02.

The runs in which another decoder is UNDECIDED tell the same, and nobody has to know who was right in them:

    loss, error = decoder.loss_from_ties(events, gap)     runs in which the gap of the other decoder, the logarithm of its odds, is near zero

It makes `loss` times as many errors as the best possible one: 1 / mean of cosh(gap / 2) / cosh(L / 2) (extended version, Sec. VII, "A goal for networks").  This holds if its gap is the exact one plus a noise that does
not depend on it; in simulated circuit noise from 0.05 to 0.3 % and on a processor it was right within a few per cent for losses up to 10, and too low by up to a fifth for larger ones.

No decoder can err less often than the sign of L.  The exact odds cost milliseconds to seconds for one run, and in nearly all runs nobody needs them.  So three questions are asked in turn:

    1  matching with its gap D (half the price of matching).  |D| >= outer: done
    2  the joint gap J, from matchings of both kinds of detectors that know of each other.  |J| > inner: done
    3  the sign of L

The margins 13 and 4 lose less than a few per cent of the errors of the best possible decoder; larger ones lose less and cost more.  The noise model is that of the circuit: with a wrong model the odds
are wrong too.

The sums over all explanations are cut: what lies far behind the best partial explanation is dropped.  In long experiments with much noise in the measurements this can lose every explanation of one of the answers (in 120 rounds
of the noise SI1000 of 0.15 % it does so in 7 % of the failures of matching at distance 5 and in half of them at distance 11).  Such runs, and those whose sums do not converge, get sums by chance instead (fair_sweep.py): partial
explanations behind the line survive with a probability, and what survives counts for the others, so that the sum is right on the mean.  They scatter, by about 0.2 in L; decoder.lost counts them.

The programs that do the work are those of the runs of the paper (folder `runs`: quick_gap.py, inner.py, full_odds.py, fair_sweep.py); they need numba.  The first call compiles them (about a minute).
"""
import os
import sys
import warnings

import numpy as np

from .answers import bits

WIDTHS = (7.0, 9.0, 11.0, 13.0)                                                       # of the sums, until two of them agree
RUNS = os.environ.get("UNTRUSTED_RUNS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs"))


def _programs():
    if RUNS not in sys.path:
        sys.path.insert(0, RUNS)
    import exact_draw
    import full_odds
    import inner
    import quick_gap
    return exact_draw, full_odds, inner, quick_gap


class BestPossible:
    def __init__(self, circuit, outer=13.0, inner=4.0, by_round=None):
        """by_round: sums along time instead of from side to side; better if there are many more rounds than columns (chosen from the coordinates if not given)"""
        ED, FO, IN, QG = _programs()
        from .graph import Graph
        dem, self.circuit, self.outer, self.inner = circuit.detector_error_model(decompose_errors=True), circuit, float(outer), float(inner)
        xy = circuit.get_detector_coordinates()
        place = np.array([(list(xy[i]) + [0.0] * 3)[:3] for i in range(circuit.num_detectors)], dtype=float)
        for a in range(2):                                                            # neighbouring checks are one apart
            z = np.unique(place[:, a])
            place[:, a] /= 2.0 if len(z) > 1 and np.min(np.diff(z)) >= 2 else 1.0

        class Model(ED.Exact):
            def __init__(self):
                g = Graph(dem)
                self.circuit, self.graph, self.n, self.m, self.p, self.w, self.place = circuit, g, g.n, g.m, g.p.astype(float), np.asarray(g.w, dtype=float), place
                swap = lambda x: np.where(x == g.n + 1, g.n, np.where(x == g.n, g.n + 1, x))                             # noqa: E731    here side 1 comes first
                self.u, self.v = swap(np.asarray(g.u)), swap(np.asarray(g.v))
                self.build()

        self.model = M = Model()
        if by_round is None:
            by_round = np.ptp(place[:, 2]) > 2 * max(np.ptp(place[:, 0]), np.ptp(place[:, 1]))
        self.gap, self.joint, self.full, self.force = QG.Gap(M), IN.Inner(M), FO.Full(M, {"code": "device"}, by_round=by_round), QG.forced(M)
        self.full.programme = True                                                    # the sums are guided by the prices of a small linear program
        self.lost = 0                                                                 # runs in which the cut sums had no value, so far

    def _both(self, X):
        """the lightest explanations on the graph of the bit with an even and an odd number of faults at side 1: weight(odd) - weight(even)"""
        S, w = np.zeros((len(X), self.gap.n + 1), dtype=np.uint8), []
        S[:, :-1] = X
        for z in (0, 1):
            S[:, -1] = z
            w.append(self.force.decode_batch(S, return_weights=True)[1] if len(X) else np.zeros(0))
        return w[1] - w[0]

    def __call__(self, events, steps=False):
        """the answers; with steps=True also the answers of matching and of the sign of J, and the numbers of runs that asked the second and the third question"""
        dets = np.ascontiguousarray(np.asarray(events, dtype=np.uint8))
        g = self.gap
        X = dets[:, g.bit]
        D, side = g.doubts(*g.pairs(X), self.outer)
        even = (X @ g.parity) & 1                                                     # the bit if the number of faults at side 1 is even
        one = (even ^ side).astype(np.uint8)
        two, three = one.copy(), one.copy()
        k = np.flatnonzero(D < self.outer)
        D = self._both(X[k])
        k, D = k[np.abs(D) < self.outer], D[np.abs(D) < self.outer]
        J = np.zeros(0)
        if len(k):
            T = self.joint.weights(np.ascontiguousarray(dets[k]))
            J = (T[:, 1] - T[:, 0] + D) / 2
            two[k] = three[k] = even[k] ^ (J < 0)
        q = k[np.abs(J) <= self.inner]
        if len(q):
            L = self.odds(dets[q], sure=3.0)
            ok = ~np.isnan(L)
            three[q[ok]] = L[ok] < 0
        return (three, one, two, (len(k), len(q))) if steps else three

    def odds(self, events, tol=0.05, sure=None, chance=True):
        """L of every run, positive if 0 is the likelier answer.  sure: runs with |L| above it are summed once, not until two sums agree.  chance: runs in which the cut sums find nothing for one of the answers, or have no value,
        get sums by chance; without it their L is infinite or nan"""
        X = np.ascontiguousarray(np.asarray(events, dtype=np.uint8))
        L = np.array(self.full.limit(X, widths=WIDTHS, tol=tol, sure=sure)[0], dtype=float)
        k = np.flatnonzero(~np.isfinite(L))
        if chance and len(k):
            import fair_sweep
            m = fair_sweep.ln_mean(fair_sweep.fair(self.full, np.ascontiguousarray(X[k]), seed=1 + self.lost)[0], axis=1)
            with np.errstate(invalid="ignore"):
                L[k] = m[:, 0] - m[:, 1]
            self.lost += len(k)
        return L

    @staticmethod
    def _settled(L):
        ok = ~np.isnan(L)
        if not ok.any():
            raise ValueError("no run is left: %s" % ("none was given" if not len(L) else "none of the %d sums converged" % len(L)))
        if not ok.all():
            warnings.warn("%d of %d runs did not converge and are left out" % ((~ok).sum(), len(L)))
        return ok

    def loss_from_ties(self, events, gap=0.0, weight=None, tol=0.1):
        """from the runs in which a decoder is UNDECIDED, their events and its gap there (its sign does not matter): the errors of this decoder over those of the best possible one, and the standard error.
        The right answers are not asked.  Runs whose sum did not converge are left out, with a warning.  weight: only if the runs were not drawn with the probabilities of the noise"""
        L = self.odds(events, tol)
        ok = self._settled(L)
        x = np.cosh(np.broadcast_to(np.asarray(gap, dtype=float), L.shape)[ok] / 2) / np.cosh(np.clip(L[ok] / 2, -350.0, 350.0))
        w = np.ones(len(x)) if weight is None else np.asarray(weight, dtype=float)[ok]
        m = float((w * x).sum() / w.sum())
        return 1 / m, float(np.sqrt((w ** 2 * (x - m) ** 2).sum()) / w.sum() / m ** 2)

    def left(self, events, truth, tol=0.1, sure=5.0):
        """from the runs that a decoder got WRONG, their events and their right answers: the errors of the best possible decoder over those of this one, and the standard error.
        Runs whose sum did not converge are left out, with a warning"""
        truth = bits(truth, len(events))
        L = self.odds(events, tol, sure) * np.where(truth > 0, -1.0, 1.0)              # the odds for the right answer
        x = np.exp(-np.clip(L[self._settled(L)], 0.0, 700.0))                         # what the best decoder would still get wrong
        return float(x.mean()), float(x.std() / np.sqrt(len(x)))
