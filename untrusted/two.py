"""Two checks, one inside the other: nobody trusts the decoder, and it still errs less often than matching.

A single check has a price.  The worst decoder behind it errs about four times as often as matching, and even one that is told the right answer keeps a fifth of the errors of matching.
The second check looks at more: at both kinds of detectors.

    outer    D, the difference of the weights of the lightest explanations of the two answers, on the detectors that decide the bit.  Wide margin (9).
             Whatever stands behind it, only the critical runs of this check can go wrong; they can be listed and drawn.  With weights=certified_weights(circuit, p)
             the closed bound bound(d, layers, p, margin=9) of guarantee.py holds for it.
    inner    J, the same difference for both kinds of detectors together, from matching with correlations.  Narrow margin (3).

An answer stands if both differences are within their margins.  Otherwise the inner check gives the sign of J where |D| <= outer, and the outer one the sign
of D beyond.  From distance 9 on, at circuit noise of 0.1 %, a liar behind both errs less often than matching, and by a factor that grows with the distance.

How wide may the inner margin be?  If the inner judge errs r times less often than matching, a decoder that nobody knows may be heard up to odds of r^2, a margin of
2 ln r: then even the worst one errs about as often as matching.  `heard_up_to` finds this margin from runs with known answers, without a decoder.
"""
import math

import numpy as np
import pymatching
import stim

from .answers import bits
from .check import ROUNDING, Check


class TwoChecks(Check):
    def __init__(self, dem, outer=9.0, inner=3.0, observable=0, weights="noise"):
        """dem: a detector error model of Stim, made with decompose_errors=True.  outer, inner: natural logarithms of the odds.  weights: those of the outer check, "noise" or a function
        that gives natural logarithms of odds, such as certified_weights"""
        if isinstance(weights, str) and weights != "noise":
            raise ValueError("weights of the outer check: 'noise' or a function")
        super().__init__(dem, outer, weights, observable)
        self.inner, self.all = float(inner), dem.num_detectors
        g, out = self.graph, []
        H = g.H.tocsr()
        self.free = pymatching.Matching.from_check_matrix(H[:g.n].tocsc(), weights=self.weights, faults_matrix=H[g.n])       # matching as usual: side 1 is a side
        self.near = Check(dem, outer + 0.1, weights, observable)                       # says cheaply which runs may be open
        for (p, _pieces), e, rest in zip(g.mechanisms, g.of_mechanism, g.rest):        # the answer becomes a detector: every fault at side 1 triggers it
            parts = []
            if e >= 0:
                a, b = int(g.u[e]), int(g.v[e])
                parts.append(" ".join(["D%d" % g.detectors[a]] + (["D%d" % g.detectors[b]] if b < g.n else ["D%d" % self.all] if b == g.n + 1 else [])))
            parts += [" ".join("D%d" % d for d in piece) for piece in rest]
            if parts:
                out.append("error(%.17g) %s" % (p, " ^ ".join(parts)))
        out.append("detector D%d" % self.all)
        self.correlated = pymatching.Matching.from_detector_error_model(stim.DetectorErrorModel("\n".join(out)), enable_correlations=True)

    def gaps(self, shots):
        """D and J of every run, positive if 0 is the better answer.  Only where |D| <= outer are the numbers needed: beyond, D is +inf or -inf and J is nan.
        Every run costs two matchings; the exact D and J cost four slower ones, for the few that are open"""
        shots = np.atleast_2d(np.asarray(shots)).astype(np.uint8)
        x, base = self._events(shots)
        best = self.free.decode_batch(x[:, :-1])[:, 0].astype(np.uint8) ^ base
        D, J = np.where(best == 0, np.inf, -np.inf), np.full(len(shots), np.nan)
        k = np.flatnonzero(self.near(shots, 1 - best) != best)                         # the other answer would stand
        w = self.explanations(shots[k]) if len(k) else np.zeros((0, 2))
        near = np.abs(w[:, 1] - w[:, 0]) <= self.margin + ROUNDING
        k = k[near]
        if len(k):
            D[k] = (w[:, 1] - w[:, 0])[near]
            base, x, T = self._events(shots[k])[1], np.zeros((len(k), self.all + 1), dtype=np.uint8), []
            x[:, :-1] = shots[k]
            for a in (0, 1):
                x[:, -1] = a ^ base
                T.append(np.asarray(self.correlated.decode_batch(x, return_weights=True, enable_correlations=True)[1], dtype=float))
            J[k] = (T[1] - T[0] + D[k]) / 2                                            # the mean of the joint weights with either kind matched first
        return D, J

    def __call__(self, shots, answers):
        """answers of any decoder in, guarded answers out"""
        return self.pass_on(self.gaps(shots), answers)

    def pass_on(self, gaps, answers):
        """guarded answers, from the two gaps of every run and the answers of any decoder"""
        (D, J), answers = gaps, bits(answers, len(gaps[0]))
        asked = ~np.isnan(J)
        best = np.where(asked, np.nan_to_num(J) < 0, D < 0).astype(np.uint8)
        return np.where(asked & (np.abs(np.nan_to_num(J)) <= self.inner + ROUNDING), answers, best)

    def heard_up_to(self, gaps, truth, yardstick=None):
        """how far any decoder may be heard, from the two gaps of runs with known answers and without a decoder: (margin, worst).
        Where the outer check is open, let the sign of J err r times less often than the sign of D.  By the square-root law the worst decoder behind both checks errs as often as matching
        if the inner margin is 2 ln r, odds of r^2 (paper, Eq. (13)).  worst: its errors over those of matching with this margin, counted in the same runs.
        yardstick: the number of errors that another decoder, for example correlated matching, made in the same runs; it takes the place of matching.  Any inner judge will do: put the odds of BestPossible
        in the place of J, and the worst decoder can be held to a yardstick that is harder than matching (paper, Sec. VI)"""
        (D, J), truth = gaps, bits(truth, len(gaps[0]))
        asked, side = ~np.isnan(J), 1.0 - 2.0 * truth                                  # side * gap is positive if the right answer is the better one
        errors = lambda x: np.count_nonzero(x < 0) + np.count_nonzero(x == 0) / 2      # noqa: E731    a tie is a coin
        far, matching, judge = np.count_nonzero(~asked & (side * D < 0)), errors(side * D), errors((side * np.nan_to_num(J))[asked])
        if not matching:
            raise ValueError("matching made no error in these runs: more runs, or runs drawn at this error rate, are needed")
        base = matching if yardstick is None else float(yardstick)
        if base <= 0:
            raise ValueError("the yardstick made no error in these runs: more runs are needed")
        margin = 2 * math.log(max(1.0, (base - far) / max(judge, 0.5)))
        return margin, (far + np.count_nonzero((side * np.nan_to_num(J))[asked] <= margin + ROUNDING)) / base
