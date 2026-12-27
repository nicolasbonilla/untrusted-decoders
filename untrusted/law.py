"""What an untrusted decoder can do behind the check, measured from the doubts D of many runs, and what the square-root law says about it.

D > 0: the reference is right, D < 0: it is wrong.  With margin g the worst decoder errs wherever D <= g, one that knows the right answer only where D < -g.
"""
import math
from statistics import NormalDist

import numpy as np

_N = NormalDist()


def below(D, x):
    """share of the runs with D < x; ties count one half"""
    D = np.asarray(D)
    return (np.count_nonzero(D < x) + 0.5 * np.count_nonzero(D == x)) / len(D)


def curves(D, margins=(1, 2, 3, 4, 5, 6)):
    """error of the reference, and errors of the worst and of an all-knowing decoder behind the check with every margin"""
    return {"reference": below(D, 0.0), "margins": list(margins), "worst": [below(D, g) for g in margins], "all-knowing": [below(D, -g) for g in margins]}


def edge_and_average(D, g, half=0.5):
    """odds, right against wrong, of the reference at the edge of the margin and among all open runs.  The square-root law says average = sqrt(edge).
    Both are ratios of counts: no fit, no noise model, no unit of weight.  For runs with one doubtful place at most; see Lengths for long ones."""
    D = np.asarray(D)
    a = np.abs(D)
    at, all_ = np.abs(a - g) <= half, a <= g
    odds = lambda s: np.count_nonzero(s & (D > 0)) / max(1, np.count_nonzero(s & (D < 0)))
    return odds(at), odds(all_)


def closed_form(P, margins=(1, 2, 3, 4, 5, 6), slope=1.0):
    """worst and all-knowing decoder from nothing but the error P of the reference, if the doubts follow a normal law with the mirror symmetry
    f(-x) = exp(-slope x) f(x).  Slope 1: the check knows the odds.  An approximation, good for large codes."""
    z = -_N.inv_cdf(P)
    return [_N.cdf(-z + slope * g / (2 * z)) for g in margins], [_N.cdf(-z - slope * g / (2 * z)) for g in margins]


def one_more_qubit(D, rates=(0.4, 0.3, 0.2, 0.1, 0.05)):
    """The untrusted decoder as one more qubit of the code: a bit that shows the right answer and is wrong with probability p.  With the best margin for this p the error
    rate becomes (1 - p) B + p W.  Returned: this error rate over that without the bit, for every p.  In a large code it is 2 sqrt(p (1 - p)), a half circle,
    whatever the weights of the check are.  A machine whose noise changes from run to run stays below it."""
    D = np.asarray(D)
    g = np.arange(0, 4 * np.abs(D).max() + 1) / 4
    right, wrong = (np.searchsorted(np.sort(np.abs(D[s])), g, side="right") / len(D) for s in (D > 0, D < 0))
    P = below(D, 0.0)
    return [float((P + p * right - (1 - p) * wrong).min() / P) for p in rates]


def half_circle(rates=(0.4, 0.3, 0.2, 0.1, 0.05), P=None):
    """what one more qubit is worth: the square-root law, or, if the error rate P of the reference is given, the closed form for a code that is large but not infinite"""
    if P is None:
        return [2 * math.sqrt(p * (1 - p)) for p in rates]
    z = -_N.inv_cdf(P)
    t = [math.log((1 - p) / p) / (2 * z) for p in rates]
    return [((1 - p) * _N.cdf(-z - x) + p * _N.cdf(-z + x)) / P for p, x in zip(rates, t)]


class Lengths:
    """Short runs predict long ones.  A long run is a row of places with independent doubts; the smallest one decides.  So
    K(x) = Pr(|D| > x) and S(x) = E[sign D; |D| > x] fall exponentially with the number of rounds, and two lines per margin say everything."""

    def __init__(self, margins=(0, 1, 2, 3, 4, 5)):
        self.margins, self.rounds, self.k, self.s, self.n = list(margins), [], [], [], []

    def add(self, rounds, D):
        """the doubts of many runs with this number of rounds"""
        D = np.asarray(D)
        a = np.abs(D)
        self.rounds.append(rounds)
        self.n.append(len(D))
        self.k.append([np.count_nonzero(a > g) / len(D) if g > 0 else 1.0 for g in self.margins])
        self.s.append([float(np.sign(D)[a > g].sum()) / len(D) if g > 0 else 1 - 2 * below(D, 0.0) for g in self.margins])
        return self

    def predict(self, rounds):
        """reference, worst and all-knowing decoder for runs of any length, from straight lines through -ln K and -ln S"""
        T, out = np.array(self.rounds, dtype=float), {"rounds": rounds, "margins": self.margins, "worst": [], "all-knowing": []}

        def line(v):
            y, w = -np.log(np.array(v)), np.sqrt(np.array(self.n, dtype=float))
            slope, start = np.polyfit(T, y, 1, w=w) if len(T) > 1 else (y[0] / T[0], 0.0)
            return math.exp(-(start + slope * rounds))
        for i, _g in enumerate(self.margins):
            K = line([k[i] for k in self.k]) if any(k[i] < 1 for k in self.k) else 1.0
            S = line([s[i] for s in self.s])
            out["worst"].append(1 - (K + S) / 2)
            out["all-knowing"].append((K - S) / 2)
        out["reference"] = out["worst"][0] if self.margins[0] == 0 else None
        return out
