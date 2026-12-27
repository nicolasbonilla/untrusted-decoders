"""The check: an answer stands unless another one is much more likely.

For one logical bit there are two answers.  Any answer of the decoder stands if the lightest explanations of the events for the two answers weigh about the same
(they differ by at most `margin`).  If one is lighter by more, the check insists on it.

This does not need two matchings.  The check does what the best decoder would do with one more bit that shows the right answer and is wrong with probability
1 / (1 + e^margin), and in the decoding graph such a bit is one more edge: side 1 of the code becomes a detector, its outcome is the answer of the untrusted decoder,
and an edge of weight `margin` hangs on it.  The matching uses this edge exactly if the decoder has to be overruled.

In long runs it pays to ask the decoder for more than the final answer.  `RunningCheck` wants to know after every round which answer the decoder would give if the
run ended there: one more row of the graph, still one matching.  The worst decoder gains nothing by this, and ordinary mistakes cost much less.
"""
import math

import numpy as np
import pymatching
import scipy.sparse as sp
import stim

from .answers import bits
from .graph import Graph
from .runweights import RunWeights

ROUNDING = 2e-5          # a run whose gap equals the margin is open.  PyMatching calculates with rounded weights; a gap that lies beyond the margin by less than this counts as equal to it


class Check:
    def __init__(self, dem, margin=3.0, weights="noise", observable=0):
        """dem: a detector error model of Stim, made with decompose_errors=True.
        margin: natural logarithm of the largest odds at which an answer may still be overruled by the decoder (3 is a factor of 20).
        weights: "noise" (ln((1 - p) / p) of every edge; fast, one matching graph for all runs), "equal" (1 for every edge; with a margin below 1 no decoder can
        spoil a run with fewer than d/2 faults), "run" (weights that also use the other kind of detectors, one graph for every run), or a function that gives an
        array of positive weights for a Graph (see guarantee.certified_weights)."""
        if isinstance(weights, str) and weights not in ("noise", "equal", "run"):
            raise ValueError("weights: 'noise', 'equal', 'run' or a function")
        self.graph, self.margin = Graph(dem, observable), float(margin)
        self.weights = weights(self.graph) if callable(weights) else np.ones(self.graph.m) if weights == "equal" else self.graph.w
        self.run_weights = RunWeights(self.graph) if isinstance(weights, str) and weights == "run" else None
        self.matching, self.one_more_edge = self._two(self.weights), self._one(self.weights)

    def _two(self, w):
        return pymatching.Matching.from_check_matrix(self.graph.H, weights=w)

    def _one(self, w):
        g = self.graph
        new = sp.csc_matrix((np.ones(1, dtype=np.uint8), ([g.n], [0])), shape=(g.n + 1, 1))
        used = np.zeros((1, g.m + 1), dtype=np.uint8)
        used[0, g.m] = 1
        return pymatching.Matching.from_check_matrix(sp.hstack([g.H, new]).tocsc(), weights=np.append(w, self.margin + ROUNDING), faults_matrix=used)

    def _events(self, shots):
        """events of the detectors that decide the bit, with room for side 1 in the last column, and the parity that they fix"""
        g = self.graph
        x = np.zeros((len(shots), g.n + 1), dtype=np.uint8)
        x[:, :g.n] = shots[:, g.detectors]
        return x, ((x[:, :g.n].astype(np.int64) @ g.parity) % 2).astype(np.uint8)

    def __call__(self, shots, answers):
        """answers of any decoder in, guarded answers out: one matching for each run"""
        shots = np.atleast_2d(np.asarray(shots))
        answers = bits(answers, len(shots))
        x, base = self._events(shots)
        x[:, -1] = answers ^ base
        if self.run_weights is None:
            overruled = self.one_more_edge.decode_batch(x)[:, 0]
        else:
            overruled = np.array([self._one(self.run_weights(run)).decode(s)[0] for run, s in zip(shots, x)], dtype=np.uint8)
        return answers ^ overruled.astype(np.uint8)

    def explanations(self, shots):
        """weight of the lightest explanation of each answer, array (runs, 2).  These are two matchings; they are needed to measure the doubt, not to guard."""
        shots = np.atleast_2d(np.asarray(shots))
        x, base = self._events(shots)
        out, own = np.zeros((len(shots), 2)), None if self.run_weights is None else [self._two(self.run_weights(run)) for run in shots]
        for a in (0, 1):
            x[:, -1] = a ^ base
            out[:, a] = self.matching.decode_batch(x, return_weights=True)[1] if own is None else [m.decode(s, return_weight=True)[1] for m, s in zip(own, x)]
        return out

    def decide(self, explanations, answers):
        """guarded answers, from the weights of the two explanations and the answers of any decoder: the rule in its plain form"""
        w, answers = explanations, bits(answers, len(explanations))
        best, gap = (w[:, 1] < w[:, 0]).astype(np.uint8), np.abs(w[:, 1] - w[:, 0])
        return np.where(gap <= self.margin + ROUNDING, answers, best)

    @staticmethod
    def doubt(explanations, truth):
        """D: weight of the lightest wrong answer minus weight of the lightest right one.  Negative where the reference errs.  Everything that the price
        of an untrusted decoder depends on is in the distribution of this one number (see law.py)."""
        w, t = explanations, np.asarray(truth).ravel().astype(int)
        r = np.arange(len(w))
        return w[r, 1 - t] - w[r, t]


class RunningCheck(Check):
    """The check while a computation runs.

    The decoder says after every round which answer it would give if the run ended there.  Side 1 becomes one detector for every layer.  Its outcome says whether the
    running answer changes in this layer.  Each of these detectors has an edge of weight `margin` of its own, where the answer is overruled, and neighbours in time are
    joined by an edge of weight `step`, the price of a change that is reported one round early or late.

    Whatever the decoder reports, a run whose answers differ by more than `margin` gets the likelier one, as with Check.  So the guarantee is the same.  But a common
    mistake passes only if it is made near a doubt, and not as soon as there is a doubt anywhere in the run.  With step = 0 this is Check."""

    def __init__(self, dem, margin=3.0, step=1.0, weights="noise", observable=0):
        self.step, self.layer = float(step), _layers(dem)
        self.layers, self.ends = max(self.layer.values()) + 1, None
        super().__init__(dem, margin, weights, observable)

    def _one(self, w):
        g, k = self.graph, self.layers
        if self.ends is None:                                       # which edges reach side 1 in which layer
            if g.parity.any():
                raise ValueError("choose the logical operator along a side of the code, as Stim does")
            side = np.flatnonzero((g.u == g.n + 1) | (g.v == g.n + 1))
            inner = np.where(g.v[side] == g.n + 1, g.u[side], g.v[side])
            self.ends = sp.csc_matrix((np.ones(len(side), dtype=np.uint8), ([self.layer[int(g.detectors[i])] for i in inner], side)), shape=(k, g.m))
        links = sp.diags([np.ones(k - 1), np.ones(k - 1)], [0, -1], shape=(k, k - 1))
        H = sp.bmat([[g.H[:g.n], None], [self.ends, sp.hstack([sp.identity(k), links])]], format="csc").astype(np.uint8)
        used = np.zeros((1, H.shape[1]), dtype=np.uint8)
        used[0, g.m:g.m + k] = 1
        return pymatching.Matching.from_check_matrix(H, weights=np.r_[w, np.full(k, self.margin + ROUNDING), np.full(k - 1, self.step)], faults_matrix=used)

    def __call__(self, shots, changes):
        """changes: array (runs, layers), 1 where the running answer of the decoder changes (before the first layer it is 0).  Guarded final answers out."""
        shots, changes = np.atleast_2d(np.asarray(shots)), np.atleast_2d(np.asarray(changes))
        if changes.shape != (len(shots), self.layers):
            raise ValueError("wanted is one bit for each run and each of the %d layers; got an array of the shape %s" % (self.layers, changes.shape))
        changes = bits(changes.ravel(), changes.size).reshape(changes.shape)
        x = np.column_stack([shots[:, self.graph.detectors].astype(np.uint8), changes])
        if self.run_weights is None:
            overruled = self.one_more_edge.decode_batch(x)[:, 0]
        else:
            overruled = np.array([self._one(self.run_weights(run)).decode(s)[0] for run, s in zip(shots, x)], dtype=np.uint8)
        return (changes.sum(axis=1) % 2).astype(np.uint8) ^ overruled.astype(np.uint8)


def running_model(dem, observable=0):
    """The noise model with the logical bit divided into layers: observable t says whether the bit is flipped in layer t of the detectors.  A matching program that is
    made from it reports its running answer, in the form that RunningCheck and check_model(..., step=...) want."""
    layer, out = _layers(dem), stim.DetectorErrorModel()
    for line in dem.flattened():
        if line.type != "error":
            out.append(line)
            continue
        targets = []
        for piece in _pieces(line, all_targets=True):
            place = [stim.target_logical_observable_id(layer[t.val]) for t in piece if t.is_relative_detector_id()][:1]
            targets += ([stim.target_separator()] if targets else []) + [q for t in piece for q in (place if _is_bit(t, observable) else [t])]
        out.append("error", line.args_copy(), targets)
    return out


def check_model(dem, margin=3.0, observable=0, step=None):
    """The same check for ANY program that reads a noise model.

    In the model that is returned the logical bit is one more detector (the last one), and one more fault flips this detector alone, with probability
    1 / (1 + e^margin).  Give the program the events of a run and, as the last event, the answer of the untrusted decoder.  It returns 1 for the observable if this
    answer has to be overruled.  The check is then as good as the program is a decoder.

    With `step`, for example 1.0, it is the check of the running answer (see RunningCheck): one more detector for every layer, and the last events are the changes of
    the running answer, layer by layer.

    Parts of one fault that meet detectors of the same kind are one edge for Check.  They are put together here as well, so that a matching program that reads the
    new model has the same edges with the same weights, and gives the same answers as Check.

    For matching no part of a fault may flip two detectors and the bit.  Choose the logical operator along a side of the code, as Stim does, or use Check."""
    new, out, lines = dem.num_detectors, stim.DetectorErrorModel(), list(dem.flattened())
    layer = None if step is None else _layers(dem)
    parts = [_pieces(line) for line in lines if line.type == "error"]
    decomposed = all(len(piece) <= 2 for q in parts for piece in q)
    kind = _kinds(parts) if decomposed else None
    for line in lines:
        if line.type != "error":
            out.append(line)
            continue
        targets, pieces = [], _pieces(line, all_targets=True)
        for piece in _together(pieces, kind, observable) if decomposed else pieces:
            dets, flips = [t.val for t in piece if t.is_relative_detector_id()], any(_is_bit(t, observable) for t in piece)
            if decomposed and len(dets) + flips > 2:
                raise ValueError("a part of a fault flips two detectors and the bit: use Check, or a logical operator along a side of the code")
            if flips and not dets and step is not None:
                raise ValueError("a fault flips the bit and no detector: it belongs to no layer")
            place = stim.target_relative_detector_id(new + (layer[dets[0]] if flips and step is not None else 0))
            targets += ([stim.target_separator()] if targets else []) + [place if _is_bit(t, observable) else t for t in piece]
        out.append("error", line.args_copy(), targets)
    places = 1 if step is None else max(layer.values()) + 1
    for t in range(places):
        out.append("error", 1 / (1 + math.exp(margin + ROUNDING)), [stim.target_relative_detector_id(new + t), stim.target_logical_observable_id(observable)])
    for t in range(places - 1):
        out.append("error", 1 / (1 + math.exp(step)), [stim.target_relative_detector_id(new + t), stim.target_relative_detector_id(new + t + 1)])
    return out


def _layers(dem):
    """layer of every detector: the last of its coordinates"""
    out = {i: x[-1] for i, x in dem.get_detector_coordinates().items() if x}
    if len(out) < dem.num_detectors or any(t < 0 or t != int(t) for t in out.values()):
        raise ValueError("every detector needs coordinates that end with its layer: 0, 1, 2, ...")
    return {i: int(t) for i, t in out.items()}


def _kinds(parts):
    """the kind of a detector: detectors that share a part of a fault are of the same kind"""
    root = {}

    def find(a):
        while root.setdefault(a, a) != a:
            root[a] = root[root[a]]
            a = root[a]
        return a
    for pieces in parts:
        for piece in pieces:
            for t in piece:
                root[find(t.val)] = find(piece[0].val)
    return find


def _together(pieces, kind, observable):
    """the parts of one fault that meet the same kind of detectors, put together where this leaves an edge: two detectors, or one and the bit; what occurs twice drops out"""
    groups, out = {}, []
    for piece in pieces:
        own = [t.val for t in piece if t.is_relative_detector_id()]
        groups.setdefault(kind(own[0]) if own else None, []).append(piece)
    for k, group in groups.items():
        odd = {}
        for t in (t for piece in group for t in piece):
            key = (t.is_relative_detector_id(), t.val)
            if key in odd:
                del odd[key]
            else:
                odd[key] = t
        whole = k is not None and len(group) > 1 and sum(t.is_relative_detector_id() or _is_bit(t, observable) for t in odd.values()) <= 2
        out += ([list(odd.values())] if odd else []) if whole else group
    return out


def _is_bit(t, observable):
    return t.is_logical_observable_id() and t.val == observable


def _pieces(line, all_targets=False):
    """the parts of a fault, separated by ^ in the model: their detectors, or all their targets"""
    out = [[]]
    for t in line.targets_copy():
        if t.is_separator():
            out.append([])
        elif all_targets or t.is_relative_detector_id():
            out[-1].append(t)
    return [piece for piece in out if piece]
