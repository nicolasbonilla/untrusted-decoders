#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
readings.py -- what a sensor said, 0 or 1, is worth something.

A superconducting qubit in the state 1 decays while it is read, a qubit in the state 0 does not.  So a 1 is read as 0 more often than a 0 as 1.  The detection events, the changes between readings, do not hold what
was read, and a decoder that sees only them has to use the mean of the two rates.  With the readings of a run at hand the difference enters the exact odds without any approximation: only the prices of the faults
`this reading was wrong` depend on the run.

Notation.  For one reading let q + s be the probability that it is wrong if the true value is 1, and q - s if it is 0.  If m was read, a wrong reading means that the true value was 1 - m, so its odds against a
right one are (q + s) / (1 - q + s) for m = 0 and (q - s) / (1 - q - s) for m = 1.  Everything else in the model stays as it is.

How large s is follows from the readings and the events alone, no answer is needed:
  - checks whose value is random in every run (those that the start does not fix): the reading is independent of all other faults, and the share of the faults that make the two events of a wrong reading, estimated
    from the pair of events once for the runs with m = 0 and once for those with m = 1, differs by 2 s;
  - checks whose value is fixed by the start: the runs come in blocks with one start each, and the same share in the blocks with the value 1 and in those with the value 0 differs by 2 s;
  - the first and the last reading of a check with random values enter one event only.  This event holds the next (the previous) reading as well, which depends on the same value: the difference of its rate for
    m = 0 and m = 1 is 2 (1 - 2 r) (s -+ s'), with s' of the middle readings, and + if the value changes from one round to the next;
  - the data qubits at the end: from the pair, or, with one event, from its rate.

Neighbours.  In the last round all qubits are read at once, and a reading can be disturbed by the state of a neighbour.  For every reading k of the last round and every neighbour j whose value is random, the share of the
faults `k was wrong` is compared between the runs with m_j = 0 and those with m_j = 1 in the same way.  Where the difference is beyond doubt (`sure` standard errors), its half, c, enters the rate: + c if the neighbour
read 0, - c if it read 1, whatever k itself read.
"""
from __future__ import annotations

import re

import numpy as np


class Record(object):
    """which readings the circuit has, and which detectors each of them enters"""

    def __init__(self, circuit):
        """circuit: the text of the ideal circuit (stim)"""
        import stim
        C = stim.Circuit(circuit).flattened()
        self.num = C.num_measurements
        self.qubit, moment = [], []                                                   # of every reading
        t, dets, obs, done = 0, [], [], 0
        for op in C:
            if op.name == "TICK":
                t += 1
            elif op.name in ("M", "MR", "MZ", "MRZ", "MX", "MRX", "MY", "MRY"):
                for x in op.targets_copy():
                    self.qubit.append(x.value)
                    moment.append(t)
                    done += 1
            elif op.name == "DETECTOR":
                dets.append(sorted(done + x.value for x in op.targets_copy()))
            elif op.name == "OBSERVABLE_INCLUDE":
                obs += [done + x.value for x in op.targets_copy()]
        assert done == self.num
        self.dets = dets
        of = [[] for _ in range(self.num)]
        for i, s in enumerate(dets):
            for k in s:
                of[k].append(i)
        self.of = [tuple(sorted(x)) for x in of]                                      # the detectors that change if this reading is wrong
        self.flips = np.array([obs.count(k) % 2 for k in range(self.num)])            # does it change the bit?
        self.qubit, moment = np.array(self.qubit), np.array(moment)
        times = np.bincount(self.qubit)
        self.final = (times[self.qubit] == 1) & (moment == moment.max())              # the readings of the data qubits at the end: these qubits are read once
        self.round = np.zeros(self.num, dtype=int)                                    # which reading of its qubit
        for q in np.unique(self.qubit):
            k = np.flatnonzero(self.qubit == q)
            self.round[k] = np.arange(len(k))
        self.last = int(self.round.max())
        first = {int(self.qubit[k]): k for k in np.flatnonzero(self.round == 0)}
        self.checks = [int(q) for q in np.unique(self.qubit[~self.final])]
        self.random = {q: len(self.of[first[q]]) == 1 for q in self.checks}           # the first reading of a check with a random value is no event


def places(circuit):
    """the place of every qubit"""
    return {int(m.group(3)): (float(m.group(1)), float(m.group(2))) for m in re.finditer(r"QUBIT_COORDS\(([^,]*), ([^)]*)\) (\d+)", circuit)}


def bits(z, n):
    """the readings of a file of device_raw.py: runs x readings"""
    return np.unpackbits(np.asarray(z["measurements"]).reshape(n, -1), axis=1, bitorder="little")


def blocks(z, n):
    """the number of the block of every run: a new one begins when the start values change"""
    if "block" in z.files:
        return np.asarray(z["block"]).astype(int)
    s = np.asarray(z["sweep_bits"]).reshape(n, -1)
    return np.concatenate([[0], np.cumsum((s[1:] != s[:-1]).any(axis=1))])


def pair(a, b, w=None):
    """the share of the faults that make both events: (1 - 2p)^2 = E(a) E(b) / E(ab), E = 1 - 2 x, exact for independent faults.  w: weights of the runs"""
    if len(a) == 0:
        return np.nan
    mean = (lambda y: y.mean()) if w is None else (lambda y: (w * y).sum() / w.sum())
    x = (1 - 2 * mean(a)) * (1 - 2 * mean(b)) / (1 - 2 * mean(a ^ b))
    return (1 - np.sqrt(max(x, 0.0))) / 2


def compare(a, b, one, w=None):
    """s of one reading with the events a and b, whose value is 1 as often as 0 with the weights w: half the difference between the shares of `this reading was wrong` where 0 and where 1 was read, and its error"""
    if one.all() or not one.any():
        return np.nan, np.inf
    u, v = (None, None) if w is None else (w[~one], w[one])
    p0, p1 = pair(a[~one], b[~one], u), pair(a[one], b[one], v)
    many = 1 / one.sum() + 1 / (~one).sum() if w is None else (u ** 2).sum() / u.sum() ** 2 + (v ** 2).sum() / v.sum() ** 2
    return (p0 - p1) / 2, np.sqrt(max((a & b).mean(), 1e-5) * many) / 2


def shrink(x, e, to, by):
    """an estimate x with the error e, drawn towards `to`, known to +- by"""
    return (x / e ** 2 + to / by ** 2) / (1 / e ** 2 + 1 / by ** 2)


def balance(R, M, block):
    """weights of the runs for every check with a fixed value: the blocks that begin with 0 and those that begin with 1 count the same.  Then the value is 0 as often as 1, whatever happened in a run, as for the checks
    with random values.  None if all blocks begin with the same value"""
    out, first = {}, {int(R.qubit[k]): int(k) for k in range(R.num) if not R.final[k] and R.round[k] == 0}
    for q in R.checks:
        if not R.random[q]:
            begin = np.zeros(int(block.max()) + 1, dtype=int)
            for b in np.unique(block):
                begin[b] = int(M[block == b, first[q]].mean() > .5)
            g = begin[block]
            n1 = int(g.sum())
            out[q] = np.where(g == 1, 0.5 / n1, 0.5 / (len(g) - n1)) if 0 < n1 < len(g) else None
    return out


def owners(R):
    """event of the last layer -> the check whose last reading enters it, for the checks with fixed values"""
    return {i: int(R.qubit[k]) for k in range(R.num) if not R.final[k] and R.round[k] == R.last and not R.random[int(R.qubit[k])] for i in R.of[k]}


def neighbours(R, X, M, block, xy, sure=5.0, reach=2):
    """[(k, j, c, error)]: readings k of the last round that are wrong more often if the neighbour j read 1 (c < 0) or 0 (c > 0).  xy: the place of every qubit"""
    even, owner, tied = balance(R, M, block), owners(R), {}
    for i, q in owner.items():                                                        # the two data qubits of a check of two have values that are tied by the value of the check
        ks = [int(k) for k in range(R.num) if R.final[k] and i in R.of[k]]
        if len(ks) == 2:
            tied[ks[0], ks[1]] = tied[ks[1], ks[0]] = q
    end = [int(k) for k in range(R.num) if R.final[k] or (R.round[k] == R.last)]
    free = [k for k in end if R.final[k] or R.random[int(R.qubit[k])]]                # values that are random in every run
    one = {j: M[:, j] == 1 for j in free}
    out = []
    for k in end:
        a = xy[int(R.qubit[k])]
        near = [j for j in free if j != k and max(abs(a[0] - xy[int(R.qubit[j])][0]), abs(a[1] - xy[int(R.qubit[j])][1])) <= reach]
        ev = R.of[k]
        if len(ev) == 2:
            x, y = X[:, ev[0]], X[:, ev[1]]
            for j in near:
                w = even[tied[k, j]] if (k, j) in tied else None
                if (k, j) in tied and w is None:
                    continue
                c, e = compare(x, y, one[j], w)
                if abs(c) > sure * e:
                    out.append((k, j, float(c), float(e)))
        elif len(ev) == 1 and not R.final[k]:                                         # the last reading of a check with random values: nothing else in its event depends on a data qubit
            x = X[:, ev[0]]
            r = x.mean()
            for j in near:
                if not R.final[j]:
                    continue
                u = one[j]
                c, e = (x[~u].mean() - x[u].mean()) / 2 / (1 - 2 * r), np.sqrt(r * (1 - r) * (1 / u.sum() + 1 / (~u).sum())) / 2 / (1 - 2 * r)
                if abs(c) > sure * e:
                    out.append((k, j, float(c), float(e)))
    return out


def learn(R, X, M, block, by=3e-3, cross=()):
    """s of every reading, and what was found on the way.  X: events, M: readings, block: the block of every run (all of the runs to learn from); cross: what `neighbours` found"""
    s, info = np.zeros(R.num), {}
    at = {(int(R.qubit[k]), int(R.round[k])): k for k in range(R.num) if not R.final[k]}
    last, found, even, owner = R.last, {}, balance(R, M, block), owners(R)
    for q in R.checks:
        k = [at[q, t] for t in range(last + 1)]
        groups = {"first": [0], "middle": list(range(1, last)), "last": [last]}
        out = {}
        if R.random[q]:
            num, inv = 0.0, 0.0
            for t in groups["middle"]:
                d, e = compare(X[:, R.of[k[t]][0]], X[:, R.of[k[t]][1]], M[:, k[t]] == 1)
                num, inv = num + d / e ** 2, inv + e ** -2
            mid, e = num / inv, inv ** -.5
            out["middle"] = (mid, e)
            for name, t, u in (("first", 0, 1), ("last", last, last - 1)):
                a, one = X[:, R.of[k[t]][0]], M[:, k[t]] == 1
                r = a.mean()
                d = (a[~one].mean() - a[one].mean()) / 2 / (1 - 2 * r)
                turn = (M[:, k[t]] ^ M[:, k[u]]).mean() > .5                          # does the value change between the two rounds?
                out[name] = (d + (-mid if turn else mid) / (1 - 2 * r), np.sqrt(r * (1 - r) * (1 / one.sum() + 1 / (~one).sum())) / 2 / (1 - 2 * r))
        else:
            for name, ts in groups.items():
                if even[q] is None:
                    out[name] = (np.nan, np.inf)
                    continue
                num, inv = 0.0, 0.0
                for t in ts:
                    d, e = compare(X[:, R.of[k[t]][0]], X[:, R.of[k[t]][1]], M[:, k[t]] == 1, even[q])
                    num, inv = num + d / e ** 2, inv + e ** -2
                out[name] = (num / inv, inv ** -.5)
        rate = {name: float(np.mean([pair(X[:, R.of[k[t]][0]], X[:, R.of[k[t]][1]]) for t in ts if len(R.of[k[t]]) == 2] or [0.0])) for name, ts in groups.items()}
        for name in out:                                                              # the shares are those of the runs with one reading, not with one value, and the readings before and after have their own s
            out[name] = tuple(x / (1 - 6 * rate[name]) for x in out[name])
        found[q] = out
    usual = [v["middle"][0] for v in found.values() if np.isfinite(v["middle"][0])]
    usual = float(np.median(usual)) if usual else 0.0                                 # for a check that began with the same value in every block
    for q in R.checks:
        k, out = [at[q, t] for t in range(last + 1)], found[q]
        mid = out["middle"][0] if np.isfinite(out["middle"][0]) else usual
        for name in ("first", "last"):
            out[name + ", found"] = out[name]
            out[name] = shrink(out[name][0], out[name][1], mid, by) if np.isfinite(out[name][0]) else mid
        s[k[1:-1]], s[k[0]], s[k[-1]] = mid, out["first"], out["last"]
        info[q] = out
    # the data qubits
    data = np.flatnonzero(R.final)
    two = {}
    for k in data:
        if len(R.of[k]) == 2:
            a, b, one = X[:, R.of[k][0]], X[:, R.of[k][1]], M[:, k] == 1
            two[int(k)] = tuple(x / (1 - 2 * pair(a, b)) for x in compare(a, b, one))
    typical = float(np.median([v[0] for v in two.values()])) if two else 0.0
    one_ = {}
    for k in data:                                                                    # with one event: is the event more frequent where 0 was read?  With equal weights for both beginnings the other readings of it do not depend on this one
        if len(R.of[k]) == 1:
            i, one = R.of[k][0], M[:, k] == 1
            w = even[owner[i]] if even.get(owner.get(i)) is not None else np.full(len(M), 1.0 / len(M))
            y, m = X[:, i], float((w * X[:, i]).sum() / w.sum())
            u, v = w[~one], w[one]
            d = (float((u * y[~one]).sum() / u.sum()) - float((v * y[one]).sum() / v.sum())) / 2 / (1 - 2 * m)
            e = np.sqrt(m * (1 - m) * ((u ** 2).sum() / u.sum() ** 2 + (v ** 2).sum() / v.sum() ** 2)) / 2 / (1 - 2 * m)
            for a, j, c, by_ in cross:                                                # other readings of this event that depend on this qubit
                if j == k and i in R.of[int(a)]:
                    z = 1 - 2 * pair(X[:, R.of[int(a)][0]], X[:, R.of[int(a)][1]]) if len(R.of[int(a)]) == 2 else 1.0
                    d, e = d - c / z, np.hypot(e, by_ / z)
            one_[int(k)] = (float(d), float(e))
    for k in data:
        k = int(k)
        if k in two:
            s[k] = two[k][0]
        elif k in one_:
            s[k] = shrink(one_[k][0], one_[k][1], typical, by)
    info["data"] = {"two": two, "one": one_, "typical": typical}
    return s, info


def signs(M):
    """+1 if the reading is 1, -1 if it is 0, the mean over the runs: with this weight s enters a rate that was learned from them"""
    return 2.0 * M.mean(axis=0) - 1.0


def faults(R, F):
    """the fault of `F` (full_odds.Full) that is `this reading was wrong`, or -1; F joins faults with the same events and the same effect on the bit"""
    at = {}
    for i in range(F.N):
        d = F.det[i]
        at[tuple(sorted(int(x) for x in d[d >= 0])), int(F.flip[i])] = i
    return np.array([at.get((R.of[k], int(R.flips[k])), -1) for k in range(R.num)])


def weights(F, which, s, M, cross=()):
    """what Full.limit wants as `own`: the faults that depend on the readings, and their weights for every run.  The probabilities in F are those of a check that is 0 as often as 1.  Two data qubits at a side
    can have the same effect: then the changes of both are added"""
    n = len(M)
    own, both = np.where(M == 0, 1.0, -1.0) * s[None, :], np.zeros((n, len(s)))
    for k, j, c in ((int(v[0]), int(v[1]), float(v[2])) for v in cross):
        both[:, k] += np.where(M[:, j] == 0, c, -c)
    touched = np.zeros(len(s), dtype=bool)
    touched[[int(v[0]) for v in cross]] = True
    k = np.flatnonzero((which >= 0) & ((s != 0) | touched))
    i, back = np.unique(which[k], return_inverse=True)
    A, C = np.zeros((n, len(i))), np.zeros((n, len(i)))
    np.add.at(A.T, back.ravel(), own[:, k].T)
    np.add.at(C.T, back.ravel(), both[:, k].T)
    p = F.p[i][None, :]
    wrong = np.clip(p + A + C, 0.1 * p, 0.5)                                          # the value was not the one that was read
    right = np.clip(p - A + C, 0.1 * p, 0.5)
    return i, np.log((1 - right) / wrong)
