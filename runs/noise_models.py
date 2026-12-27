#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
noise_models.py -- noise models for recorded runs: reading a detector error model as a list of faults, carrying a model from one number of rounds to another, and writing it with the lines of a template.

A fault is (events, flips the bit or not).  Faults that are the same up to a shift in time form a class; the first `head` layers and the last `tail` layers have values of their own, all others share one (this is how the
deposited models are tied, see classes()).

    python noise_models.py check PACK_A.npz PACK_B.npz      carries the deposited models from the rounds of A to those of B and compares with the deposited models of B
"""
from __future__ import annotations

import collections
import json
import re
import sys

import numpy as np

LINE = re.compile(r"\s*error(?:\[[^\]]*\])?\(([^)]*)\)(.*)")


def faults(text):
    """[(probability, events, flips the bit)] in the order of the lines"""
    out = []
    for line in text.splitlines():
        m = LINE.match(line)
        if m:
            t = m.group(2).replace("^", " ").split()
            d = collections.Counter(int(x[1:]) for x in t if x[0] == "D")
            out.append((float(m.group(1)), tuple(sorted(k for k, c in d.items() if c % 2)), sum(x[0] == "L" for x in t) % 2))
    return out


def write(template, p):
    """the template with other probabilities, line by line"""
    out, k = [], 0
    for line in template.splitlines():
        m = LINE.match(line)
        if m:
            line = "error(%.17g)%s" % (min(max(float(p[k]), 1e-12), 0.5), m.group(2))
            k += 1
        out.append(line)
    assert k == len(p)
    return "\n".join(out) + "\n"


def shape(places, events, bit):
    """the fault without its time, and the layer in which it begins"""
    q = np.asarray(places)[list(events)]
    t = int(q[:, 2].min())
    return (tuple(sorted(tuple(int(v) for v in x) for x in (q - [0, 0, t]).tolist())), int(bit)), t


def key(places, last, events, bit, head=2, tail=2):
    s, t = shape(places, events, bit)
    return s + (("first", t) if t < head else ("last", t - last) if t > last - tail - 1 else ("middle",),)


def classes(text, places, head=2, tail=2):
    """{class: [probabilities]}"""
    last, C = int(np.asarray(places)[:, 2].max()), collections.defaultdict(list)
    for p, d, l in faults(text):
        C[key(places, last, d, l, head, tail)].append(p)
    return C


def carry(text, places, template, places_new, head=2, tail=2):
    """the model `text` (places `places`) for another number of rounds: the lines of `template`, every fault with the probability of its class"""
    C = {k: float(np.mean(v)) for k, v in classes(text, places, head, tail).items()}
    last, p, lost = int(np.asarray(places_new)[:, 2].max()), [], 0
    for q, d, l in faults(template):
        k = key(places_new, last, d, l, head, tail)
        lost += k not in C
        p.append(C.get(k, q))
    return write(template, p), lost


def main():
    A, B = (np.load(f, allow_pickle=False) for f in sys.argv[2:4])
    for name in ("rl", "si"):
        a, b = (bytes(z["dem_" + name]).decode("utf-8") for z in (A, B))
        C = classes(a, A["places"])
        print(name, "classes", len(C), "largest spread inside a class of the middle: %.2g" % max((max(v) / min(v) - 1 for k, v in C.items() if k[-1] == ("middle",)), default=0))
        new, lost = carry(a, A["places"], b, B["places"])
        x, y = (np.array([f[0] for f in faults(t)]) for t in (new, b))
        print("   faults", len(y), "without a class", lost, "| same value: %.4f, largest ratio %.4g" % ((abs(x / y - 1) < 1e-6).mean(), max((x / y).max(), (y / x).max())))


if __name__ == "__main__":
    main()
