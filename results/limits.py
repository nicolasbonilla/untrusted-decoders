#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
limits.py -- how a statement with a limit, written before a run, is compared with what came (used by paper/expectations.py)
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import values as V  # noqa: E402

OUT = os.path.join(HERE, "tables")
j = V.j
COUNT = {"all": 0, "held": 0, "good_side": 0, "open": 0}


def frac(s):
    a, _, b = str(s).partition("/")
    return float(a) / float(b or 1)


class One:
    """one expectation with its outcome"""

    def __init__(self, expected, found, held, good=False):
        self.expected, self.found, self.held, self.good = expected, found, held, good
        COUNT["all"] += 1
        if held is None:
            COUNT["open"] += 1
        elif held:
            COUNT["held"] += 1
        elif good:
            COUNT["good_side"] += 1

    def tex(self):
        if self.held is None:
            return r"\emph{%s}" % ("open" if self.found == "running" else self.found)          # no result when the text was closed
        return self.found if self.held else r"{\boldmath\textbf{%s}}%s" % (self.found, r"$^\dagger$" if self.good else "")


def num(x, n):
    s = "%.*f" % (n, x)
    return "$%s$" % s if s.startswith("-") else s


def rng(x, lo, hi, n=2, better=None):
    """a range; better = 'low' or 'high': the side on which a miss is favorable"""
    ok = lo <= x <= hi
    return One("%s--%s" % (num(lo, n) if lo < 0 else "%.*f" % (n, lo), "%.*f" % (n, hi)), num(x, n), ok, (better == "low" and x < lo) or (better == "high" and x > hi))


def least(x, lo, n=2):
    return One(r"$\ge%s$" % ("%.*f" % (n, lo)), num(x, n), x >= lo)


def most(x, hi, n=2):
    return One(r"$\le%s$" % ("%.*f" % (n, hi)), num(x, n), x <= hi)


def above(x, lo, n=2):
    return One(r"$>%s$" % ("%.*f" % (n, lo)), num(x, n), x > lo)


def below(x, hi, n=2):
    return One(r"$<%s$" % ("%.*f" % (n, hi)), num(x, n), x < hi)


def says(expected, found, held, good=False):
    return One(expected, found, held, good)


def same(items):
    """the same expectation for several values: written once"""
    e = [i.expected for i in items]
    assert len(set(e)) == 1, e
    return ("each " + e[0] if len(e) > 1 else e[0]), "; ".join(i.tex() for i in items)


def row(what, items, once=False):
    if once:
        e, f = same(items)
    else:
        e, f = "; ".join(i.expected for i in items), "; ".join(i.tex() for i in items)
    return [what, e, f]


def yes(ok, found="yes", expected="yes", good=False):
    return One(expected, found if ok else ("no" if found == "yes" else found), bool(ok), good)


