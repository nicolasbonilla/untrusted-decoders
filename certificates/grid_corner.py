#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
grid_corner.py -- the histories of a corner where four patches meet, in four successive rounds, and plans for 2 x 2 patches in which all of them occur.

A state of the corner: the seams that are joined in a round, of the two H (patches side by side) and the two V (patches above each other); an H and a V have a patch in common, so they never occur together, nor in
successive rounds.  Every joining lasts three rounds or more.
"""
import itertools
from collections import deque

H0, H1, V0, V1 = 1, 2, 4, 8
STATES = (0, H0, H1, H0 | H1, V0, V1, V0 | V1)
SHORT = 3


def follow(s, t):
    """whether the state t may follow s"""
    return not ((s & 3 and t & 12) or (s & 12 and t & 3))


def possible(w, first=False, last=False):
    """whether the states w can be successive rounds: rules of follow(), and no joining of fewer than three rounds lies inside; first / last: nothing before / after them"""
    if not all(follow(a, b) for a, b in zip(w, w[1:])):
        return False
    for b in (H0, H1, V0, V1):
        x = [bool(a & b) for a in w]
        i = 0
        while i < len(x):
            if x[i]:
                j = i
                while j < len(x) and x[j]:
                    j += 1
                if j - i < SHORT and (i > 0 or first) and (j < len(x) or last):
                    return False
                i = j
            else:
                i += 1
    return True


def inner():
    return {w for w in itertools.product(STATES, repeat=4) if possible(w)}


def long_walks(rounds):
    """sequences of states, each of `rounds` rounds with nothing joined in the first and in the last one, that together contain every inner history"""
    todo, out = inner(), []
    ages = {b: 0 for b in (H0, H1, V0, V1)}

    def options(node):
        """node: (the last three states, ages of the seams, cut at 3)"""
        w, age = node
        for t in STATES:
            if not follow(w[-1], t):
                continue
            new, ok = [], True
            for b, a in zip((H0, H1, V0, V1), age):
                if t & b:
                    new.append(min(a + 1, SHORT))
                else:
                    ok &= a == 0 or a >= SHORT
                    new.append(0)
            if ok:
                yield t, (w[1:] + (t,), tuple(new))
    del ages
    while todo:
        seq, node = [0, 0, 0], ((0, 0, 0), (0, 0, 0, 0))
        todo.discard((0, 0, 0, 0))
        while len(seq) < rounds - 6 and todo:
            seen, line, hit = {node: None}, deque([node]), None                                # the nearest history that is still missing
            while line and hit is None:
                x = line.popleft()
                for t, y in options(x):
                    if x[0] + (t,) in todo:
                        hit = (x, t, y)
                        break
                    if y not in seen:
                        seen[y] = (x, t)
                        line.append(y)
            assert hit is not None, "a history cannot be reached: stop"
            way, x = [hit[1]], hit[0]
            while seen[x] is not None:
                x, t = seen[x]
                way.append(t)
            for t in reversed(way):
                node = next(y for u, y in options(node) if u == t)
                seq.append(t)
                todo.discard(tuple(seq[-4:]))
        while any(node[1]):                                                                    # let the joinings end
            t = 0
            for b, a in zip((H0, H1, V0, V1), node[1]):
                if 0 < a < SHORT:
                    t |= b
            node = next(y for u, y in options(node) if u == t)
            seq.append(t)
            todo.discard(tuple(seq[-4:]))
        out.append(seq + [0])
    return out


def starts():
    """the states of rounds 2 and 3 behind round 1, in which nothing is joined"""
    return [(a, b) for a in STATES for b in STATES if possible((0, a, b), first=True)]


def seams(seq):
    """lists of joint phases (first, last round) for patch_grid.py from the states of the rounds 1, 2, ..."""
    out = {}
    for b in (H0, H1, V0, V1):
        q, i = [], 0
        while i < len(seq):
            if seq[i] & b:
                j = i
                while j < len(seq) and seq[j] & b:
                    j += 1
                q.append((i + 1, j))
                i = j
            else:
                i += 1
        out[b] = q
    return {(0, 0): out[H0], (0, 1): out[H1]}, {(0, 0): out[V0], (1, 0): out[V1]}


def finish(seq):
    """goes on until every joining has lasted three rounds, and adds a round in which nothing is joined"""
    seq = list(seq)
    while seq[-1]:
        t = 0
        for b in (H0, H1, V0, V1):
            n = 0
            while n < len(seq) and seq[-1 - n] & b:
                n += 1
            if 0 < n < SHORT:
                t |= b
        seq.append(t)
    return seq


def ends_of_plans():
    """short sequences: every start (states of rounds 2, 3) and, by the same sequences read backwards, every end"""
    out = []
    for a, b in starts():
        left = finish((0, a, b))
        out.append(left + left[::-1][1:] if len(left) > 1 else left)
    return out


if __name__ == "__main__":
    I = inner()
    print("inner histories", len(I), "starts", len(starts()))
    for n in (60, 120):
        W = long_walks(n)
        got = {tuple(w[i:i + 4]) for w in W for i in range(len(w) - 3)}
        print(n, "walks", len(W), "rounds", sum(map(len, W)), "covered", len(got & I), "others", len(got - I))
    E = ends_of_plans()
    print("short plans", len(E), "rounds", sorted({len(e) for e in E}))
    print("starts seen", len({tuple(e[:3]) for e in E}), "ends seen", len({tuple(e[::-1][:3]) for e in E}))
