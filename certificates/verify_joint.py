#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_joint.py -- checks the certificates for joint measurements of surface-code qubits by lattice surgery, any number of them along a row of patches.  Python alone, no other library.

    python verify_joint.py [FOLDER [P]]      FOLDER (default: joint, next to this program) holds kinds_joint.json and, for every noise P, joint_right_P.json and joint_after_P.json;
                                           without P all of them are checked, and the result is written to checked.json there

THE STATEMENT.  n patches of odd distance d >= 3 stand in a row for R rounds and start in |0...0>.  Neighbours are joined and separated again, at most m times for every pair, each time for J >= 3 rounds or more,
with one round or more before the first joining, between two joinings of the same pair and after the last separation (circuit: patch_row.py).  Each joining measures the product Z Z of two logical qubits; at the
end all patches are read out.  Every one of these bits gets its own check, with the weights of the files.  Then for every margin g >= 0 and every decoder the probability that ANY of the bits is wrong is at most

        exp(s g / 2) * n (d + 1) (R + 2m + 1) * [ C r^(d-2) + C' r'^(J-2) ],        C and r of joint_right, C' and r' of joint_after.

THE PROOF is that of verify.py with these changes.
(1) SIDES.  An edge to a side belongs to one side: the outer left one, the outer right one, or one of the pieces into which the joinings of a seam cut the time.  With J >= 3 no detector has edges to two sides.
    Up to detectors every bit is the parity of the faults at a set S of sides: the outcome of the k-th joining that at the first k pieces of its seam, the bit of a patch at the end that at the left side and at
    all pieces of the seams on its left.  So a wrong answer behind the check comes with a path between two DIFFERENT sides whose cost is at most g, whichever bit it is.  The allowed words do not depend on the
    bit, and the sum over all paths between different sides covers all bits at once.
(2) TWO SUMS.  A path is counted from its end further to the left, or, if both ends belong to the same seam, from the earlier one.  From there at least d - 2 columns are left to a detector with an edge to a side
    further to the right (joint_right), or at least J - 2 layers to one with an edge to a later piece of the same seam (joint_after).  Beyond that the number of columns or layers left is negative and its power
    above one, so that the inequality for the last edge holds there too.  Every edge to a side may be the first one of a path and the last one.
(3) STARTS.  Next to the pieces of one seam there are at most (d+1)(R+2m+1) detectors, next to the left side (d+1)(R+1)/2, together at most n (d+1)(R+2m+1).
(4) A WAY OVER MISSING PLACES.  Replace every step to a missing place by the edge to its side.  All missing places of a piece belong to one side, places of different pieces are more than one step apart, so the
    number of edges to each side changes by an even number and every bit is the same.  The edges to the sides weigh no more than any edge between two detectors, and their key has 0 as second and third number.
    So the list of allowed words is that of a memory.
Taken from joint_kinds.py, and not checked again here: that the list of surroundings is complete, that these edges exist, the numbers of detectors at which a path can start, and the columns and layers on its way.
(The list also covers joinings of two rounds.  There a detector can lie between two pieces; for one bit alone its edges to sides that count for this bit are one edge, and so are those to the others, and the sum
of the probabilities is what the kinds hold.)
"""
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import verify as VF  # noqa: E402

WHAT = ("right", "after")


def problem(K, what):
    """what a certificate has to be about: axis, direction, and the kinds as 12 edges and twice the edge to a side (units p/15), as the first and as the last one of a path"""
    axis, direction = (K["layers"]["axis"], K["layers"]["toward after"]) if what == "after" else (K["columns"]["axis"], K["columns"]["toward right"])
    return axis, direction, {tuple(k[:12]) + (k[12], k[12]) for k in K["kinds"]}


def check(kinds_file, names):
    K = json.load(open(kinds_file, encoding="utf-8"))
    X = [json.load(open(f, encoding="utf-8")) for f in names]
    same = ("p", "s", "K", "displacements", "weights", "side_weights", "order")
    assert len(X) == len(WHAT) and all(x[k] == X[0][k] for x in X for k in same), "the certificates are not for one check: stop"
    assert X[0]["displacements"] == K["displacements"] and X[0]["side_weights"][0] == X[0]["side_weights"][1]
    for x, what in zip(X, WHAT):
        axis, direction, kinds = problem(K, what)
        assert (x["axis"], x["direction"]) == (axis, direction), "a certificate for another direction: stop"
        assert {tuple(k) for k in x["kinds"]} == kinds, "other kinds: stop"
    assert X[0]["side_weights"][0] <= min(X[0]["weights"]), "an edge to a side is heavier than an edge between detectors: stop"
    n, C = 0, []
    for f in names:
        m, c = VF.check(f)
        n, C = n + m, C + [float(c)]
    assert all(float(x["C"]) - c < 0.002 for x, c in zip(X, C)), "a stated constant is not the one that the numbers give: stop"
    r = [float(x["r"]) for x in X]
    print("PATCHES IN A ROW, p = %s: every odd d, any number of joinings, g >= 0 and every decoder, all bits at once: exp(%g g) n (d+1) (R+2m+1) (%s * %s^(d-2) + %s * %s^(J-2));  %d inequalities" % (
        X[0]["p"], float(X[0]["s"]) / 2, X[0]["C"], r[0], X[1]["C"], r[1], n), flush=True)
    return {"p": float(X[0]["p"]), "s": float(X[0]["s"]), "r": r, "C": [float(x["C"]) for x in X], "C computed": C, "inequalities": n, "states": len(X[0]["table"]), "kinds": len(K["kinds"]), "holds": True}


if __name__ == "__main__":
    folder = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(HERE, "joint")
    out = []
    for name in sorted(glob.glob(os.path.join(folder, "joint_right_*.json"))):
        p = re.search(r"joint_right_([0-9.]+)\.json$", name).group(1)
        if len(sys.argv) < 3 or sys.argv[2] == p:
            out.append(check(os.path.join(folder, "kinds_joint.json"), [os.path.join(folder, "joint_%s_%s.json" % (what, p)) for what in WHAT]))
    assert out, "nothing to check: stop"
    if len(sys.argv) < 3:
        with open(os.path.join(folder, "checked.json"), "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(out, indent=1) + "\n")
    print("%d noise levels, %d inequalities, all hold" % (len(out), sum(x["inequalities"] for x in out)))
