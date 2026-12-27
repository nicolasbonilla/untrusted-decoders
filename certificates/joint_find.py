#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
joint_find.py -- makes the two certificates for joint measurements along a row of patches (verify_joint.py checks them; nothing in here has to be trusted).

    python joint_find.py KINDS_JOINT.json P S R R_AFTER OUT_FOLDER       R: the factor for a column, R_AFTER: for a layer.  0.01 above the least that
                                                                     is possible they are, for the five noises 0.0005, 0.0010, ..., with S = 0.80, 0.79, 0.78, 0.77, 0.75:
                                                                     R = 0.240, 0.355, 0.465, 0.585, 0.740 and R_AFTER = 0.220, 0.330, 0.440, 0.560, 0.720
"""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import find as F  # noqa: E402
import verify as VF  # noqa: E402
import verify_joint as VJ  # noqa: E402


def main(a):
    K, p, s, out = json.load(open(a[1], encoding="utf-8")), a[2], a[3], a[6]
    order = json.load(open(os.path.join(HERE, "order_stim_Z.json"), encoding="utf-8"))["order"]
    os.makedirs(out, exist_ok=True)
    words = None
    for to in VJ.WHAT:
        t, r = time.time(), a[5] if to == "after" else a[4]
        axis, direction, kinds = VJ.problem(K, to)
        kinds = sorted(kinds)
        f, tmp = os.path.join(out, "joint_%s_%s.json" % (to, p)), os.path.join(out, "kinds_%s_%s.json" % (to, p))
        json.dump({"circuit": "joint", "basis": "Z", "displacements": K["displacements"], "axis": axis, "direction": direction, "kinds": kinds}, open(tmp, "w", encoding="utf-8"))
        keep = VF.allowed_words                                                                # the list of words is the same both times
        if words is not None:
            VF.allowed_words = lambda *_a: words
        T = F.Table(tmp, p, s, 4, order=order)
        VF.allowed_words, words = keep, T.words
        os.remove(tmp)
        V = T.solve(float(r))
        if V is None:
            print("%s p = %s: no table at %s" % (to, p, r), flush=True)
            continue
        x = {"name": "joint measurements along a row of patches, towards '%s'" % to, "p": p, "s": s, "r": r, "K": 4, "displacements": K["displacements"], "axis": axis, "direction": direction, "kinds": kinds,
             "weights": T.W, "side_weights": T.side, "order": T.A, "C": "99999", "table": [max(int(math.ceil(z * VF.V1)), 1) for z in V]}
        json.dump(x, open(f, "w", encoding="utf-8"))
        _n, C = VF.check(f)
        x["C"] = "%.3f" % (math.ceil(float(C) * 1000 + 1e-6) / 1000)
        json.dump(x, open(f, "w", encoding="utf-8"))
        print("%s p = %s s = %s: %d kinds, %d states, r = %s, C = %s, weights %s, sides %s; %.0f s" % (to, p, s, len(kinds), len(V), r, x["C"], T.W, T.side, time.time() - t), flush=True)


if __name__ == "__main__":
    main(sys.argv)
