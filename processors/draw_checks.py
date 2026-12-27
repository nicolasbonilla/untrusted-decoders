#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
draw_checks.py -- the tests of exact_draw.py and drawn_decoders.py, with their numbers in one file.

    python -X utf8 -B draw_checks.py OUT.json [all | counting | completed | decoders | networks] ...

all        distance 3 against the sum over all sets of up to six faults
counting   small codes against counting
completed  drawn faults, completed for both kinds of detectors, against the sampler of the circuit
decoders   matching with and without correlations behind the check: on drawn runs and counted
networks   the same with a released network (needs the folder with its weights in LAW_WEIGHTS_DIR)
Parts that are not named keep what the file already has.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "runs"))
P5 = {"code": "ours", "d": 5, "T": 5, "basis": "X", "p": 0.0025, "unit": 0.5}
P7 = {"code": "ours", "d": 7, "T": 7, "basis": "Z", "p": 0.0025, "unit": 0.5}


def main(a):
    import drawn_decoders as DD
    import exact_draw as ED
    parts = {"all": ED.test_all, "counting": ED.test, "completed": DD.test, "decoders": lambda: [DD.against_counting(P5, 3.0, 30000, 15000), DD.against_counting(P7, 3.0, 20000, 10000)],
             "networks": lambda: [DD.against_counting(P5, 3.0, 8000, 8000, nets=("fast",))]}
    out = json.load(open(a[0], encoding="utf-8")) if os.path.isfile(a[0]) else {}
    for name in a[1:] or [k for k in parts if k != "networks"]:
        t = time.time()
        out[name] = {"results": parts[name](), "seconds": None}
        out[name]["seconds"] = round(time.time() - t)
        json.dump(out, open(a[0], "w", encoding="utf-8", newline="\n"), indent=1)
        print(name, "done,", out[name]["seconds"], "s")
    for r in out.get("decoders", {}).get("results", []) + out.get("networks", {}).get("results", []):
        print("d = %d basis %s, %d drawn runs, %d counted: %s" % (r["d"], r["basis"], r["runs"], r["shots"], "; ".join("%s %.5g / %.5g (%.1f)" % (k, v["drawn"], v["counted"], v["deviation"]) for k, v in r["decoders"].items())))


if __name__ == "__main__":
    main(sys.argv[1:])
