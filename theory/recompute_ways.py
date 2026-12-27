#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""recompute_ways.py WORKERS [LARGEST] -- all numbers of the explicit bound with the rule of dangerous_ways.py -> bound/finite_ways.jsonl, bound/strip_ways.jsonl
and, for an experiment of any number of rounds with its ends, bound/any_ways.jsonl;
what is already in the files is not computed again.  LARGEST: the largest distance done here (memory)"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
FIN, STR, ANY = (os.path.join(HERE, "bound", f) for f in ("finite_ways.jsonl", "strip_ways.jsonl", "any_ways.jsonl"))


def done(f, keys):
    return {tuple(json.loads(z)[k] for k in keys) for z in open(f, encoding="utf-8")} if os.path.exists(f) else set()


def main(n, largest):
    jobs, a, b, c = [], done(FIN, ("d", "p", "basis")), done(STR, ("d", "p", "basis")), done(ANY, ("d", "p", "basis"))
    for d in (3, 5, 7, 9, 11, 13):
        for p in ("0.0005", "0.001", "0.0015", "0.002", "0.0025"):
            for basis in ("X", "Z") if p == "0.001" else ("X",):
                if (d, float(p), basis) not in a:
                    jobs.append((d ** 3, ["finite", "%d:%d" % (d, d), basis, p, 3, 0.5, 0, 0, 400, FIN]))
    for d, p in ((17, "0.001"), (17, "0.0015"), (17, "0.002"), (21, "0.001")):                           # 2 to 6 GB of memory each
        if (d, float(p), "X") not in a:
            jobs.append((d ** 3, ["finite", "%d:%d" % (d, d), "X", p, 3, 0.5, 0, 0, 400, FIN]))
    S = {"0.0002": (5, 9, 13, 15, 17), "0.0005": (5, 9, 13, 17, 19, 21, 25, 29, 33), "0.0008": (5, 9, 13, 17, 21, 25, 27, 29, 33),
         "0.001": (3, 5, 7, 9, 11, 13, 17, 21, 25, 27, 29, 31, 33), "0.0015": (5, 9, 13, 17, 21, 25, 29, 33), "0.002": (5, 9, 13, 17, 21, 25, 29, 33), "0.0025": (5, 9, 13, 17, 21)}
    for p, D in S.items():
        for d in D:
            for basis in ("X", "Z") if (p, d) in (("0.001", 5), ("0.001", 13), ("0.001", 27), ("0.001", 29), ("0.0005", 19)) else ("X",):
                if (d, float(p), basis) not in b:
                    jobs.append((d ** 3 / 8 * (1 + 1000 * float(p)), ["strip", d, basis, p, 3, 0.5, 0, 0, 600, STR]))
    for p, d in (("0.001", 5), ("0.001", 9), ("0.001", 13), ("0.001", 17), ("0.001", 21), ("0.001", 25), ("0.001", 27), ("0.001", 29), ("0.0005", 17), ("0.0005", 19), ("0.0005", 21)):
        for basis in ("X", "Z"):
            if (d, float(p), basis) not in c:
                jobs.append((d ** 3 / 8 * (1 + 1000 * float(p)), ["strip-any", d, basis, p, 3, 0.5, 0, 0, 600, ANY]))
    jobs = sorted([j for j in jobs if int(str(j[1][1]).split(":")[0]) <= largest], key=lambda j: j[0])
    env = dict(os.environ, EFFECT="whole", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUTF8="1")

    def run(j):
        t = time.time()
        big = int(str(j[1][1]).split(":")[0]) >= (11 if j[1][0] == "finite" else 25)                  # single precision saves memory
        r = subprocess.run([sys.executable, "-B", os.path.join(HERE, "dangerous_ways.py")] + [str(x) for x in j[1]], env=dict(env, SMALL="1" if big else "0"), capture_output=True, text=True)
        out = (r.stdout.strip().splitlines() or r.stderr.strip().splitlines()[-1:] or ["nothing"])[-1]
        print(time.strftime("%H:%M:%S", time.gmtime()), "%.0f s" % (time.time() - t), out[:260], flush=True)
    with ThreadPoolExecutor(n) as ex:
        list(ex.map(run, jobs))
    print("finished", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 99)
