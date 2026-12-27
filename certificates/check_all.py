#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_all.py [FOLDER] -- runs verify.py on every table_*.json of this folder, or of FOLDER (four at a time), and writes what was checked to its checked.json"""
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))


def one(f):
    r = subprocess.run([sys.executable, "-I", "-X", "utf8", "-B", os.path.join(HERE, "verify.py"), f], capture_output=True, text=True, encoding="utf-8")
    x = json.load(open(f, encoding="utf-8"))
    m = re.search(r"(\d+) kinds of detectors, (\d+) states, (\d+) inequalities hold \(closest ([0-9.]+)\).*computed ([0-9.]+)\)", r.stdout, re.S)
    if r.returncode or not m:
        return {"file": os.path.basename(f), "holds": False, "said": (r.stderr.strip().splitlines() or ["?"])[-1]}
    return {"file": os.path.basename(f), "holds": True, "name": x["name"], "p": float(x["p"]), "s": float(x["s"]), "r": float(x["r"]), "C": float(x["C"]), "K": x["K"], "kinds": int(m.group(1)),
            "states": int(m.group(2)), "inequalities": int(m.group(3)), "closest": float(m.group(4)), "C computed": float(m.group(5)), "sha256": hashlib.sha256(open(f, "rb").read()).hexdigest()}


if __name__ == "__main__":
    folder = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else HERE
    with ThreadPoolExecutor(4) as ex:
        out = list(ex.map(one, sorted(glob.glob(os.path.join(folder, "table_*.json")))))
    with open(os.path.join(folder, "checked.json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(out, indent=1) + "\n")
    for x in out:
        print(x["file"], "HOLDS: r = %g, C = %g, %d inequalities, closest %.6f" % (x["r"], x["C"], x["inequalities"], x["closest"]) if x["holds"] else "FAILS: " + x["said"])
    sys.exit(0 if all(x["holds"] for x in out) else 1)
