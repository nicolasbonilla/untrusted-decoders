#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
colour_events.py -- number of detection events of every run of the color-code record with d = 5 (record 14238944, CC BY 4.0), fetched file by file with range requests; read as data only.
The true flips are fetched with them and compared with those that were stored when the runs were decoded (law-colour), so that the order of the runs is the same.

    python -X utf8 -B colour_events.py OUT.npz
"""
import glob
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "runs"))
import colour_run as C                                                        # noqa: E402  (its functions "opened" and "bits" only)


def main(dst):
    out, z, t0 = {}, C.opened(None), time.time()
    for f in sorted(glob.glob(os.path.join(HERE, "..", "runs", "output", "law-colour", "col_*_d5.npz"))):
        ds, q = re.search(r"col_(\d)_d5", f).group(1), np.load(f, allow_pickle=False)
        for k in sorted(q.files):
            m = re.fullmatch(r"([XZ])_r(\d\d)_obs", k)
            if not m:
                continue
            folder = C.ROOT + "dataset_%s/d5/%s/r%s/" % (ds, m.group(1), m.group(2))
            n = json.loads(z.read(folder + "metadata.json"))["shots"]
            raw, obs = z.read(folder + "detection_events.b8"), C.bits(z.read(folder + "obs_flips_actual.b8"), 1)[:, 0]
            assert (np.packbits(obs) == q[k]).all(), folder
            x = np.frombuffer(raw, dtype=np.uint8).reshape(n, -1)
            out["%s_%s_%s" % (ds, m.group(1), m.group(2))] = np.unpackbits(x, axis=1).sum(axis=1).astype(np.uint16)
            print(folder[len(C.ROOT):], n, "events per run %.1f" % out["%s_%s_%s" % (ds, m.group(1), m.group(2))].mean(), "%.0f s" % (time.time() - t0), flush=True)
            np.savez_compressed(dst, **out)


if __name__ == "__main__":
    main(sys.argv[1])
