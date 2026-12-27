#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
device_pack.py -- packs the experiments of the public record 10.5281/zenodo.13273331 (CC BY 4.0) one per file, data only.

Reads single members of the public zip through range requests (the whole zip is 5.7 GB), nothing is executed.  Every output file
holds: metadata, both error models as text, detection events, true observable flips, the answers of the published decoders, and for
each detector the place of its measured check and its round, read from the text of the ideal circuit.  A list with the SHA-256 of
every member is written next to them.

    python -I -X utf8 -B device_pack.py OUTDIR PATCH:BASES:CYCLES [...]        e.g.  d7_at_q6_7:XZ:10,13,30   d5:XZ:13   d3:XZ:13
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.request
import zipfile

import numpy as np

URL = "https://zenodo.org/api/records/13273331/files/google_105Q_surface_code_d3_d5_d7.zip/content"
ROOT = "google_105Q_surface_code_d3_d5_d7"
SHORT = {"correlated_matching_decoder_with_rl_optimized_prior": "corr_rl", "correlated_matching_decoder_with_si1000_prior": "corr_si",
         "harmony_decoder_with_rl_optimized_prior": "harmony_rl", "harmony_decoder_with_si1000_prior": "harmony_si", "libra_decoder_with_rl_optimized_prior": "libra_rl"}


class Remote(io.RawIOBase):
    def __init__(self, url, block=1 << 20):
        self.url, self.pos, self.block, self.cache, self.got = url, 0, block, {}, 0
        r = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-client", "Range": "bytes=0-0"}), timeout=60)
        if r.status != 206:
            raise SystemExit("the server does not serve ranges")
        self.size = int(r.headers["Content-Range"].split("/")[-1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, o, w=0):
        self.pos = o if w == 0 else (self.pos + o if w == 1 else self.size + o)
        return self.pos

    def _range(self, a, b):
        err = None
        for k in range(8):
            try:
                r = urllib.request.urlopen(urllib.request.Request(self.url, headers={"User-Agent": "research-client", "Range": "bytes=%d-%d" % (a, b - 1)}), timeout=180)
                x = r.read()
                if len(x) == b - a:
                    self.got += len(x)
                    return x
            except Exception as e:
                err = e
            time.sleep(5 * (k + 1))
        raise SystemExit("range failed: %r" % (err,))

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if n > 4 * self.block:
            x = self._range(self.pos, self.pos + n)
            self.pos += n
            return x
        out, a = b"", self.pos
        while len(out) < n:
            k = (a + len(out)) // self.block
            if k not in self.cache:
                if len(self.cache) > 64:
                    self.cache.pop(next(iter(self.cache)))
                self.cache[k] = self._range(k * self.block, min(self.size, (k + 1) * self.block))
            o = a + len(out) - k * self.block
            out += self.cache[k][o:o + n - len(out)]
        self.pos += n
        return out

    def readinto(self, b):
        x = self.read(len(b))
        b[:len(x)] = x
        return len(x)


def places(circuit):
    out = []
    for m in re.finditer(r"^DETECTOR\(([^)]*)\)", circuit, re.M):
        v = [float(x) for x in m.group(1).split(",")]
        if len(v) % 3:
            raise SystemExit("strange coordinates of a detector")
        out.append((v[-3], v[-2], max(v[2::3])))                           # the last triple is the measured check; the round is the latest
    a = np.asarray(out)
    if (a != np.round(a)).any():
        raise SystemExit("coordinates that are not whole numbers")
    return a.astype(np.int16)


def main(argv):
    out = argv[0]
    os.makedirs(out, exist_ok=True)
    z = zipfile.ZipFile(Remote(URL))
    names = set(z.namelist())
    patches = sorted({n.split("/")[1] for n in names if re.match(ROOT + r"/d\d+_at_q\d+_\d+/", n)})
    want = []
    for a in argv[1:]:
        p, bases, cyc = a.split(":")
        for q in [x for x in patches if x == p or x.startswith(p + "_at_")]:
            want += [(q, b, int(c)) for b in bases for c in cyc.split(",")]
    listing_file = os.path.join(out, "MEMBERS.json")
    listing = json.load(open(listing_file)) if os.path.exists(listing_file) else {"record": "10.5281/zenodo.13273331", "zip": ROOT + ".zip", "licence": "CC BY 4.0", "files": {}}
    for q, b, c in want:
        fn = "dev_%s_%s_r%03d.npz" % (q.replace("_at_", "_"), b, c)
        if fn in listing["files"] and os.path.exists(os.path.join(out, fn)):
            continue
        base, sha, arr = "%s/%s/%s/r%02d" % (ROOT, q, b, c), {}, {}

        def member(rel):
            n = "%s/%s" % (base, rel)
            x = z.read(n)
            sha[rel] = hashlib.sha256(x).hexdigest()
            return x
        if base + "/metadata.json" not in names:
            base = "%s/%s/%s/r%d" % (ROOT, q, b, c)
        arr["metadata"] = np.frombuffer(member("metadata.json"), dtype=np.uint8)
        arr["places"] = places(member("circuit_ideal.stim").decode("utf-8"))
        arr["detection_events"] = np.frombuffer(member("detection_events.b8"), dtype=np.uint8)
        arr["obs_flips_actual"] = np.frombuffer(member("obs_flips_actual.b8"), dtype=np.uint8)
        for long, short in SHORT.items():
            f = "decoding_results/%s/obs_flips_predicted.b8" % long
            if "%s/%s" % (base, f) in names:
                arr["pred_" + short] = np.frombuffer(member(f), dtype=np.uint8)
        arr["dem_rl"] = np.frombuffer(member("decoding_results/correlated_matching_decoder_with_rl_optimized_prior/error_model.dem"), dtype=np.uint8)
        arr["dem_si"] = np.frombuffer(member("decoding_results/correlated_matching_decoder_with_si1000_prior/error_model.dem"), dtype=np.uint8)
        np.savez_compressed(os.path.join(out, fn), **arr)
        listing["files"][fn] = {"members": sha, "bytes": os.path.getsize(os.path.join(out, fn))}
        json.dump(listing, open(listing_file, "w"), indent=1)
        print(fn, round(os.path.getsize(os.path.join(out, fn)) / 1e6, 2), "MB", sorted(k for k in arr if k.startswith("pred_")), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
