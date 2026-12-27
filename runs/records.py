#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
records.py -- other public records of memory experiments on hardware, one experiment at a time, data only (nothing of theirs is run).
Plan and guesses: log, 2026-12-23 23:33 and 23:39 UTC.

  syc:PATCH:BASIS:ROUNDS:PARITY   10.5281/zenodo.6804040   (Sycamore 2022)  PATCH d3_3_5, d3_5_3, d3_5_7, d3_7_5, d5_5_5; PARITY odd = the odd shots with
                                  the error model calibrated on the even ones, even = the reverse, as the authors ask
  dyn:CIRCUIT:PATCH:BASIS:CYCLES  10.5281/zenodo.14238907  (dynamic circuits)  CIRCUIT hexagonal, iswap, walking; the optimised error model
  ibm:PATCH:ROUNDS                10.5281/zenodo.23335425  (ibm_berlin)  PATCH memory_d3_q36, memory_d3_q85, memory_d5_q85, stability_d3
  g72:SAMPLE:PATCH:BASIS:CYCLES   10.5281/zenodo.13273331  (72 qubits, 2024, 35 samples in time)  SAMPLE 00 to 34, PATCH d5_at_q5_5 or one of five of d = 3;
                                  the error model optimised for correlated matching, as for dyn; read in ranges (g72_files.json, make_g72_list.py)

The error models of the third record are written without the split of the mechanisms with three and four detectors into edges.  Every
detector belongs to one kind of check (the position of its ancilla and the list of X checks are the ones of the authors' data.py), so a
mechanism is split by kind.  A part with more than two detectors of one kind is no edge: it is counted and left out.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import time
import zipfile
import zlib

import numpy as np

import proofgraph as PG

FILES = {"syc": ("6804040", "google_qec3v5_experiment_data.zip", "a7fd8b481c3087090093106382dc217d", 315490804),
         "dyn": ("14238907", "google_dynamic_circuits_d3_d5.zip", "3981b6f8ca8e093c705684ff7c9f6697", 2081742123),
         "ibm": ("23335425", "ibm_berlin.zip", "6db980a384f9bbcc9c928eeaa02b4833", 200197912)}
SYC = {"obs_flips_predicted_by_pymatching.01": "matching", "obs_flips_predicted_by_correlated_matching.01": "correlated",
       "obs_flips_predicted_by_belief_matching.01": "belief", "obs_flips_predicted_by_tensor_network_contraction.01": "tensor"}
DYN = {"correlated_matching_decoder_with_rl_optimized_prior": "corr_rl", "correlated_matching_decoder_with_si1000_prior": "corr_si",
       "harmony_decoder_with_rl_optimized_prior": "harmony_rl", "harmony_decoder_with_si1000_prior": "harmony_si"}
IBM = {"memory_d3_q36": (8, (0, 2, 5, 7)), "memory_d3_q85": (8, (0, 2, 5, 7)),
       "memory_d5_q85": (23, (0, 1, 3, 5, 8, 10, 13, 15, 18, 20, 22)), "stability_d3": (8, (0, 1, 3, 4, 6, 7))}


G72 = {"%s_decoder_with_%s" % (a, p): "%s_%s" % (b, q) for a, b in (("correlated_matching", "corr"), ("harmony", "harmony"), ("belief_matching", "belief"))
       for p, q in (("rl_optimized_prior", "rl"), ("prior_from_detector_correlations", "pij"), ("uninformative_prior", "un"))}


class Pieces(object):
    """the members of ONE experiment of an archive that is too large to fetch: one range that holds them all; sizes and CRC-32 as in the directory of the archive"""

    def __init__(self, spec):
        import device_pack as DV
        x = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "g72_files.json")))
        self.f, r = x["experiments"][spec], DV.Remote(x["url"])
        if r.size != x["size"]:
            raise SystemExit("the archive has another size than the list says: stop")
        self.a, b = min(v[4] for v in self.f.values()), max(v[4] + v[2] for v in self.f.values())
        self.x = r._range(self.a, min(b + 1024, r.size))

    def read(self, name):
        m, crc, c, u, lo = self.f[name]
        h = self.x[lo - self.a:]
        n, e = struct.unpack("<HH", h[26:30])
        if h[:4] != b"PK\x03\x04" or not h[30:30 + n].decode("utf-8").endswith("/" + name):
            raise SystemExit("%s is not where the list says: stop" % name)
        y = h[30 + n + e:30 + n + e + c]
        y = zlib.decompress(y, -15) if m == 8 else y
        if len(y) != u or zlib.crc32(y) != crc:
            raise SystemExit("%s does not have its checksum: stop" % name)
        return y


def url(rec):
    return "https://zenodo.org/api/records/%s/files/%s/content" % (FILES[rec][0], FILES[rec][1])


def local_zip(rec, log=print):
    """the whole archive, fetched once per run in pieces, checked against the md5 of the record"""
    folder = os.environ.get("LAW_ZIPS") or "/tmp/records"
    path = os.path.join(folder, FILES[rec][1])
    if os.path.exists(path + ".ok"):
        return path
    import device_pack as DV
    os.makedirs(folder, exist_ok=True)
    t0, r, size, step = time.time(), DV.Remote(url(rec)), FILES[rec][3], 64 << 20
    if r.size != size:
        raise SystemExit("%s has another size than the record says: stop" % FILES[rec][1])
    h = hashlib.md5()
    with open(path, "wb") as fh:
        for a in range(0, size, step):
            x = r._range(a, min(size, a + step))
            h.update(x)
            fh.write(x)
    if h.hexdigest() != FILES[rec][2]:
        raise SystemExit("%s does not have the md5 of the record: stop" % FILES[rec][1])
    open(path + ".ok", "w").write(FILES[rec][2])
    log("%s: %.0f MB fetched and checked in %.0f s" % (FILES[rec][1], size / 1e6, time.time() - t0))
    return path


def archive(rec):
    """the archive: the local copy, or (LAW_REMOTE=1, small trials) the members one by one through range requests"""
    if os.environ.get("LAW_REMOTE") == "1":
        import device_pack as DV
        return zipfile.ZipFile(DV.Remote(url(rec)))
    return zipfile.ZipFile(local_zip(rec))


def flat(text):
    import stim
    out = []
    for line in str(stim.DetectorErrorModel(text).flattened()).splitlines():
        if line.strip().startswith(("error", "detector", "logical_observable")):
            out.append(line)
    return "\n".join(out)


def capped(text, top=0.49):
    """(model with no mechanism above top, how many were): the optimised models of the fourth record hold some at exactly one half (a place that carries
    no information); a check needs weights above zero"""
    out, n = [], 0
    for line in text.splitlines():
        m = re.match(r"error\(([^)]*)\)(.*)", line)
        if m and float(m.group(1)) > top:
            line, n = "error(%r)%s" % (top, m.group(2)), n + 1
        out.append(line)
    return "\n".join(out), n


def split_by_kind(text, kind):
    """(model with the mechanisms split by the kind of check, counts); the observable goes with the kind that carries it"""
    _nd, errs, _c = PG.parse_dem(text)
    carry = {int(kind[ds[0]]) for _p, pieces in errs for ds, ob in pieces if ob and len(ds) and len(set(int(kind[k]) for k in ds)) == 1}
    if len(carry) != 1:
        raise SystemExit("the observable goes with %d kinds of checks: stop" % len(carry))
    carry, out, n = carry.pop(), [], {"mechanisms": 0, "split": 0, "left_out": 0, "left_out_probability": 0.0, "kept_probability": 0.0}
    for p, pieces in errs:
        if len(pieces) != 1:
            raise SystemExit("this model is split already: stop")
        ds, ob = pieces[0]
        n["mechanisms"] += 1
        parts = [tuple(k for k in ds if kind[k] == q) for q in (carry, 1 - carry)]
        if any(len(x) > 2 for x in parts) or (ob and not parts[0]):
            n["left_out"] += 1
            n["left_out_probability"] += p
            continue
        n["kept_probability"] += p
        n["split"] += int(bool(parts[0]) and bool(parts[1]))
        s = [" ".join("D%d" % k for k in x) + (" L0" if ob and i == 0 else "") for i, x in enumerate(parts) if x]
        out.append("error(%r) %s" % (p, " ^ ".join(s)))
    return "\n".join(out), n


def bits(raw, n):
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8).reshape(-1, (n + 7) // 8), axis=1, bitorder="little")[:, :n]


def lines01(raw):
    x = np.frombuffer(raw.replace(b"\r", b""), dtype=np.uint8)
    if len(x) % 2 or (x[1::2] != 10).any() or not np.isin(x[::2], (48, 49)).all():
        raise SystemExit("not one 0 or 1 per line: stop")
    return (x[::2] - 48).astype(np.uint8)


def merged(text):
    """the same model, with the two edges that have the same ends but different effect on the observable made one (the likelier); counted"""
    _nd, errs, _c = PG.parse_dem(text)
    seen = {}
    for p, pieces in errs:
        for ds, ob in pieces:
            a = seen.setdefault(ds, [0.0, 0.0])
            a[ob] = a[ob] * (1 - p) + p * (1 - a[ob])
    return {ds: a for ds, a in seen.items() if a[0] > 0 and a[1] > 0}


class Record(object):
    """One experiment in the clothes that conditional.py expects: dets, obs, theirs, priors, g, d, T, basis, name, sha, extra."""

    def __init__(self, spec, log=print, shots=None):
        import stim
        self.name, part = spec, spec.split(":")
        rec, self.extra, self.note = part[0], {}, {}
        z, h = Pieces(spec.split(":", 1)[1]) if rec == "g72" else archive(rec), hashlib.sha256()

        def member(n):
            x = z.read(n)
            h.update(n.encode() + hashlib.sha256(x).digest())
            return x
        if rec == "syc":
            _r, patch, basis, T, par = part
            d, row, col = patch[1:].split("_")
            base = "surface_code_b%s_d%s_r%02d_center_%s_%s/" % (basis, d, int(T), row, col)
            if base + "properties.yml" not in z.namelist():
                base = "surface_code_b%s_d%s_r%d_center_%s_%s/" % (basis, d, int(T), row, col)
            prop = dict(x.split(": ") for x in member(base + "properties.yml").decode().split("\n") if ": " in x)
            nd, pick = int(prop["circuit_detectors"]), slice(1 if par == "odd" else 0, None, 2)
            self.d, self.T, self.basis = int(d), int(T), basis
            self.dets = bits(member(base + "detection_events.b8"), nd)[pick]
            self.obs = lines01(member(base + "obs_flips_actual.01"))[pick]
            self.theirs = {v: lines01(member(base + k))[pick] for k, v in SYC.items()}
            text = flat(member(base + ("pij_from_even_for_odd.dem" if par == "odd" else "pij_from_odd_for_even.dem")).decode())
            self.priors = {"rl": text, "circuit": flat(member(base + "circuit_detector_error_model.dem").decode())}
            self.extra["shot"] = np.arange(int(prop["shots"]))[pick]
            circ = member(base + "circuit_ideal.stim").decode()             # where every detector sits, for a network that expects the standard drawing
            import device_pack as DV
            self.place = DV.places(circ).astype(np.int64)
            at = {m.group(2): tuple(float(v) for v in m.group(1).split(",")) for m in re.finditer(r"^QUBIT_COORDS\(([^)]*)\) (\d+)", circ, re.M)}
            last = re.findall(r"^\s*M ([\d ]+)$", circ, re.M)[-1].split()      # the last measurement is the one of the data qubits
            self.meta = {"data_qubit_coords": sorted(at[k] for k in last)}
            if len(self.place) != nd or len(self.meta["data_qubit_coords"]) != self.d ** 2:
                raise SystemExit("the places of %s do not fit together: stop" % spec)
        elif rec == "dyn":
            _r, circ, patch, basis, T = part
            base = "google_dynamic_circuits_d3_d5/%s/%s/%s/r%02d/" % (circ, patch, basis, int(T))
            nd = stim.Circuit(member(base + "circuit_ideal.stim").decode()).num_detectors
            self.d, self.T, self.basis = int(patch[1]), int(T), basis
            self.dets = bits(member(base + "detection_events.b8"), nd)
            self.obs = np.frombuffer(member(base + "obs_flips_actual.b8"), dtype=np.uint8) & 1
            self.theirs = {v: np.frombuffer(member(base + "decoding_results/%s/obs_flips_predicted.b8" % k), dtype=np.uint8) & 1 for k, v in DYN.items()}
            self.priors = {"rl": flat(member(base + "decoding_results/correlated_matching_decoder_with_rl_optimized_prior/error_model.dem").decode())}
        elif rec == "g72":
            _r, _s, patch, basis, T = part
            nd = stim.Circuit(member("circuit_ideal.stim").decode()).num_detectors
            self.d, self.T, self.basis = int(patch[1]), int(T), basis
            self.dets = bits(member("detection_events.b8"), nd)
            self.obs = np.frombuffer(member("obs_flips_actual.b8"), dtype=np.uint8) & 1
            self.theirs = {v: np.frombuffer(member("decoding_results/%s/obs_flips_predicted.b8" % k), dtype=np.uint8) & 1 for k, v in G72.items()}
            text, self.note["mechanisms_capped_at_0.49"] = capped(flat(member("decoding_results/correlated_matching_decoder_with_rl_optimized_prior/error_model.dem").decode()))
            self.priors = {"rl": text}
        else:
            _r, patch, T = part
            na, xs = IBM[patch]
            base = "ibm_berlin/%s/T%s/" % (patch, T)
            zs = [i for i in range(na) if i not in xs]
            t = int(T.split("_")[0])
            kind = np.array([0] * len(zs) + [1 if i in xs else 0 for _ in range(t - 1) for i in range(na)] + [0] * len(zs))
            nd = len(kind)
            self.d, self.T, self.basis = int(patch.split("_d")[1][0]), t, "Z"
            self.dets = bits(member(base + "detection_events.b8"), nd)
            self.obs = np.frombuffer(member(base + "logical_flips.b8"), dtype=np.uint8) & 1
            raw = flat(member(base + "error_model.dem").decode())
            text, self.note["split"] = split_by_kind(raw, kind)
            self.priors, self.theirs = {"rl": text}, {}
            import pymatching                                              # the authors' own baseline: the model as it is written
            m = pymatching.Matching.from_detector_error_model(stim.DetectorErrorModel(raw))
            k = m.num_detectors
            self.theirs["their_matching"] = np.asarray(m.decode_batch(np.ascontiguousarray(self.dets[:, :k].astype(np.uint8))), dtype=np.uint8)[:, 0]
            self.extra["nontrivial"] = self.dets.any(axis=1)
        self.sha = h.hexdigest()
        two = merged(self.priors["rl"])
        self.note["edges_with_both_effects"] = len(two)
        if two:
            raise SystemExit("%s: %d edges appear with and without the observable: stop" % (spec, len(two)))
        n = len(self.obs)
        if len(self.dets) != n or any(len(v) != n for v in self.theirs.values()):
            raise SystemExit("the pieces of %s do not fit together: stop" % spec)
        if shots is not None and shots < n:
            self.dets, self.obs = self.dets[:shots], self.obs[:shots]
            self.theirs = {k: v[:shots] for k, v in self.theirs.items()}
            self.extra = {k: v[:shots] for k, v in self.extra.items()}
        self.g = PG.Graph.from_dem(self.priors["rl"])
        f = self.g.faults
        log("%s: d=%d T=%d basis %s: %d shots, %d detectors, %.2f events per shot; graph of the observable: %d checks, %d edges, distance %d; mechanisms %r %r"
            % (spec, self.d, self.T, self.basis, len(self.obs), nd, float(self.dets.sum(axis=1).mean()), self.g.n, self.g.m, self.g.d, f, self.note))
        if f["not_one_edge_with_its_observable"] or f["two_edges_or_more"] or (self.g.d != self.d and "stability" not in spec):
            raise SystemExit("%s: the graph does not have the promised distance (%d), or a mechanism is not one edge: stop" % (spec, self.g.d))

    def onto_standard(self, log=print):
        """only the first record has the drawing of the standard experiment"""
        import device_proof as DP
        if not hasattr(self, "place"):
            raise SystemExit("this record does not have the drawing of the standard experiment: stop")
        return DP.Experiment.onto_standard(self, log)

    def standard(self, dets):
        import device_proof as DP
        return DP._standard(self, dets)
