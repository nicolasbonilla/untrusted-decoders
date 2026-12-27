#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
common.py -- the names that the other programs share; the weight files are looked up by name under LAW_WEIGHTS_DIR (or under data/).
"""
from __future__ import annotations

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = HERE
if SRC not in sys.path:
    sys.path.insert(0, SRC)

NAMES = {"fast": "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors",
         "accurate": "ising_decoder_surface_code_1_accurate_r13_v1.0.86_fp16.safetensors"}
# checkpoints of OTHER groups stored in NVIDIA's format: read as data by st_reader.py, never executed.
# name -> (file name among the inputs, SHA-256 of the file as its authors published it)
EXTERNAL = {"qadapt-fast": ("qadapt_ising_fast_t0_e100.safetensors",
                            "af5e13e389358d4aa19afa92f6d1ff368e8f64e8497f23c51ddeed9d367f724a"),
            # the same group's second released checkpoint of the Fast architecture (their v2, 'Ising-Fast-T0-best')
            "qadapt-fast-best": ("qadapt_ising_fast_t0_best.safetensors",
                                 "fb24c861111cdd78f935f0c00ba2dc640347afa453cdb1cab9c1461d62125534")}


def _find(name):
    for root in (os.environ.get("LAW_WEIGHTS_DIR"), "data"):
        if not root or not os.path.isdir(root):
            continue
        for folder, _dirs, files in os.walk(root):
            if name in files:
                return os.path.join(folder, name)
    return None


WEIGHTS = {k: _find(v) for k, v in NAMES.items()}

import numpy as np  # noqa: E402

import circuit as C  # noqa: E402
import encode as E  # noqa: E402
import model as M  # noqa: E402
import pipeline as P  # noqa: E402


class World(object):
    """One memory experiment (d, T, basis, p): circuit, mechanisms, matcher, detector layout."""

    def __init__(self, d, basis, p, T=None, with_matcher=True):
        t0 = time.time()
        self.d, self.T, self.basis, self.p = int(d), int(T if T is not None else d), str(basis).upper(), float(p)
        self.circuit = C.build_circuit(self.d, self.T, self.basis, p=self.p)
        self.mechs = C.mechanisms_from_dem(C.dem_plain(self.circuit))
        self.layout = C.detector_layout(self.d, self.T, self.basis)
        self.matcher, self.dem = (P.build_matcher(self.circuit) if with_matcher else (None, None))
        self.seconds = time.time() - t0

    def symptom(self, members):
        dets = np.zeros(self.mechs.num_detectors, dtype=np.uint8)
        obs = 0
        for i in members:
            for k in self.mechs.dets[i]:
                dets[k] ^= 1
            if self.mechs.obs[i]:
                obs ^= 1
        return dets, obs


def weight_path(name):
    """'fast' and 'accurate' are NVIDIA's released files; any other name is the label of one of our own fine-tuned
    checkpoints of the Fast architecture, stored as <label>__ema_fp16.safetensors among the inputs."""
    if name in NAMES:
        return WEIGHTS.get(name)
    if name in EXTERNAL:
        return _find(EXTERNAL[name][0])
    return _find("%s__ema_fp16.safetensors" % name)


def load_net(name):
    path = weight_path(name)
    if not path:
        raise SystemExit("weight file of the %s model not found among the inputs" % name)
    if name in NAMES:
        return M.load_net(path)
    if name in EXTERNAL:
        # another group's checkpoint of a released architecture: the file must be the published one (SHA-256) and must
        # have the shape of the release named by its own metadata (model_id); its numbers need not be fp16 numbers
        return M.load_net(path, expect_sha256=EXTERNAL[name][1])
    # our own checkpoints carry no model_id in the metadata: same checks, done here against the Fast shape
    net = M.load_net(path, require_release_shape=False)
    n_layers, n_params = M.EXPECTED["1"]
    if len(net.layers) != n_layers or net.n_params != n_params:
        raise SystemExit("%s: %d convolutions and %d parameters, the Fast shape has %d and %d"
                         % (name, len(net.layers), net.n_params, n_layers, n_params))
    if not net.is_fp16_exact():
        raise SystemExit("%s: some value is not an fp16 number" % name)
    return net
