#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
probe.py -- fault sets on the diagonal logical path of basis X (first cycle), evaluated with the audit's public
programs (encode -> forward in double precision -> threshold -> postprocess -> PyMatching).

Geometry (read from encode.py and circuit.py of the deposit, and checked below against the stored d = 21 path):
  * X-stabiliser detectors of round 1 at grid cells (k, k), k = 0..d-2, are the path's detectors D_0..D_{d-2};
  * path edge n (n = 0..d-1) is the mechanism whose symptom is {D_{n-1}, D_n} (one detector at the two ends;
    edge 0 also flips the observable).  In the simplified picture it is a Z error on data qubit (n, n) in round 1.

String left on the path.  The pre-decoder's Z corrections are edges of the space-time graph of the X checks.  An
anti-diagonal cut through data qubit (n, n) is crossed only by Z corrections on data qubits (i, j) with i + j = 2n
(any round); corrections on qubits with i + j odd join two checks on the same side, and measurement corrections are
time-like.  So we define

    g_n = parity of the Z corrections on the anti-diagonal i + j = 2n, all rounds        (what crosses cut n)
    R_n = F_n xor g_n                                                                    (string left on edge n)

This LOCAL definition is meant for the bulk of the path.  The EXACT string, valid everywhere including the two
corners (where the pre-decoder may use another boundary qubit with the same symptom), is the integrated one:

    Rint_0 = obs(F) xor pre_L,      Rint_{k+1} = Rint_k xor residual(D_k)

which, when every residual detection event lies on the path's detectors, is the only subset of the path with the
residual as its boundary and the observable of (faults + corrections).  The audit's lemma then says: the pipeline is
wrong exactly when w(Rint) > w(P) / 2 in the matcher's graph.  The lemma is CHECKED against the real pipeline on every
evaluated set, and the local definition against the integrated one (field local_equals_exact); nothing is assumed.
"""
from __future__ import annotations

import time

import numpy as np

import common as K
from common import C, E, M, P

import exact_matching as EM
import s5a_radius as S5


class Diag(object):
    def __init__(self, d, p=0.006, T=None, with_matcher=True, check_min_path=False, rnd=1, basis="X"):
        self.basis = str(basis).upper()
        self.w = K.World(d, self.basis, p, T=T, with_matcher=with_matcher)
        self.rnd = int(rnd)                                             # round of the path's detectors (1 = first cycle)
        self.d, self.T, self.p = self.w.d, self.w.T, self.w.p
        lay = self.w.layout
        d = self.d
        if self.basis == "X":                                           # X checks on the main diagonal
            kind, cells = 0, [(2 * k + 2, 2 * k + 2) for k in range(d - 1)]
        else:                                                           # basis Z: the Z checks next to the diagonal,
            kind, cells = 1, [(4, 2)] + [(2 * k, 2 * k + 2) for k in range(1, d - 1)]   # with one step aside at the corner
        sel = {}
        for k in np.flatnonzero((lay["kind"] == kind) & (lay["round"] == self.rnd) & (~lay["readout"])):
            sel[(int(lay["x"][k]), int(lay["y"][k]))] = int(k)
        if any(c not in sel for c in cells):
            raise AssertionError("path detectors of basis %s not all found in round %d" % (self.basis, self.rnd))
        self.D = [sel[c] for c in cells]                                # detector index of path position k
        keys = {}
        for i in range(self.w.mechs.n):
            keys[self.w.mechs.key(i)] = i
        ends = []
        for D_end in (self.D[0], self.D[d - 2]):                        # the boundary fault at each end, with its observable
            have = [o for o in ((0,), ()) if ((D_end,), o) in keys]
            ends.append(have)
        if self.basis == "X":
            first, last = (0,), ()
        else:
            cand = [(a, b) for a in ends[0] for b in ends[1] if (len(a) + len(b)) == 1]
            if len(cand) != 1:
                raise AssertionError("the end faults of the path are not determined: %r" % (ends,))
            first, last = cand[0]
        mech = [keys[((self.D[0],), first)]]
        for n in range(1, d - 1):
            mech.append(keys[(tuple(sorted((self.D[n - 1], self.D[n]))), ())])
        mech.append(keys[((self.D[d - 2],), last)])
        self.mech = mech                                                # mechanism index of path edge n
        self.mech_obs = [int(bool(self.w.mechs.obs[i])) for i in mech]  # observable flipped by each path edge
        if sum(self.mech_obs) % 2 != 1:
            raise AssertionError("the path does not flip the observable an odd number of times")
        self.Dset = set(self.D)
        self.edge_w = None
        self.min_path = None
        if with_matcher:
            g = EM.MatchingGraph.from_matcher(self.w.matcher, num_detectors=self.w.mechs.num_detectors)
            km = g.key_map()
            ew = [g.w[km[(self.D[0], -1)]]]
            par = [g.par[km[(self.D[0], -1)]]]
            for n in range(1, d - 1):
                e = km[(min(self.D[n - 1], self.D[n]), max(self.D[n - 1], self.D[n]))]
                ew.append(g.w[e])
                par.append(g.par[e])
            e = km[(self.D[d - 2], -1)]
            ew.append(g.w[e])
            par.append(g.par[e])
            self.edge_w = np.array(ew, dtype=np.float64)
            self.edge_par = par
            self.graph = g
            if check_min_path:
                t0 = time.time()
                info = S5.logical_w_min(g)
                mine = float(self.edge_w.sum())
                on_diag = all((u in self.Dset) and (v == -1 or v in self.Dset) for u, v, _w in info["boundary_path"])
                self.min_path = {"w_min": info["w_min"], "boundary_path_weight": info["boundary_path_weight"],
                                 "attained_by": info["attained_by"], "edges": info["boundary_path_edges"],
                                 "diagonal_weight": mine, "diagonal_minus_w_min": mine - info["w_min"],
                                 "lightest_path_is_the_diagonal": bool(on_diag),
                                 "interior_loops_all_even": info["interior_loops_all_even"],
                                 "seconds": time.time() - t0}

    # ------------------------------------------------------------------
    def events(self, sets):
        N = len(sets)
        dets = np.zeros((N, self.w.mechs.num_detectors), dtype=np.uint8)
        obs = np.zeros(N, dtype=np.uint8)
        for r, F in enumerate(sets):
            dd, oo = self.w.symptom([self.mech[int(n)] for n in F])
            dets[r], obs[r] = dd, oo
        return dets, obs

    def run(self, net, sets, batch=None, matcher=True, t_keep=None):
        """Evaluate every set (list of path positions).  Returns a list of dicts, one per set."""
        d, T = self.d, self.T
        dets, obs = self.events(sets)
        N = len(sets)
        if batch is None:
            batch = M.auto_batch(T, d, 128)
        diag = np.arange(d)
        lay = self.w.layout
        out = []
        keep_res = np.zeros_like(dets)
        keep_pre = np.zeros(N, dtype=np.uint8)
        for s in range(0, N, batch):
            e = min(N, s + batch)
            x = E.encode(dets[s:e], d, T, self.basis)
            lg = (getattr(self, "forward", None) or M.forward)(net, x)   # a faster pass may be plugged in
            dec = P.threshold(lg)
            pre_L, res = P.postprocess(dets[s:e], dec, d, T, self.basis)
            keep_res[s:e], keep_pre[s:e] = res, pre_L
            cor = E.corrections_from_decisions(dec, d)
            pm = P.pm_decode(self.w.matcher, res) if (matcher and self.w.matcher is not None) else None
            for r in range(e - s):
                F = np.zeros(d, dtype=np.uint8)
                F[list(sets[s + r])] = 1
                zc = cor["z_corr"][r].reshape(T, d, d)
                A = (zc.sum(axis=0) & 1).astype(np.uint8)
                g = np.array([int(np.fliplr(A).trace(offset=d - 1 - 2 * n)) & 1 for n in range(d)], dtype=np.uint8)
                R = F ^ g                                           # local definition: basis X only (kept for the record)
                rdet = np.flatnonzero(res[r])
                off = [int(k) for k in rdet if int(k) not in self.Dset]
                res_path = res[r][self.D]
                # exact string: the only subset of the path with the residual as boundary and the right observable
                pref = np.zeros(d, dtype=np.uint8)
                for k in range(d - 1):
                    pref[k + 1] = pref[k] ^ res_path[k]
                want = int(obs[s + r]) ^ int(pre_L[r])
                x0 = (want ^ (int(np.dot(pref, self.mech_obs)) & 1)) & 1
                Rint = pref ^ np.uint8(x0)
                rec = {
                    "F": [int(n) for n in sets[s + r]],
                    "R": [int(n) for n in np.flatnonzero(Rint)],
                    "R_local": [int(n) for n in np.flatnonzero(R)],
                    "local_equals_exact": bool(np.array_equal(R, Rint)) if self.basis == "X" else None,
                    "res_path": [int(v) for v in res_path],
                    "c_path": [int(v) for v in zc[self.rnd][diag, diag]],
                    "c_exact": [int(v) for v in (F ^ Rint)],             # edge taken off the string: F xor exact string
                    "g": [int(n) for n in np.flatnonzero(g)],
                    "n_z": int(zc.sum()), "n_z_path_round1": int(zc[self.rnd][diag, diag].sum()),
                    "z_rounds": sorted(set(int(t) for t in np.nonzero(zc)[0])),
                    "n_x": int(cor["x_corr"][r].sum()), "n_sx": int(cor["sx"][r].sum()), "n_sz": int(cor["sz"][r].sum()),
                    "z_not_on_path": [(int(t), int(i), int(j)) for t, i, j in zip(*np.nonzero(zc))
                                      if not (t == self.rnd and i == j)][:40],
                    "residual_events": int(len(rdet)), "residual_off_path": len(off),
                    "off_path": [(int(lay["kind"][k]), int(lay["round"][k]), int(lay["x"][k]), int(lay["y"][k]))
                                 for k in off[:12]],
                    "path_only": bool(len(off) == 0),
                    "obs": int(obs[s + r]), "pre_L": int(pre_L[r]),
                    "margin": float(np.abs(lg[r]).min()),
                }
                if self.edge_w is not None:
                    wR = float((self.edge_w * Rint).sum())
                    wP = float(self.edge_w.sum())
                    rec["wR"], rec["half_wP"] = wR, 0.5 * wP
                    rec["lemma_wrong"] = bool(wR > 0.5 * wP) if rec["path_only"] else None
                if pm is not None:
                    rec["final"] = int(pre_L[r]) ^ int(pm[r])
                    rec["wrong"] = bool(rec["final"] != int(obs[s + r]))
                out.append(rec)
        self.last = {"dets": dets, "obs": obs, "residual": keep_res, "pre_L": keep_pre}   # for the exact-weight proof
        return out


def show(rec, d):
    f = set(rec["F"])
    r = set(rec["R"])
    line_f = "".join("#" if n in f else "." for n in range(d))
    line_r = "".join("=" if n in r else "." for n in range(d))
    return line_f + "  ->  " + line_r
