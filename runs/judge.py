#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
judge.py -- a small network that is asked only when both checks are in doubt, and that learns only from such runs, drawn from the list of the proof at the error rate at which it will work.

Behind the two checks (inner.py: a wide margin for the difference D of the weights on the graph of the bit, a narrow one, g, for the difference J of the joint weights) a decoder is asked only about
runs with |J| <= g.  At low noise they are too rare to be collected: at d = 9 and p = 0.1 % one run in 200,000.  exact_draw.py draws them.  Here they are the lessons of a network, and other drawn
runs its test.

What the network sees of a run: the faults of the lightest explanation with either answer and those of the lightest explanation of the other kind of events, one token for every fault, with its
place, its kind, its weight and its weight after what the other kind says; the differences J, D and T; the answer of matching with correlations.  It gives the logarithm of the odds that the answer
that J does not favour is right, as a correction of -|J|: before the first lesson its answer is the sign of J.

Three ways to get lessons, everything else equal:
   drawn     open runs drawn at the error rate of the test
   ordinary  all runs of the circuit at a higher error rate, as networks are usually trained
   open      ordinary runs at the higher error rate, but only those that the inner check leaves open

Drawn lessons come from two margins of the outer check: all runs with D <= near, and from the wider one those with D > near; a run counts in the loss with the probability it stands for.

Job task, kind "judge": tag, code "ours", d, T, basis, p (test and "drawn"), high (error rate of the ordinary runs), g (margin of the lessons), near, wide, arms, updates, batch, limit_s,
tests [[p, seconds], ...], margins of the tests, workers, seed, dim, layers.
Output <tag>_judge.json: the training of every arm; <tag>_net_<arm>.npz: the weights; <tag>_two_<k>.npz: for the runs of the tests D, J, T and who was wrong (processors/two_read.py).

    python judge.py look '{"code": "ours", ...}' [drawn|ordinary|open]        some runs as the network sees them
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import drawn_decoders as DD                                                          # noqa: E402
import exact_draw as ED                                                              # noqa: E402
import inner as IN                                                                   # noqa: E402

LONG = int(os.environ.get("LAW_LONG", 48))                                           # tokens of a run; longer runs are answered by the sign of J
NONE = 65535


def odd2(p, q):
    return p + q - 2 * p * q


class Sight(object):
    """what the network sees of a run"""

    def __init__(self, model, pt):
        import pymatching
        g = model.graph
        self.M, self.m, self.nd = model, model.m, model.circuit.num_detectors
        self.bit = np.asarray(g.detectors)
        self.other = np.array(sorted({a for rest in g.rest for piece in rest for a in piece}))                # detectors of the other kind that a fault can reach
        node = {int(a): i for i, a in enumerate(self.other)}
        edges, joint = {}, {}
        for (p, _pieces), e, rest in zip(g.mechanisms, g.of_mechanism, g.rest):
            for piece in rest:
                k = edges.setdefault(tuple(sorted(piece)), len(edges))
                joint[k, -1] = odd2(joint.get((k, -1), 0.0), p)
                if e >= 0:
                    joint[k, e] = odd2(joint.get((k, e), 0.0), p)
        self.mo = len(edges)
        self.po = np.array([joint[k, -1] for k in range(self.mo)])
        self.wo = np.log((1 - self.po) / self.po)
        N = pymatching.Matching()
        rng = np.random.default_rng(20261226)
        for key, k in edges.items():
            x = float(self.wo[k] + 1e-4 * rng.random())
            if len(key) == 2:
                N.add_edge(node[key[0]], node[key[1]], weight=x, fault_ids=k)
            else:
                N.add_boundary_edge(node[key[0]], weight=x, fault_ids=k)
        self.N, self.nodes = N, len(self.other)
        # what a fault of the other kind says about the edges of the bit: the weight given that it happened
        q = sorted((k, e, joint[k, e] / joint[k, -1]) for k, e in joint if e >= 0)
        self.ck, self.ce = np.array([a for a, _b, _c in q]), np.array([b for _a, b, _c in q])
        c = np.array([z for _a, _b, z in q])
        self.cw = np.log((1 - c) / c).astype(np.float32)
        self.lo, self.hi = np.searchsorted(self.ck, np.arange(self.mo)), np.searchsorted(self.ck, np.arange(self.mo), side="right")
        self.corr, self.inner = pymatching.Matching.from_detector_error_model(model.circuit.detector_error_model(decompose_errors=True), enable_correlations=True), IN.Inner(model)
        # places: twice the middle of every edge, and its kind
        if pt["code"] == "ours":                                                      # this circuit carries no coordinates
            import circuit as C
            L = C.detector_layout(pt["d"], pt["T"], pt["basis"])
            at = np.stack([L["x"] / 2, L["y"] / 2, L["round"]], axis=1)
        else:
            xy = model.circuit.get_detector_coordinates()
            at = np.array([[float(z) for z in xy[i]][:3] for i in range(self.nd)])
        kinds, rows = {}, []
        for e in range(self.m):
            a, b = int(model.u[e]), int(model.v[e])
            A = at[self.bit[a]]
            if b < model.n:
                B = at[self.bit[b]]
                s = np.sign(B - A)
                s = s if tuple(s) > (0, 0, 0) else -s
                rows.append((0, *s, *(A + B)))
            else:
                rows.append((1, b - model.n, 0, 0, *(2 * A)))
        for key in edges:
            A, B = at[key[0]], at[key[-1]]
            if len(key) == 2:
                s = np.sign(B - A)
                s = s if tuple(s) > (0, 0, 0) else -s
                rows.append((2, *s, *(A + B)))
            else:
                rows.append((3, 0, 0, 0, *(2 * A)))
        self.kind = np.array([kinds.setdefault(tuple(r[:4]), len(kinds)) for r in rows])
        place = np.array([r[4:] for r in rows])
        self.place = np.round(place - place.min(axis=0)).astype(np.int64)
        self.kinds, self.size = len(kinds), (self.place.max(axis=0) + 1).tolist()
        self.weight = np.concatenate([model.w, self.wo]).astype(np.float32)

    def look(self, dets, obs, g=None, T=None):
        """tokens of the runs with |J| <= g; y: 1 if the answer that J does not favour is right"""
        M = self.M
        if len(dets) == 0:
            return None
        T = self.inner.weights(dets) if T is None else T
        S = np.zeros((len(dets), M.n + 1), dtype=np.uint8)
        S[:, :-1] = dets[:, self.bit]
        A = M.match[0].decode_batch(S)
        S[:, -1] = 1
        B = M.match[0].decode_batch(S)
        S[:, -1] = 0
        d = B.astype(np.float64) @ M.w - A.astype(np.float64) @ M.w                   # > 0: no fault, or an even number, at side 1 is the lighter answer
        t = T[:, 1] - T[:, 0]
        J = (t + d) / 2
        parity = (M.graph.parity[None, :] * S[:, :-1]).sum(axis=1) & 1                # the value of the bit if the number of faults at side 1 is even
        swap = J < 0
        ans = (parity ^ swap).astype(np.uint8)                                        # the answer that J favours
        sign = np.where(swap, -1.0, 1.0)
        c = np.asarray(self.corr.decode_batch(dets, enable_correlations=True), dtype=np.uint8)[:, 0] ^ ans
        y = (obs ^ ans).astype(np.uint8)
        every = {"J": np.where(y == 1, -1.0, 1.0) * np.abs(J), "D": np.where(y == 1, -1.0, 1.0) * sign * d, "T": np.where(y == 1, -1.0, 1.0) * sign * t, "corr": c, "y": y}
        k = np.arange(len(dets)) if g is None else np.flatnonzero(np.abs(J) <= g)
        n, dets, A, B, swap = len(k), np.ascontiguousarray(dets[k]), A[k], B[k], swap[k]
        light, heavy = np.where(swap[:, None], B, A), np.where(swap[:, None], A, B)
        out = {"at": k, "gap": np.stack([np.abs(J), sign * d, sign * t], axis=1)[k].astype(np.float32), "corr": c[k], "y": y[k], "every": every}
        if n == 0:
            return out
        O = np.zeros((n, self.nodes), dtype=np.uint8)
        O[:] = dets[:, self.other]
        X = self.N.decode_batch(O)
        r, k = np.nonzero(X)
        i, j = ED.spread((self.hi - self.lo)[k])
        new = np.repeat(M.w[None, :].astype(np.float32), n, axis=0)
        np.minimum.at(new, (r[i], self.ce[self.lo[k][i] + j]), self.cw[self.lo[k][i] + j])
        ra, ea = np.nonzero(light | heavy)
        role = np.where(light[ra, ea] & heavy[ra, ea], 2, np.where(light[ra, ea], 0, 1))
        R, E, Q, W = np.concatenate([ra, r]), np.concatenate([ea, k + self.m]), np.concatenate([role, np.full(len(r), 3)]), np.concatenate([new[ra, ea], self.wo[k].astype(np.float32)])
        o = np.lexsort((E, Q, R))
        R, E, Q, W = R[o], E[o], Q[o], W[o]
        cnt = np.bincount(R, minlength=n)
        pos = np.arange(len(R)) - (np.cumsum(cnt) - cnt)[R]
        ok = pos < LONG
        tok, rol, wei = np.full((n, LONG), NONE, dtype=np.uint16), np.zeros((n, LONG), dtype=np.uint8), np.zeros((n, LONG), dtype=np.float16)
        tok[R[ok], pos[ok]], rol[R[ok], pos[ok]], wei[R[ok], pos[ok]] = E[ok], Q[ok], W[ok]
        out.update({"tok": tok, "role": rol, "new": wei, "cut": cnt > LONG})
        return out


_K = {}


def _lessons(a):
    """a worker: some runs as the network sees them.  kind: "drawn" (margin G, only runs with D > above), "ordinary", "open"; g: only runs with |J| <= g"""
    kind, pt, G, above, g, seed, size = a
    key = json.dumps([kind, pt, G], sort_keys=True)
    if key not in _K:
        if len(_K) > 1:
            _K.clear()
        M = ED.Exact(pt)
        _K[key] = [M, Sight(M, pt), ED.Draw(M, G, seed, tuple(pt.get("tilts", (0.36, 0.40)))) if kind == "drawn" else M.circuit, DD.Whole(M) if kind == "drawn" else None]
    M, V, A, W = _K[key]
    if kind == "drawn":
        A.rng, A.pairs, A.runs, A.kept = np.random.default_rng(seed), 0, 0, 0
        fr, fe, D, S = A.some(size)
        n = len(D)
        out = {"pairs": A.pairs, "scale": A.walks.scale, "kept": n}
        if n == 0:
            return out
        r, i = W.complete(fr, fe, n, A.rng)
        dets, obs = W.events(r, i, n)
        if above is not None:
            q = np.flatnonzero(D > above + 1e-6)
            dets, obs, D = np.ascontiguousarray(dets[q]), obs[q], D[q]
        q = V.look(dets, obs, g)
        if q is not None:
            if np.abs(q["every"]["D"] - D).max(initial=0) > 1e-3:
                raise SystemExit("the difference of the weights is not that of the draw: stop")
            out.update(q)
        return out
    s = A.compile_detector_sampler(seed=seed)
    dets, obs = s.sample(size, separate_observables=True)
    dets, obs = np.ascontiguousarray(np.asarray(dets, dtype=np.uint8)), np.asarray(obs, dtype=np.uint8)[:, 0]
    q = V.look(dets, obs, g if kind == "open" else None)
    q.update({"pairs": size, "scale": 1.0, "kept": size})
    return q


def network(V, dim, heads, layers, wide):
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.kind = nn.Embedding(V.kinds, dim)
            self.at = nn.ModuleList([nn.Embedding(s, dim) for s in V.size])
            self.role = nn.Embedding(4, dim)
            self.num = nn.Linear(3, dim)
            self.all = nn.Sequential(nn.Linear(5, dim), nn.GELU(), nn.Linear(dim, dim))
            self.body = nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, heads, wide, dropout=0.0, activation="gelu", batch_first=True, norm_first=True), layers, enable_nested_tensor=False)
            self.norm, self.head = nn.LayerNorm(dim), nn.Linear(dim, 1)
            nn.init.zeros_(self.head.weight), nn.init.zeros_(self.head.bias)
            for e in (self.kind, self.role, *self.at):
                nn.init.normal_(e.weight, std=0.02 * math.sqrt(dim) / 2)
            self.line = nn.Parameter(torch.tensor(1.0))                                                # the odds from J alone
            self.register_buffer("k", torch.tensor(np.append(V.kind, 0)))
            self.register_buffer("xyz", torch.tensor(np.concatenate([V.place, np.zeros((1, 3), dtype=np.int64)])))

        def forward(self, tok, role, new, gap, corr, weight):
            """gap: |J|, and D and T with the sign of J; weight: the weights of the edges at the error rate of the runs, one more at the end for `no token`"""
            pad = tok == len(self.k) - 1
            w = weight[tok]
            x = self.kind(self.k[tok]) + self.role(role) + self.num(torch.stack([w / 7, new / 7, (w - new) / 7], dim=-1).to(self.num.weight.dtype))
            for i, e in enumerate(self.at):
                x = x + e(self.xyz[tok, i])
            c = corr * 2 - 1
            g = self.all(torch.stack([gap[:, 0] / 3, gap[:, 1] / 7, gap[:, 2] / 7, c, (~pad).sum(dim=1) / 20], dim=-1).to(self.num.weight.dtype))
            x = torch.cat([g[:, None], x], dim=1)
            x = self.body(x, src_key_padding_mask=torch.cat([torch.zeros_like(pad[:, :1]), pad], dim=1))
            return self.head(self.norm(x[:, 0]))[:, 0].float() - self.line * gap[:, 0]
    return Net()


class Shelf(object):
    """the lessons, on the device of the network; the oldest ones make room"""

    def __init__(self, size, m, dev):
        import torch
        self.t, self.dev, self.size, self.n, self.at, self.total, self.m = torch, dev, size, 0, 0, 0, m
        self.a = {"tok": torch.zeros((size, LONG), dtype=torch.int16, device=dev), "role": torch.zeros((size, LONG), dtype=torch.uint8, device=dev), "new": torch.zeros((size, LONG), dtype=torch.float16, device=dev),
                  "gap": torch.zeros((size, 3), dtype=torch.float32, device=dev), "corr": torch.zeros(size, dtype=torch.uint8, device=dev), "y": torch.zeros(size, dtype=torch.uint8, device=dev), "one": torch.zeros(size, dtype=torch.float32, device=dev)}

    def put(self, q):
        if len(q.get("y", ())) == 0:
            return
        ok = ~q["cut"]
        n = int(ok.sum())
        q["one"] = np.full(len(ok), q["scale"] / q["pairs"], dtype=np.float32)
        z = {k: q[k][ok] for k in self.a}
        z["tok"] = np.where(z["tok"] == NONE, self.m, z["tok"]).astype(np.int16)
        i = (self.at + np.arange(n)) % self.size
        i = self.t.tensor(i, device=self.dev)
        for k in self.a:
            self.a[k][i] = self.t.tensor(z[k], device=self.dev)
        self.at, self.n, self.total = (self.at + n) % self.size, min(self.size, self.n + n), self.total + n

    def take(self, i):
        a, tok = self.a, self.a["tok"][i]
        top = max(1, int((tok != self.m).sum(dim=1).max()))
        return (tok[:, :top].long(), a["role"][i][:, :top].long(), a["new"][i][:, :top].float(), a["gap"][i], a["corr"][i].float()), a["y"][i].float(), a["one"][i]


def judge(net, q, m, weight, dev, batch=8192):
    """the logarithm of the odds that the answer that J does not favour is right, for runs as they come from `look`; runs that are too long keep the sign of J"""
    import torch
    out = np.zeros(len(q["corr"]), dtype=np.float32)
    tok = np.where(q["tok"] == NONE, m, q["tok"]).astype(np.int64)
    net.eval()
    with torch.no_grad():
        for s in range(0, len(out), batch):
            e = s + batch
            top = max(1, int((q["tok"][s:e] != NONE).sum(axis=1).max(initial=1)))
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                z = net(torch.tensor(tok[s:e, :top], device=dev), torch.tensor(q["role"][s:e, :top].astype(np.int64), device=dev), torch.tensor(q["new"][s:e, :top].astype(np.float32), device=dev),
                        torch.tensor(q["gap"][s:e], device=dev), torch.tensor(q["corr"][s:e].astype(np.float32), device=dev), weight)
            out[s:e] = z.float().cpu().numpy()
    out[q["cut"]] = -1.0
    return out


def tested(V_of, nets, task, pool, pt, dev, out_dir, log):
    """every network, matching with correlations and the sign of J on the same drawn runs, for every error rate and margin of the outer check"""
    import torch
    names, res, z = ["correlated"] + sorted(nets), [], 0
    for p, seconds in task["tests"]:
        q0 = dict(pt, p=p)
        V = V_of(q0)
        weight = torch.tensor(np.append(V.weight, 0.0), dtype=torch.float32, device=dev)
        for G in task.get("margins", [3.0, 6.0, 9.0, 13.0]):
            t1, T, keep, jobs, s = time.time(), {"pairs": 0, "kept": 0, "long": 0, "open": 0}, [], [], 0
            while time.time() - t1 < seconds or not keep:
                while len(jobs) < 3 * task.get("workers", 4):
                    jobs.append(pool.apply_async(_lessons, (("drawn", q0, G, None, 4.0, task["seed"] + 900000000 + 1000000 * z + s, task.get("pairs", 20000)),)))
                    s += 1
                q = jobs.pop(0).get()
                T["pairs"] += q["pairs"]
                T["kept"] += q["kept"]
                T["scale"] = q["scale"]
                if not q["kept"]:
                    continue
                y = q["every"]["y"].astype(bool)
                code = ((q["every"]["corr"] == 1) != y).astype(np.uint8)
                if len(q["at"]):
                    T["long"] += int(q["cut"].sum())
                    T["open"] += len(q["at"])
                for k, a in enumerate(names[1:]):
                    miss = y.copy()                                                    # closed: the answer that J favours
                    if len(q["at"]):
                        miss[q["at"]] = (judge(nets[a], q, V.m + V.mo, weight, dev) > 0) != y[q["at"]]
                    code |= miss.astype(np.uint8) << (k + 1)
                keep.append([q["every"][k].astype(np.float32) for k in ("D", "J", "T")] + [code])
            for j in jobs:                                                             # the draws that were on their way count, or the time would choose the runs
                j.wait()
            at = dict(q0, G=G)
            np.savez_compressed(os.path.join(out_dir, "%s_two_%d.npz" % (task["tag"], z)), names=names, point=json.dumps(at), scale=T["scale"], pairs=T["pairs"],
                                **{k: np.concatenate([b[i] for b in keep]) for i, k in enumerate(("D", "J", "T", "code"))})
            J, code = np.concatenate([b[1] for b in keep]), np.concatenate([b[3] for b in keep])
            near = np.abs(J) <= 3
            r = dict(at, **T, wrong={a: int(((code[near] >> k) & 1).sum()) for k, a in enumerate(names)}, J=int((J[near] < 0).sum()), near=int(near.sum()))
            res.append(r)
            log("p = %g, d = %d, margin %g: %d runs, %d with |J| <= 3; wrong among these: sign of J %d, %s" % (p, pt["d"], G, T["kept"], r["near"], r["J"], ", ".join("%s %d" % (a, x) for a, x in r["wrong"].items())))
            z += 1
    return res


def run(job, task, out_dir, log=print):
    import torch
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pt = {"code": "ours", "d": task["d"], "T": task["T"], "basis": task["basis"], "p": task["p"], "unit": 0.5}
    g, near, wide, seed, path = task.get("g", 3.5), task.get("near", 4.0), task.get("wide", 9.0), task["seed"], os.path.join(out_dir, "%s_judge.json" % task["tag"])
    made = {}

    def V_of(q):
        k = json.dumps(q, sort_keys=True)
        if k not in made:
            made[k] = V = Sight(ED.Exact(q), q)
            U = next(iter(made.values()))
            if (V.m, V.mo, V.size) != (U.m, U.mo, U.size) or (V.kind != U.kind).any() or (V.place != U.place).any():
                raise SystemExit("the edges are numbered in another way at another error rate: stop")
        return made[k]
    out = {"task": {k: v for k, v in task.items()}, "device": str(dev), "arms": [], "complete": False}
    V = V_of(pt)
    m = V.m + V.mo
    nets = {}
    with mp.get_context("spawn").Pool(task.get("workers", 4)) as pool:
        for a, arm in enumerate(task["arms"]):
            t1 = time.time()
            q = pt if arm == "drawn" else dict(pt, p=task["high"])
            size = {"drawn": task.get("pairs", 20000), "ordinary": task.get("shots", 10000), "open": 5 * task.get("shots", 10000)}[arm]
            Vq = V_of(q)
            weight = torch.tensor(np.append(Vq.weight, 0.0), dtype=torch.float32, device=dev)
            torch.manual_seed(seed + a)
            net = network(V, task.get("dim", 128), task.get("heads", 8), task.get("layers", 4), 2 * task.get("dim", 128)).to(dev)
            slow = network(V, task.get("dim", 128), task.get("heads", 8), task.get("layers", 4), 2 * task.get("dim", 128)).to(dev)
            slow.load_state_dict(net.state_dict())
            opt = torch.optim.AdamW(net.parameters(), lr=task.get("lr", 1e-3), betas=(.9, .98), weight_decay=1e-2)
            scaler = torch.amp.GradScaler(dev.type, enabled=dev.type == "cuda")
            shelf, U, B = Shelf(task.get("shelf", 8000000), m, dev), task["updates"], task["batch"]
            s, jobs, seen, line, waited = seed + 10000000 * (a + 1), [], 0, [], 0.0
            first = task.get("first", 200000)
            u = 0
            while u < U and time.time() - t1 < task["limit_s"]:
                while len(jobs) < 3 * task.get("workers", 4):
                    jobs.append(pool.apply_async(_lessons, ((arm, q, (near, wide)[s % 2], (None, near)[s % 2], g, s, size) if arm == "drawn" else (arm, q, 0.0, None, g, s, size),)))
                    s += 1
                while jobs and (jobs[0].ready() or shelf.n < first):
                    t2 = time.time()
                    shelf.put(jobs.pop(0).get())
                    waited += time.time() - t2 if shelf.n < first else 0.0
                    if shelf.n < first and len(jobs) < 2:
                        break
                if shelf.n < first:
                    continue
                net.train()
                for _ in range(20):
                    lr = task.get("lr", 1e-3) * min(1.0, (u + 1) / 500) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * u / U)))
                    for h in opt.param_groups:
                        h["lr"] = lr
                    x, y, one = shelf.take(torch.randint(shelf.n, (B,), device=dev))
                    with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                        o = net(*x, weight)
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(o.float(), y, weight=one / one.mean())
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    scaler.step(opt), scaler.update()
                    with torch.no_grad():
                        k = min(0.999, (u + 1) / (u + 10))
                        for v, w in zip(slow.parameters(), net.parameters()):
                            v.lerp_(w, 1 - k)
                    seen += B
                    u += 1
                if u % 1000 == 0 or u >= U:
                    line.append([u, float(loss), shelf.total, round(time.time() - t1)])
                    log("%s d=%d: %d updates, loss of the last batch %.4f, %d different runs, %.0f s" % (arm, pt["d"], u, float(loss), shelf.total, time.time() - t1))
            for j in jobs:
                j.get()
            nets[arm] = slow.eval()
            del net, opt, shelf
            np.savez_compressed(os.path.join(out_dir, "%s_net_%s.npz" % (task["tag"], arm)), **{k: v.cpu().numpy() for k, v in slow.state_dict().items()})
            out["arms"].append({"arm": arm, "p": q["p"], "updates": u, "batch": B, "seen": seen, "different runs": line[-1][2] if line else 0, "line": line, "seconds": time.time() - t1, "parameters": sum(v.numel() for v in slow.parameters())})
            json.dump(out, open(path, "w", encoding="utf-8"))
        out["tests"] = tested(V_of, nets, task, pool, pt, dev, out_dir, log)
    out["complete"], out["seconds"] = True, time.time() - t0
    json.dump(out, open(path, "w", encoding="utf-8"))
    return {"files": [os.path.basename(path)] + ["%s_net_%s.npz" % (task["tag"], a) for a in nets] + ["%s_two_%d.npz" % (task["tag"], z) for z in range(len(out["tests"]))]}


if __name__ == "__main__":
    if sys.argv[1:2] == ["look"]:
        pt = json.loads(sys.argv[2])
        for kind in sys.argv[3:] or ["drawn", "ordinary", "open"]:
            t = time.time()
            at = (9.0, None) if kind == "drawn" else (0.0, None)
            q = _lessons((kind, pt, *at, 3.5, 5, 20000))
            t1 = time.time()
            q = _lessons((kind, pt, *at, 3.5, 6, 20000))
            V = _K[next(iter(_K))][1]
            n = (q["tok"] != NONE).sum(axis=1)
            y = q["y"].astype(bool)
            print("%s: %d runs seen of %d, %.0f runs a second (setup %.0f s); tokens %.1f, most %d, cut %d; wrong: sign of J %.4f, correlated %.4f; kinds of edges %d, places %s, edges %d + %d" % (
                kind, len(y), q["kept"], len(y) / (time.time() - t1), t1 - t, n.mean(), n.max(), q["cut"].sum(), y.mean(), ((q["corr"] == 1) != y).mean(), V.kinds, V.size, V.m, V.mo))
            for i in range(3):
                print("   J %.1f, D %.1f, T %.1f; correlated says the %s one, the %s one is right:" % (*q["gap"][i], ("favoured", "other")[q["corr"][i]], ("favoured", "other")[q["y"][i]]), " ".join(
                    "%s%s w%.1f>%.1f" % ("FNBO"[q["role"][i, k]], tuple(V.place[q["tok"][i, k]].tolist()), V.weight[q["tok"][i, k]], q["new"][i, k]) for k in range(n[i])))
