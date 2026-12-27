#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
teach.py -- a small network that learns the exact odds of the runs in doubt.

At low noise the runs that decide how good a decoder is are too rare to be collected, and a label "right" or "wrong" says little about a run whose odds are three to two.  Here the lessons are runs in
doubt drawn from the list of the proof (exact_draw.py), and every one comes with the exact logarithm L of the odds of its two answers (full_odds.py): the network is told what the best possible decoder
thinks of the run, not only what happened.

The network (judge.py): one token for every fault of the lightest explanations of either answer and of the other kind of events; its output is a correction to the difference J of the joint weights
(inner.py).  Before the first lesson its answer is the sign of J; when it has learned everything, it is the sign of L.  It is asked only where |J| <= 4.

Ways to learn, everything else equal (a task names them in "arms": {"name", "lessons", "label", "updates"}):
    label "odds"      the loss is the cross entropy with the exact odds
    label "truth"     the same runs, but only right or wrong; every run counts with the probability it stands for
    label "ordinary"  runs of the circuit at a higher error rate with right or wrong, as decoders are usually trained; no list, no odds
    label "open"      the same, but only those of them that the inner check leaves in doubt (|J| <= 4)

One lesson in ten is set aside; the weights kept are those (averaged over the last updates) with the lowest loss on them, judged with the labels that the way of learning itself may see.

Lessons: files <tag>_open_<k>.npz of drawn_decoders.py (events of the runs, D, J, T, L).  Tests: the files <tag>_two_<k>.npz and <tag>_open_<k>.npz of other runs; the answers of the networks are
added to a copy of the first one, which processors/limit_read.py reads like the others.

Job task, kind "teach": tag, d, lessons [tags], tests [tags], where (a folder; the files are looked for in it and below it), arms, batch, dim, heads, layers, lr, workers, seed, long (tokens of a run at most), high (error rate
of the ordinary runs), shelf (how many of them).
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
import exact_draw as ED                                                              # noqa: E402
import judge as JU                                                                   # noqa: E402

NONE = JU.NONE
KEEP = ("tok", "role", "new", "gap", "corr", "y", "cut")
_S = {}


def sight(pt):
    k = json.dumps({a: pt[a] for a in ("code", "d", "T", "basis", "p", "unit") if a in pt}, sort_keys=True)
    if k not in _S:
        if len(_S) > 5:
            _S.clear()
        _S[k] = JU.Sight(ED.Exact(json.loads(k)), json.loads(k))
    return _S[k]


def quick(M):
    """matching on the graph of the bit that gives weights only; twice as fast"""
    if not hasattr(M, "quick"):
        import pymatching
        M.quick = pymatching.Matching()
        for a, b, x in zip(M.u.tolist(), M.v.tolist(), M.w.tolist()):
            if b == M.n + 1:
                M.quick.add_boundary_edge(a, weight=x, merge_strategy="disallow")
            else:
                M.quick.add_edge(a, b, weight=x, merge_strategy="disallow")
    return M.quick


def _see(a):
    """a worker: runs as the network sees them"""
    pt, dets, nd, obs = a
    q = sight(pt).look(np.ascontiguousarray(np.unpackbits(dets, axis=1, count=nd)), obs)
    return dict({k: q[k] for k in KEEP}, J=q["every"]["J"].astype(np.float32))


def _ordinary(a):
    pt, seed, shots, g = a
    V = sight(pt)
    dets, obs = V.M.circuit.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    dets, obs = np.ascontiguousarray(np.asarray(dets, dtype=np.uint8)), np.asarray(obs, dtype=np.uint8)[:, 0]
    if g is not None:                                                                 # the wide check first, which costs little: |J| <= g hardly ever comes with |D| > 4 g
        S, w = np.zeros((shots, V.M.n + 1), dtype=np.uint8), []
        S[:, :-1] = dets[:, V.bit]
        for z in (0, 1):
            S[:, -1] = z
            w.append(quick(V.M).decode_batch(S, return_weights=True)[1])
        k = np.abs(w[1] - w[0]) <= 4 * g
        dets, obs = np.ascontiguousarray(dets[k]), obs[k]
        if not len(obs):
            return None
    q = V.look(dets, obs, g)
    return {k: q[k] for k in KEEP} if len(q["at"]) else None


def find(where, tag, what):
    """{number: path} of the files <tag>_<what>_<number>.npz in a folder and below it"""
    out = {}
    for top, _dirs, files in os.walk(where):
        for f in files:
            if f.startswith("%s_%s_" % (tag, what)) and f.endswith(".npz"):
                out.setdefault(int(f[len(tag) + len(what) + 2:-4]), os.path.join(top, f))
    return out


def see(pool, pt, z, piece=2500):
    """all runs of a file with events, through the workers"""
    n, nd = len(z["obs"]), int(z["detectors"])
    out = pool.map(_see, [(pt, z["dets"][i:i + piece], nd, z["obs"][i:i + piece]) for i in range(0, n, piece)], chunksize=1)
    q = {k: np.concatenate([x[k] for x in out]) for k in out[0]}
    if n and np.abs(q["J"] - z["J"]).max() > 2e-3:
        raise SystemExit("the runs of the file do not give its J: stop")
    return q


def probability(files):
    """what every run of files with different margins stands for"""
    E = [np.zeros(len(z["D"])) for z in files]
    for z in files:
        pt = json.loads(str(z["point"]))
        for e, x in zip(E, files):
            e += np.where(x["D"] <= pt["G"] + 1e-6, float(z["pairs"]) / float(z["scale"]), 0.0)
    return [1 / e for e in E]


def network(V, dim, heads, layers):
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.kind, self.role = nn.Embedding(V.kinds, dim), nn.Embedding(4, dim)
            self.at = nn.ModuleList([nn.Embedding(s, dim) for s in V.size])
            self.num, self.all = nn.Linear(3, dim), nn.Sequential(nn.Linear(5, dim), nn.GELU(), nn.Linear(dim, dim))
            self.body = nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout=0.0, activation="gelu", batch_first=True, norm_first=True), layers, enable_nested_tensor=False)
            self.norm, self.head = nn.LayerNorm(dim), nn.Linear(dim, 1)
            nn.init.zeros_(self.head.weight), nn.init.zeros_(self.head.bias)
            for e in (self.kind, self.role, *self.at):
                nn.init.normal_(e.weight, std=0.02 * math.sqrt(dim) / 2)
            self.line = nn.Parameter(torch.tensor(1.0))                                # the odds from J alone
            self.register_buffer("k", torch.tensor(np.append(V.kind, 0)))
            self.register_buffer("xyz", torch.tensor(np.concatenate([V.place, np.zeros((1, 3), dtype=np.int64)])))

        def forward(self, tok, role, new, gap, corr, w):
            """w: the weights of the tokens; gap: |J|, and D and T with the sign of J"""
            pad = tok == len(self.k) - 1
            x = self.kind(self.k[tok]) + self.role(role) + self.num(torch.stack([w / 7, new / 7, (w - new) / 7], dim=-1).to(self.num.weight.dtype))
            for i, e in enumerate(self.at):
                x = x + e(self.xyz[tok, i])
            g = self.all(torch.stack([gap[:, 0] / 3, gap[:, 1] / 7, gap[:, 2] / 7, corr * 2 - 1, (~pad).sum(dim=1) / 20], dim=-1).to(self.num.weight.dtype))
            x = self.body(torch.cat([g[:, None], x], dim=1), src_key_padding_mask=torch.cat([torch.zeros_like(pad[:, :1]), pad], dim=1))
            return self.head(self.norm(x[:, 0]))[:, 0].float() - self.line * gap[:, 0]
    return Net()


class Desk(object):
    """runs on the device of the network"""

    def __init__(self, V, size, dev):
        import torch
        self.t, self.dev, self.n, self.size, self.m = torch, dev, 0, size, V.m + V.mo
        kinds = {"tok": (torch.int32, (JU.LONG,)), "role": (torch.uint8, (JU.LONG,)), "new": (torch.float16, (JU.LONG,)), "gap": (torch.float32, (3,)), "corr": (torch.uint8, ()), "aim": (torch.float32, ()), "one": (torch.float32, ()),
                 "rate": (torch.uint8, ())}
        self.a = {k: torch.zeros((size, *s), dtype=d, device=dev) for k, (d, s) in kinds.items()}
        self.w = []                                                                   # the weights of all edges at every error rate, and 0 for `no token`

    def put(self, q, aim, one, rate):
        """aim: the probability that the answer that J does not favour is right, or 0 and 1; runs that are too long are left out"""
        ok = np.flatnonzero(~q["cut"])[:self.size - self.n]
        z = {"tok": np.where(q["tok"][ok] == NONE, self.m, q["tok"][ok]).astype(np.int32), "role": q["role"][ok], "new": q["new"][ok], "gap": q["gap"][ok], "corr": q["corr"][ok], "aim": aim[ok].astype(np.float32),
             "one": one[ok].astype(np.float32), "rate": np.full(len(ok), rate, dtype=np.uint8)}
        for k, v in z.items():
            self.a[k][self.n:self.n + len(ok)] = self.t.tensor(v, device=self.dev)
        self.n += len(ok)

    def take(self, i):
        a, tok = self.a, self.a["tok"][i]
        top = max(1, int((tok != self.m).sum(dim=1).max()))
        tok = tok[:, :top].long()
        return (tok, a["role"][i][:, :top].long(), a["new"][i][:, :top].float(), a["gap"][i], a["corr"][i].float(), self.t.stack(self.w)[a["rate"][i].long()[:, None], tok]), a["aim"][i], a["one"][i]


def ask(net, q, V, dev, batch=8192):
    """the logarithm of the odds that the answer that J does not favour is right; runs that are too long keep the sign of J"""
    import torch
    m, out = V.m + V.mo, np.zeros(len(q["corr"]), dtype=np.float32)
    tok, w = np.where(q["tok"] == NONE, m, q["tok"]).astype(np.int64), np.append(V.weight, 0).astype(np.float32)
    net.eval()
    with torch.no_grad():
        for s in range(0, len(out), batch):
            e = s + batch
            top = max(1, int((q["tok"][s:e] != NONE).sum(axis=1).max(initial=1)))
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                z = net(*[torch.tensor(x, device=dev) for x in (tok[s:e, :top], q["role"][s:e, :top].astype(np.int64), q["new"][s:e, :top].astype(np.float32), q["gap"][s:e], q["corr"][s:e].astype(np.float32), w[tok[s:e, :top]])])
            out[s:e] = z.float().cpu().numpy()
    out[q["cut"]] = -1.0
    return out


def loss_on(net, desk, lo, hi, batch=8192):
    """the mean loss of the runs lo..hi of the desk"""
    import torch
    a, b = 0.0, 0.0
    net.eval()
    with torch.no_grad():
        for s in range(lo, hi, batch):
            x, y, one = desk.take(torch.arange(s, min(hi, s + batch), device=desk.dev))
            with torch.autocast(device_type=desk.dev.type, dtype=torch.float16, enabled=desk.dev.type == "cuda"):
                o = net(*x)
            a += float((torch.nn.functional.binary_cross_entropy_with_logits(o.float(), y, reduction="none") * one).sum())
            b += float(one.sum())
    return a / b


def learn(net, slow, desk, n, task, updates, log, name):
    """n: only the first n runs of the desk, one in ten of them set aside; `slow` ends with the averaged weights that had the lowest loss on these"""
    import torch
    whole, n = n, max(1, n - n // 10)
    best, kept = loss_on(slow, desk, n, whole), {k: v.clone() for k, v in slow.state_dict().items()}
    first, at, look = best, 0, max(1, updates // task.get("looks", 40))
    y, one = desk.a["aim"][n:whole].double().clamp(1e-12, 1 - 1e-12), desk.a["one"][n:whole].double()
    floor = float(((-y * y.log() - (1 - y) * (1 - y).log()) * one).sum() / one.sum())  # no network has a lower loss with labels that are odds
    dev, B, t = desk.dev, min(task.get("batch", 4096), max(256, n)), time.time()
    opt, scaler, lr0, line = torch.optim.AdamW(net.parameters(), lr=task.get("lr", 1e-3), betas=(.9, .98), weight_decay=task.get("decay", 1e-2)), torch.amp.GradScaler(dev.type, enabled=dev.type == "cuda"), task.get("lr", 1e-3), []
    mean = float(desk.a["one"][:n].mean())
    for u in range(updates):
        lr = lr0 * min(1.0, (u + 1) / 500) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * u / updates)))
        for h in opt.param_groups:
            h["lr"] = lr
        x, y, one = desk.take(torch.randint(n, (B,), device=dev))
        net.train()
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            o = net(*x)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(o.float(), y, weight=one / mean)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt), scaler.update()
        with torch.no_grad():
            k = min(0.999, (u + 1) / (u + 10))
            for v, w in zip(slow.parameters(), net.parameters()):
                v.lerp_(w, 1 - k)
        if (u + 1) % look == 0 or u + 1 == updates:
            now = loss_on(slow, desk, n, whole)
            if now < best:
                best, at, kept = now, u + 1, {k: v.clone() for k, v in slow.state_dict().items()}
            line.append([u + 1, float(loss), now, round(time.time() - t)])
    slow.load_state_dict(kept)
    log("%s: %d updates, %d lessons; loss on those set aside %.5f, before %.5f, lowest %.5f after %d, floor %.5f; %.0f s" % (name, updates, n, line[-1][2], first, best, at, floor, time.time() - t))
    return {"line": line, "before": first, "lowest": best, "after": at, "floor": floor}


def run(job, task, out_dir, log=print):
    import torch
    t0, dev = time.time(), torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path, rng = os.path.join(out_dir, "%s_teach.json" % task["tag"]), np.random.default_rng(task["seed"])
    JU.LONG = task.get("long", JU.LONG)
    os.environ["LAW_LONG"] = str(JU.LONG)                                             # for the workers, which start after this line
    where = task.get("where", "data")
    files = [np.load(f, allow_pickle=False) for tag in task["lessons"] for _k, f in sorted(find(where, tag, "open").items())]
    files = [{k: z[k] for k in z.files} for z in files]
    files = [z for z in files if json.loads(str(z["point"]))["d"] == task["d"]]
    base = json.loads(str(files[0]["point"]))
    base = {k: base[k] for k in ("code", "d", "T", "basis", "unit") if k in base}
    rates = sorted({json.loads(str(z["point"]))["p"] for z in files})
    out = {"task": task, "device": str(dev), "rates": rates, "arms": [], "complete": False}
    with mp.get_context("spawn").Pool(task.get("workers", 4)) as pool:
        V = sight(dict(base, p=rates[0]))
        size = sum(len(z["obs"]) for z in files)
        desk = {a: Desk(V, size, dev) for a in {x["label"] for x in task["arms"]} - {"ordinary", "open"}}
        for r, p in enumerate(rates):
            Vp = sight(dict(base, p=p))
            if (Vp.m, Vp.mo, Vp.size) != (V.m, V.mo, V.size) or (Vp.kind != V.kind).any() or (Vp.place != V.place).any():
                raise SystemExit("the edges are numbered in another way at another error rate: stop")
            mine = [z for z in files if json.loads(str(z["point"]))["p"] == p]
            f = np.concatenate(probability(mine))
            seen = [see(pool, dict(base, p=p), z) for z in mine]
            q = {k: np.concatenate([s[k] for s in seen]) for k in seen[0]}
            L = np.concatenate([z["L"] for z in mine])
            odds = 1 / (1 + np.exp(np.clip(np.where(q["y"] == 1, -L, L), -60, 60)))    # that the answer that J does not favour is right
            for label, x in desk.items():
                x.w.append(torch.tensor(np.append(Vp.weight, 0.0), dtype=torch.float32, device=dev))
                x.put(q, odds if label == "odds" else q["y"], f / f.mean() if label == "truth" else np.ones(len(f)), r)
            log("lessons at %g: %d runs, too long %d; J wrong in %.4f, expected from the odds %.4f; %.0f s" % (p, len(f), q["cut"].sum(), np.average(q["y"], weights=f), np.average(odds, weights=f), time.time() - t0))
        for x in desk.values():                                                       # mixed, so that the first n are a fair part of all
            i = torch.randperm(x.n, device=dev)
            for k in x.a:
                x.a[k][:x.n] = x.a[k][i]
        for label, g in (("ordinary", None), ("open", 4.0)):
            if not any(x["label"] == label for x in task["arms"]):
                continue
            p, shots, want = task.get("high", 0.004), task.get("shots", 10000), task.get("shelf", 4000000) // (1 if g is None else task.get("fewer", 4))
            Vp = sight(dict(base, p=p))
            x = desk[label] = Desk(V, want, dev)
            x.w.append(torch.tensor(np.append(Vp.weight, 0.0), dtype=torch.float32, device=dev))
            jobs, k = [], 0
            while x.n < want:
                while len(jobs) < 3 * task.get("workers", 4):
                    jobs.append(pool.apply_async(_ordinary, ((dict(base, p=p), task["seed"] + (5000000 if g is None else 7000000) + k, shots if g is None else 4 * shots, g),)))
                    k += 1
                q = jobs.pop(0).get()
                if q is not None:
                    x.put(q, q["y"], np.ones(len(q["y"])), 0)
            for h in jobs:
                h.wait()
            log("%s runs at %g: %d of %d; %.0f s" % (label, p, x.n, k * shots * (1 if g is None else 4), time.time() - t0))
        nets = {}
        for a, arm in enumerate(task["arms"]):
            t1 = time.time()
            if time.time() - t0 > task.get("limit_s", 36000):
                log("no time for %s" % arm["name"])
                continue
            torch.manual_seed(task["seed"] + arm.get("start", 0))
            net, slow = (network(V, task.get("dim", 128), task.get("heads", 8), task.get("layers", 4)).to(dev) for _ in range(2))
            slow.load_state_dict(net.state_dict())
            x = desk[arm["label"]]
            n = min(arm.get("lessons", x.n), x.n)
            line = learn(net, slow, x, n, task, arm["updates"], log, "%s d=%d %s" % (task["tag"], task["d"], arm["name"]))
            nets[arm["name"]] = slow.eval()
            np.savez_compressed(os.path.join(out_dir, "%s_net_%s.npz" % (task["tag"], arm["name"])), **{k: v.cpu().numpy() for k, v in slow.state_dict().items()})
            out["arms"].append(dict(arm, runs=n, **line, seconds=time.time() - t1, parameters=sum(v.numel() for v in slow.parameters())))
            json.dump(out, open(path, "w", encoding="utf-8"))
        made = []
        pairs = [(two[k], some[k]) for tag in task["tests"] for two, some in [(find(where, tag, "two"), find(where, tag, "open"))] for k in sorted(set(two) & set(some))]
        for k, (two, some) in enumerate(pairs):
            a, b = np.load(two, allow_pickle=False), np.load(some, allow_pickle=False)
            pt, n = json.loads(str(a["point"])), int(b["covered"])
            if pt["d"] != task["d"] or n == 0:
                continue
            q, Vp = see(pool, dict(base, p=pt["p"]), b), sight(dict(base, p=pt["p"]))
            code, names = a["code"][:n].astype(np.uint32), [str(x) for x in a["names"]]
            wrong = np.where(np.abs(a["J"][:n]) < 1e-6, 0, a["J"][:n] < 0).astype(np.uint32)          # not asked: the sign of J
            for i, (name, net) in enumerate(nets.items()):
                w, t1 = wrong.copy(), time.time()
                w[b["row"]] = (ask(net, q, Vp, dev) > 0) != (q["y"] == 1)
                code |= w << (len(names) + i)
            share = n / len(a["D"])                                                    # the runs come in the order in which they were drawn
            np.savez_compressed(os.path.join(out_dir, "%s_two_%d.npz" % (task["tag"], k)), names=names + ["net_" + x for x in nets], point=str(a["point"]), scale=a["scale"], pairs=float(a["pairs"]) * share, code=code,
                                **{x: a[x][:n] for x in ("D", "J", "T", "L", "E", "V")})
            made.append("%s_two_%d.npz" % (task["tag"], k))
            log("test %d: p=%g, margin %g: %d runs, %d of them asked; %.0f s" % (k, pt["p"], pt["G"], n, len(q["y"]), time.time() - t0))
    out["complete"], out["seconds"] = True, time.time() - t0
    json.dump(out, open(path, "w", encoding="utf-8"))
    return {"files": [os.path.basename(path)] + ["%s_net_%s.npz" % (task["tag"], a) for a in nets] + made}
