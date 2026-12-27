#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
kjob.py -- carries out one run: a dict {"name", "model", "limit_s", "tasks": [{"kind", ...}, ...]} as in jobs.json.  Every kind of task is one program of this folder.

    python run.py NAME [OUT]        does this for a run of jobs.json
"""
from __future__ import annotations

import json
import os
import sys
import time

T0 = time.time()


def say(text):
    print("[kjob +%7.1fs] %s" % (time.time() - T0, text), flush=True)


def read_strings(path, first=0, count=None):
    rows = [ln.strip() for ln in open(path, encoding="utf-8") if ln.strip()]
    rows = rows[first:] if count is None else rows[first:first + count]
    return [[int(ch) for ch in r] for r in rows]


def torch_forward_factory(net):
    import numpy as np
    import torch
    import torch.nn.functional as F
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Ws = [torch.tensor(l.W, dtype=torch.float64, device=dev) for l in net.layers]
    bs = [torch.tensor(l.b, dtype=torch.float64, device=dev) for l in net.layers]
    last = len(Ws) - 1

    def fwd(_net, x):
        with torch.no_grad():
            a = torch.tensor(np.asarray(x), dtype=torch.float64, device=dev)
            z = None
            for li in range(len(Ws)):
                z = F.conv3d(a, Ws[li], bs[li], padding=1)
                if li < last:
                    a = F.gelu(z, approximate="tanh")
            out = z.cpu().numpy()
        if not np.isfinite(out).all():
            raise FloatingPointError("non-finite logit")
        return np.ascontiguousarray(out)

    return fwd, str(dev), (torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu")


_W = {}


def _lines(path):
    if not os.path.isfile(path):
        return 0
    with open(path, encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def run_device(job, task, out_dir):
    """The data of a real processor: a released pre-decoder on them, and the proof between neighbours (device_proof.py)."""
    import device_proof as DP
    return DP.run(job, task, out_dir, log=say)


def run_conditional(job, task, out_dir):
    """The guarded decoder with weights that depend on the shot through the other kind of checks (conditional.py)."""
    import conditional as CO
    return CO.run(job, task, out_dir, log=say)


def run_frame(job, task, out_dir):
    """The data of a real processor with and without the final measurement of the data qubits (frame.py)."""
    import frame as FR
    return FR.run(job, task, out_dir, log=say)


def run_trained(job, task, out_dir):
    """Networks another group trained on the data of real processors, run with their program (gnnrnn_run.py)."""
    import gnnrnn_run as GR
    return GR.run(job, task, out_dir, log=say)


def run_trained_sim(job, task, out_dir):
    """Networks another group trained on simulated circuits, in their own setting, run with their program (generated.py)."""
    import generated as GN
    return GN.run(job, task, out_dir, log=say)


def run_places(job, task, out_dir):
    """Place by place: where a released network and the lightest explanation differ, and which one is taken there (places.py)."""
    import places as PL
    return PL.run(job, task, out_dir, log=say)


def run_colour(job, task, out_dir):
    """The check and the margin in a colour code on hardware, every published shot (colour_run.py, frontier.py)."""
    import colour_run as CR
    return CR.run(job, task, out_dir, log=say)


def run_ensemble(job, task, out_dir):
    """An ensemble of matchings of our own, whose confidence is known: what is one pass of a network worth in matchings? (ensemble.py)"""
    import ensemble as EN
    return EN.run(job, task, out_dir, log=say)


def run_reopen(job, task, out_dir):
    """A released pre-decoder does the work; what it corrected near the events it leaves is taken back (reopen.py)"""
    import reopen as RO
    return RO.run(job, task, out_dir, log=say)


def run_reopen_device(job, task, out_dir):
    """The same rules, and windows around a doubt, on the public data of a real processor (reopen_device.py)"""
    import reopen_device as RD
    return RD.run(job, task, out_dir, log=say)


def run_reopen_win(job, task, out_dir):
    """Windows around a doubt in simulated noise, distances 9 to 21, with the time of every part (reopen_win.py)"""
    import reopen_win as RW
    return RW.run(job, task, out_dir, log=say)


def run_margin(job, task, out_dir):
    """The worst decoder behind the check with a margin, sampled on the circuits whose bound is computed (margin_sample.py)."""
    import margin_sample as MS
    return MS.run(job, task, out_dir, log=say)


def run_odds(job, task, out_dir):
    """The whole law of the odds of the right answer near zero, on the simulated memory circuits (odds_sample.py)."""
    import odds_sample as OS
    return OS.run(job, task, out_dir, log=say)


def run_exact(job, task, out_dir):
    """The price of an untrusted decoder with the exact odds of the two answers, codes with perfect checks (exact_odds.py)."""
    import exact_odds as EO
    return EO.run(job, task, out_dir, log=say)


def run_beliefs(job, task, out_dir):
    """The runs of a processor checked with different tables of fault probabilities (beliefs.py; no network)."""
    import beliefs as BE
    return BE.run(job, task, out_dir, log=say)


def run_ladder(job, task, out_dir):
    """The law of the odds near a tie for whole surface codes at error rates far below what can be counted (ladder.py)."""
    import ladder as LA
    return LA.run(job, task, out_dir, log=say)


def run_draw(job, task, out_dir):
    """Independent draws from the runs that the worst decoder behind the check gets wrong, taken from the list of paths of the proof (exact_draw.py)."""
    import exact_draw as ED
    return ED.run(job, task, out_dir, log=say)


def run_joint(job, task, out_dir):
    """The check for the joint measurement of two logical qubits by lattice surgery: critical runs of its outcome (joint_measurement.py)."""
    import joint_measurement as JM
    return {"tag": task["tag"], "rows": len(JM.run(job, task, out_dir, log=say))}


def run_drawn(job, task, out_dir):
    """Decoders behind the check on the runs of exact_draw.py: released networks, matching with and without correlations (drawn_decoders.py)."""
    import drawn_decoders as DD
    return DD.run(job, task, out_dir, log=say)


def run_whole(job, task, out_dir):
    """All errors of a released network without a check, counted on ordinary runs (whole_count.py)."""
    import whole_count as WC
    return WC.run(job, task, out_dir, log=say)


def run_teach(job, task, out_dir):
    """A small network for the runs in doubt that learns the exact odds of the two answers, and the same network with other lessons (teach.py)."""
    import teach
    return teach.run(job, task, out_dir, log=say)


def run_reach(job, task, out_dir):
    """The decoder that works out the exact odds only for the runs in which they matter, on ordinary runs: errors and time (reach.py)."""
    import reach as R
    return R.run(job, task, out_dir, log=say)


def run_share(job, task, out_dir):
    """How often the best possible decoder errs, from the runs that matching gets wrong (share.py)."""
    import share as SH
    return SH.run(job, task, out_dir, log=say)


def run_device_odds(job, task, out_dir):
    """The exact odds of the two answers on the public runs of a processor (device_odds.py)."""
    import device_odds as DO
    left = float(job.get("limit_s", 4.05e4)) - (time.time() - T0)                      # several tasks share the time of one run
    return DO.run(job, dict(task, limit_s=min(float(task.get("limit_s", 1e9)), left)), out_dir, log=say)


def run_device_learned(job, task, out_dir):
    """The same with a noise model that is learned from the events of the experiment (device_learn.py)."""
    import device_learn as DL
    left = float(job.get("limit_s", 4.05e4)) - (time.time() - T0)
    return DL.run(job, dict(task, limit_s=min(float(task.get("limit_s", 1e9)), left)), out_dir, log=say)


def run_search(job, task, out_dir):
    """The published search decoder on critical runs with exact odds (search_answers.py)."""
    import search_answers as SA
    return SA.run(job, task, out_dir, log=say)


def run_waves(job, task, out_dir):
    """The sum of the proof as a function of the margin, without sampling (list_law.py)."""
    import list_law as LL
    return LL.run(job, task, out_dir, log=say)


def run_ways(job, task, out_dir):
    """The proven sum over the paths of whole experiments that need more memory than a small computer has (dangerous_ways.py); points: [distance, layers, basis, noise]."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    here, dst = os.path.dirname(os.path.abspath(__file__)), os.path.join(out_dir, "%s_ways.jsonl" % task["tag"])
    env = dict(os.environ, EFFECT="whole", SMALL="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUTF8="1")

    def one(q):
        d, T, basis, p = q
        r = subprocess.run([sys.executable, "-B", os.path.join(here, "dangerous_ways.py"), "finite", "%d:%d" % (d, T), basis, "%g" % p, "3", "0.5", "0", "0", "400", dst], env=env, capture_output=True, text=True)
        say("d = %d, T = %d, %s, %g: exit code %d; %s" % (d, T, basis, p, r.returncode, (r.stdout.strip().splitlines() or r.stderr.strip().splitlines()[-1:] or ["nothing"])[-1][:300]))
        return r.returncode
    with ThreadPoolExecutor(int(task.get("workers", 4))) as ex:
        codes = list(ex.map(one, task["points"]))
    return {"tag": task["tag"], "points": task["points"], "exit_codes": codes}


def main(job):
    out_dir = job["out"]
    os.makedirs(out_dir, exist_ok=True)
    import numpy
    import stim
    import pymatching
    versions = {"python": sys.version.split()[0], "numpy": numpy.__version__, "stim": stim.__version__,
                "pymatching": pymatching.__version__}
    say("versions %r" % (versions,))
    summary = {"job": job["name"], "model": job["model"], "versions": versions, "tasks": []}
    status = "DONE"
    try:
        for task in job["tasks"]:
            fn = {"conditional": run_conditional, "device": run_device, "frame": run_frame, "places": run_places, "colour": run_colour, "ensemble": run_ensemble, "reopen": run_reopen, "reopen_device": run_reopen_device, "reopen_win": run_reopen_win, "margin": run_margin, "odds": run_odds, "exact": run_exact, "beliefs": run_beliefs, "ladder": run_ladder, "trained": run_trained, "trained_sim": run_trained_sim, "draw": run_draw, "drawn": run_drawn, "whole": run_whole, "teach": run_teach, "reach": run_reach, "device_odds": run_device_odds, "device_learned": run_device_learned, "ways": run_ways, "waves": run_waves, "share": run_share, "search": run_search, "joint": run_joint}[task["kind"]]
            summary["tasks"].append(fn(job, task, out_dir))
            json.dump(summary, open(os.path.join(out_dir, "SUMMARY.json"), "w", encoding="utf-8"), indent=1)
    except BaseException as exc:                                    # recorded, then raised
        status = "STOP %r" % (exc,)
        raise
    finally:
        summary["seconds"] = time.time() - T0
        json.dump(summary, open(os.path.join(out_dir, "SUMMARY.json"), "w", encoding="utf-8"), indent=1)
        open(os.path.join(out_dir, "STATUS.txt"), "w").write(status + "\n")
    return 0
