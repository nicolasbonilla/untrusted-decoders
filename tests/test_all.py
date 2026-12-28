"""The statements of the paper on small codes, without sampling where that is possible.    python tests/test_all.py    (or pytest)"""
import itertools
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np
import pymatching
import stim

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from untrusted import Check, CriticalRuns, Graph, Lengths, RunningCheck, TwoChecks, bound, certified_weights, check_model, closed_form, curves, edge_and_average, grid_bound, half_circle, joint_bound, one_more_qubit, running_model  # noqa: E402
from untrusted.answers import bits  # noqa: E402
from untrusted.guarantee import certificate  # noqa: E402


def memory(d, rounds, p, basis="x"):
    return stim.Circuit.generated("surface_code:rotated_memory_" + basis, distance=d, rounds=rounds, after_clifford_depolarization=p, before_measure_flip_probability=p,
                                  after_reset_flip_probability=p, before_round_data_depolarization=p)


def tables(graph, w):
    """for every pattern of events and every answer: probability (independent edges) and weight of the lightest explanation"""
    n = graph.n + 1
    prob, least = np.zeros(1 << n), np.full(1 << n, np.inf)
    prob[0], least[0] = 1.0, 0.0
    at = np.arange(1 << n)
    for a, b, p, x in zip(graph.u, graph.v, graph.p, w):
        flip = (1 << a) ^ ((1 << b) if b < graph.n else (1 << graph.n) if b == graph.n + 1 else 0)
        prob = (1 - p) * prob + p * prob[at ^ flip]
        least = np.minimum(least, least[at ^ flip] + x)
    half = 1 << graph.n
    return prob.reshape(2, half), least.reshape(2, half)


def test_lightest_explanations():
    """the two matchings of the check are the lightest explanations"""
    circuit = memory(3, 2, 0.01)
    check = Check(circuit.detector_error_model(decompose_errors=True))
    _prob, least = tables(check.graph, check.weights)
    shots, _ = circuit.compile_detector_sampler(seed=3).sample(300, separate_observables=True)
    w, ev = check.explanations(shots), shots[:, check.graph.detectors].astype(np.int64)
    y, base = ev @ (1 << np.arange(check.graph.n)), ev @ check.graph.parity % 2
    for a in (0, 1):
        assert np.allclose(w[:, a], least[(a + base) % 2, y], atol=1e-4)


def test_exchange_and_overlap():
    """Theorem 5 and the overlap bound with exact odds"""
    prob, _ = tables(Graph(memory(3, 2, 0.02).detector_error_model(decompose_errors=True)), np.ones(10 ** 4))
    low, high = prob.min(axis=0), prob.max(axis=0)
    P, Z = low.sum(), 2 * np.sqrt(low * high).sum()
    for g in (0.0, 0.5, 1.0, 2.0, 3.0, 5.0):
        G = math.exp(g)
        opened = high <= G * low
        W, B = np.where(opened, low + high, low).sum(), low[~opened].sum()
        assert W - P <= G * (P - B) + 1e-12
        assert W <= (math.sqrt(G) + 1 / math.sqrt(G)) * Z / 2 + 1e-12 and B <= Z / (2 * math.sqrt(G)) + 1e-12


def test_one_more_qubit():
    """the check does what the best decoder does with one more qubit that shows the right answer and is wrong with probability p"""
    prob, _ = tables(Graph(memory(3, 2, 0.02).detector_error_model(decompose_errors=True)), np.ones(10 ** 4))
    low, high = prob.min(axis=0), prob.max(axis=0)
    for p in (0.5, 0.3, 0.1, 0.02):
        larger = sum(np.minimum(prob[0] * (1 - p if bit == 0 else p), prob[1] * (1 - p if bit == 1 else p)).sum() for bit in (0, 1))       # the best decoder of the larger code
        opened = high <= (1 - p) / p * low
        W, B = np.where(opened, low + high, low).sum(), low[~opened].sum()
        assert abs(larger - ((1 - p) * B + p * W)) < 1e-12


def test_one_more_edge():
    """the check is one more edge: one matching gives the same answers as two matchings and a margin, for every decoder"""
    rng = np.random.default_rng(6)
    for basis, d, rounds in (("x", 3, 3), ("z", 5, 5), ("x", 5, 20)):
        circuit = memory(d, rounds, 0.005, basis)
        dem = circuit.detector_error_model(decompose_errors=True)
        shots, truth = circuit.compile_detector_sampler(seed=6).sample(2000, separate_observables=True)
        truth = truth[:, 0].astype(np.uint8)
        for weights, runs in (("noise", 2000), ("run", 100)):
            check = Check(dem, 3.0, weights)
            w = check.explanations(shots[:runs])
            clear = np.abs(np.abs(w[:, 1] - w[:, 0]) - 3.0) > 1e-4
            for answers in (truth, 1 - truth, rng.integers(0, 2, 2000).astype(np.uint8)):
                assert (check(shots[:runs], answers[:runs]) == check.decide(w, answers[:runs]))[clear].all()
        # the same with the noise model itself, for any program that reads one
        judge, w = pymatching.Matching.from_detector_error_model(check_model(dem, 3.0)), []
        for a in (0, 1):                                                                                                 # an edge so heavy that it is never used
            never = pymatching.Matching.from_detector_error_model(check_model(dem, 100.0))
            w.append(never.decode_batch(np.column_stack([shots, np.full(2000, a)]).astype(np.uint8), return_weights=True)[1])
        w = np.array(w).T
        clear = np.abs(np.abs(w[:, 1] - w[:, 0]) - 3.0) > 1e-4
        check = Check(dem, 3.0)
        own = check.explanations(shots)
        sure = np.abs(np.abs(own[:, 1] - own[:, 0]) - 3.0) > 1e-3
        for answers in (truth, 1 - truth):
            overruled = judge.decode_batch(np.column_stack([shots, answers]).astype(np.uint8))[:, 0]
            assert ((answers ^ overruled) == check.decide(w, answers))[clear].all()
            assert ((answers ^ overruled) == check(shots, answers))[sure].all()                                         # the noise model has the edges and the weights of Check


def test_a_lie_is_one_more_fault():
    """equal weights and a margin below one of them: no decoder can spoil a run with fewer than d/2 faults (all sets, d = 3 and 5)"""
    for d in (3, 5):
        check = Check(memory(d, d, 0.003).detector_error_model(decompose_errors=True), 0.9, "equal")
        g = check.graph
        effect = np.asarray(g.H.todense()).T                                                                              # one row for every edge; last column: side 1
        for k in range(1, (d - 1) // 2 + 1):
            events = np.bitwise_xor.reduce(effect[np.array(list(itertools.combinations(range(g.m), k)))], axis=1).astype(np.uint8)
            events[:, -1] ^= 1                                                                                            # the liar shows the other answer
            assert check.one_more_edge.decode_batch(events)[:, 0].all()                                                   # and is always overruled


def test_two_checks():
    """two checks, one inside the other: the fast way against the rule, and nothing that a decoder says counts outside of the runs that are open for both"""
    circuit = memory(5, 5, 0.006, "z")
    shots, truth = circuit.compile_detector_sampler(seed=13).sample(20000, separate_observables=True)
    shots, truth = shots.astype(np.uint8), truth[:, 0].astype(np.uint8)
    two = TwoChecks(circuit.detector_error_model(decompose_errors=True), outer=6.0, inner=2.0)
    w, (D, J) = two.explanations(shots), two.gaps(shots)
    gap = w[:, 1] - w[:, 0]
    near = np.abs(gap) <= 6.0 + 1e-9
    assert 0.02 < near.mean() < 0.98 and np.array_equal(near, np.isfinite(D)) and np.array_equal(near, ~np.isnan(J)) and np.allclose(D[near], gap[near]) and np.array_equal(D[~near] < 0, gap[~near] < 0)
    liar, friend = two(shots, 1 - truth), two(shots, truth)
    both = near & (np.abs(np.nan_to_num(J)) <= 2.0 + 1e-9)
    assert np.array_equal(liar != friend, both) and np.array_equal(liar[both], 1 - truth[both])
    assert np.array_equal(liar[near & ~both], (J[near & ~both] < 0).astype(np.uint8)) and np.array_equal(liar[~near], (gap[~near] < 0).astype(np.uint8))
    one = np.count_nonzero(np.where(near, truth ^ 1, gap < 0) != truth)                # the liar behind the outer check alone
    assert np.count_nonzero(friend != truth) < np.count_nonzero((gap < 0) != truth) < np.count_nonzero(liar != truth) < one
    sign = np.where(near, np.nan_to_num(J) < 0, gap < 0)                              # the sign of J is a better decoder than matching
    assert np.count_nonzero(sign != truth) < np.count_nonzero((gap < 0) != truth)
    two.inner, worst = two.heard_up_to((D, J), truth)                                 # the margin at which a liar errs about as often as matching, found without him
    assert 0 < two.inner < 6 and 0.8 < worst < 1.1 and abs(np.count_nonzero(two.pass_on((D, J), 1 - truth) != truth) / np.count_nonzero((gap < 0) != truth) - worst) < 0.02
    errors = np.count_nonzero((gap < 0) != truth), np.count_nonzero(sign != truth)     # a harder yardstick leaves the liar less room, the judge itself none
    margins = [two.heard_up_to((D, J), truth, yardstick=n)[0] for n in (errors[0], sum(errors) / 2, errors[1])]
    assert abs(margins[0] - two.inner) < 0.05 and margins[0] > margins[1] > margins[2] and 0 <= margins[2] < 0.1


def test_two_checks_with_the_odds():
    """Theorem 7(i) on small random codes, all sets of faults added up: the outer check has a wrong table and sees a part of the events"""
    R = np.random.default_rng(71)
    for _ in range(300):
        n, seen, more = int(R.integers(4, 11)), int(R.integers(1, 4)), int(R.integers(0, 4))
        prob, told, low, high, answer = np.ones(1), np.ones(1), np.zeros(1, int), np.zeros(1, int), np.zeros(1, int)
        for p, q, a, b, c in zip(R.uniform(0.01, 0.45, n), R.uniform(0.01, 0.45, n), R.integers(0, 1 << seen, n), R.integers(0, 1 << more, n), R.integers(0, 2, n)):
            prob, told = np.concatenate((prob * (1 - p), prob * p)), np.concatenate((told * (1 - q), told * q))
            low, high, answer = np.concatenate((low, low ^ a)), np.concatenate((high, high ^ b)), np.concatenate((answer, answer ^ c))
        Z, V = np.zeros((2, 1 << seen, 1 << more)), np.zeros((2, 1 << seen, 1))                         # [right answer, events of the outer check, other events]
        np.add.at(Z, (answer, low, high), prob)
        np.add.at(V, (answer, low, 0), told)
        for G, g in R.uniform(0, 4, (4, 2)):
            insists = V > math.exp(G) * V[::-1]                                                          # the outer check insists on this answer
            wrong = (Z * insists[::-1]).sum()
            worst = wrong + (Z * ~insists.any(axis=0) * (Z <= math.exp(g) * Z[::-1])).sum()              # a wrong answer passes both
            assert worst <= wrong + (1 + math.exp(g)) * Z.min(axis=0).sum() + 1e-12
        assert np.sqrt(Z[0] * Z[1]).sum() <= np.sqrt(Z[0].sum(axis=1) * Z[1].sum(axis=1)).sum() + 1e-12  # more events never raise the overlap of the two answers


def test_two_checks_at_low_noise():
    """what the proof of Theorem 7(iii) asks of the circuits: the other events of a fault lie next to the gap that it crosses, and one step can happen in several ways"""
    sys.path.insert(0, os.path.join(ROOT, "theory"))
    from two_checks_low_noise import look
    for code, basis, share in (("A", "X", 0.18), ("B", "Z", 0.25)):
        seen = set()
        for d, layers in ((3, 3), (3, 5), (5, 5)):
            r, kinds = look(code, basis, d, layers, seen)
            seen |= kinds
            assert r["far"] <= 1 and r["far, stay"] <= 1 and r["span"] <= 2 and r["other"] > share - 1e-3
    from doubtful_sets import run                                                                       # the limit itself at distance 3, from all pairs of faults
    for code, basis, loss in (("A", "X", 1.290), ("B", "Z", 1.274)):
        r = {n: x for n, (x, _) in run(code, basis, 3, 0)["over matching, weights"].items()}
        assert abs(1 / r["best"] - loss) < 1e-3
        assert r["best"] < r["odds, g=1"] < r["odds, g=2"] < r["odds, g=3"] < r["numbers"] and all(r["odds, g=%d" % g] <= (1 + math.exp(g)) * r["best"] for g in (1, 2, 3))


def test_the_running_answer():
    """one more row: whatever a decoder reports, a clear run gets the likelier answer; the worst decoder errs in the same runs as behind the check of the final answer"""
    rng = np.random.default_rng(7)
    for basis, d, rounds in (("z", 3, 10), ("x", 5, 20)):
        circuit = memory(d, rounds, 0.005, basis)
        dem, n = circuit.detector_error_model(decompose_errors=True), 3000
        shots, truth = circuit.compile_detector_sampler(seed=7).sample(n, separate_observables=True)
        truth = truth[:, 0].astype(np.uint8)
        check, running, graph = Check(dem, 3.0), RunningCheck(dem, 3.0, 1.0), Graph(dem)
        w = check.explanations(shots)
        gap, best = np.abs(w[:, 1] - w[:, 0]), (w[:, 1] < w[:, 0]).astype(np.uint8)
        closed, sure = gap > 3.0 + 1e-4, np.abs(gap - 3.0) > 1e-4
        for share in (0.5, 0.1, 0.02):                                                                                   # anything at all
            says = (rng.random((n, running.layers)) < share).astype(np.uint8)
            assert (running(shots, says) == best)[closed].all()
            assert (RunningCheck(dem, 3.0, 0.0)(shots, says) == check(shots, says.sum(axis=1) % 2))[sure].all()                       # step 0: only the final answer counts
        x, _parity = check._events(shots)                                                                                # the worst: the lightest explanation of the wrong answer
        x[:, -1] = 1 - truth
        worst = pymatching.Matching.from_check_matrix(graph.H, weights=graph.w, faults_matrix=running.ends).decode_batch(x)
        assert (worst.sum(axis=1) % 2 == 1 - truth).all()
        assert ((running(shots, worst) != truth) == (check(shots, 1 - truth) != truth))[sure].all()
        # the same with noise models, for any program that reads one
        usual, reports = pymatching.Matching.from_detector_error_model(dem), pymatching.Matching.from_detector_error_model(running_model(dem))
        says = reports.decode_batch(shots)
        assert says.shape[1] == running.layers and (says.sum(axis=1) % 2 == usual.decode_batch(shots)[:, 0]).all()
        never = pymatching.Matching.from_detector_error_model(check_model(dem, 100.0))
        w = np.array([never.decode_batch(np.column_stack([shots, np.full(n, a)]).astype(np.uint8), return_weights=True)[1] for a in (0, 1)]).T
        closed, best = np.abs(w[:, 1] - w[:, 0]) > 3.0 + 1e-3, (w[:, 1] < w[:, 0]).astype(np.uint8)
        judge = pymatching.Matching.from_detector_error_model(check_model(dem, 3.0, step=1.0))
        for says in (reports.decode_batch(shots), rng.integers(0, 2, says.shape)):
            safe = says.sum(axis=1) % 2 ^ judge.decode_batch(np.column_stack([shots, says]).astype(np.uint8))[:, 0]
            assert (safe == best)[closed].all()
            assert np.count_nonzero(safe != running(shots, says)) <= n // 1000                                                         # the edges and weights of RunningCheck: apart from ties the same answers


def test_half_circle():
    """a repetition code with 41 unequal bits, computed exactly: between the closed form and the half circle"""
    q, step = np.random.default_rng(8).uniform(0.05, 0.25, 41), 0.002
    w = np.rint(np.log((1 - q) / q) / step).astype(int)
    law = np.ones(1)                                                                                    # law of D: the sum of +w (right) and -w (wrong)
    for p, k in zip(q, w):
        new = np.zeros(len(law) + 2 * k)
        new[2 * k:] += (1 - p) * law
        new[:len(law)] += p * law
        law = new
    m = len(law) // 2
    right, wrong = np.cumsum(np.r_[0, law[m + 1:]]), np.cumsum(np.r_[0, law[:m][::-1]])
    P, rates = wrong[-1] + law[m] / 2, (0.4, 0.3, 0.2, 0.1)
    got = [(P + p * right - (1 - p) * wrong).min() / P for p in rates]
    for a, lo, hi in zip(got, half_circle(rates, P), half_circle(rates)):
        assert 0.995 * lo <= a <= 1.005 * hi, (got, half_circle(rates, P), half_circle(rates))


def paths(graph):
    """all minimal logical sets: paths from side 0 to side 1 that visit no detector twice"""
    near = [[] for _ in range(graph.n + 2)]
    for e, (a, b) in enumerate(zip(graph.u.tolist(), graph.v.tolist())):
        near[a].append((e, b)); near[b].append((e, a))
    todo = [([e], {b}, b) for e, b in near[graph.n]]
    while todo:
        es, seen, x = todo.pop()
        if x == graph.n + 1:
            yield es
            continue
        todo += [(es + [e], seen | {b}, b) for e, b in near[x] if b not in seen and b != graph.n]


def test_bound_for_every_decoder():
    """Theorem 2 and its corollary against the exact error of the worst decoder"""
    graph = Graph(memory(3, 1, 0.004).detector_error_model(decompose_errors=True))
    prob, least = tables(graph, graph.w)
    L = list(paths(graph))
    for g in (0.0, 1.0, 3.0):
        opened = np.abs(least[0] - least[1]) <= g + 1e-9
        worst = np.where(opened, prob.sum(axis=0), np.where(least[0] < least[1], prob[1], prob[0])).sum()
        total = line = 0.0
        for es in L:
            p, w = graph.p[es], graph.w[es]
            line += math.cosh(g / 2) * np.prod(2 * np.sqrt(p * (1 - p)))
            for m in itertools.product((0, 1), repeat=len(es)):
                m = np.array(m, dtype=bool)
                if w[~m].sum() - w[m].sum() <= g + 1e-9:
                    total += np.prod(p[m])
        assert worst <= total and worst <= line, (g, worst, total, line)


def test_threshold():
    """Theorem 3: one certificate with whole numbers, and the worst decoder sampled behind the check of the theorem"""
    folder = os.path.join(ROOT, "certificates")
    r = subprocess.run([sys.executable, "-I", "-B", os.path.join(folder, "verify.py"), os.path.join(folder, "table_stim_X_0.0020.json")], capture_output=True, text=True)
    assert r.returncode == 0 and "inequalities hold" in r.stdout, r.stderr
    for basis in "xz":
        circuit = memory(5, 5, 0.002, basis)
        check = Check(circuit.detector_error_model(decompose_errors=True), 3.0, weights=certified_weights(circuit, 0.002))
        c = certificate("stim", basis.upper(), 0.002)
        assert set(np.rint(1000 * check.weights).astype(int)) == set(c["weights"] + c["side_weights"])     # six directions and two sides
        shots, truth = circuit.compile_detector_sampler(seed=5).sample(20000, separate_observables=True)
        liar = 1 - truth[:, 0].astype(np.uint8)
        assert np.mean(check(shots, liar) != truth[:, 0]) < bound(5, 6, 0.002)


def test_grid_certificates():
    """Theorem 8: one of the certificates with whole numbers, the formula, and the circuit of a CNOT gate made of joint measurements"""
    folder = os.path.join(ROOT, "certificates")
    code = "import sys; sys.path.insert(0, sys.argv[1]); import verify_grid as V; V.check(sys.argv[2])"
    r = subprocess.run([sys.executable, "-I", "-B", "-c", code, folder, os.path.join(folder, "grid", "grid_0_across_0.0005.json")], capture_output=True, text=True)
    assert r.returncode == 0 and "inequalities hold" in r.stdout, r.stderr
    r = subprocess.run([sys.executable, "-B", os.path.join(folder, "patch_grid.py")], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.count("the parity of") == 8, r.stderr
    d = 43
    assert grid_bound(d, 1000, 1000 * d, 0.001, d) < 1000 * 1000 * d * 1e-12 < grid_bound(d - 2, 1000, 1000 * (d - 2), 0.001, d - 2)      # below 1e-12 for a patch and a round from here on
    assert grid_bound(9, 4, 40, 0.003, 9) is None and grid_bound(21, 4, 100, 0.001, 7) > grid_bound(21, 4, 100, 0.001, 21)


def test_joint_certificates():
    """Joint measurements (Theorem S5 of the extended version, S2 of the paper): the certificates for one noise with whole numbers, and the bound against the sums over the list of given circuits"""
    folder = os.path.join(ROOT, "certificates")
    r = subprocess.run([sys.executable, "-I", "-B", os.path.join(folder, "verify_joint.py"), os.path.join(folder, "joint"), "0.0010"], capture_output=True, text=True)
    assert r.returncode == 0 and "all hold" in r.stdout, r.stderr
    rows = [x for x in json.load(open(os.path.join(ROOT, "processors", "joint_read.json"))) if x["what"] in ("outcome", "patch") and "both" not in x and x["d"] >= 5]
    assert {x["what"] for x in rows} == {"outcome", "patch"}
    for x in rows:
        d = x["d"]
        assert x["list"][x["margins"].index(3.0)] < joint_bound(d, 2, 3 * d, x["p"], joined=d, joinings=1)
    d = 41
    assert joint_bound(d, 1000, 1000 * d, 0.001, joined=d, joinings=500) < 1000 * 1000 * d * 1e-12                       # a long row: below 1e-12 for a patch and a round
    assert joint_bound(d, 2, 3 * d, 0.001, joined=5, joinings=1) > joint_bound(d, 2, 3 * d, 0.001, joined=d, joinings=1) and joint_bound(9, 2, 27, 0.003, joined=9, joinings=1) is None


def test_lengths():
    """Theorem S7: independent places, predicted exactly from two lengths"""
    rng = np.random.default_rng(2)
    place = rng.normal(8, 4, (400000, 6))

    def run(k):
        x = place[:, :k]
        i = np.abs(x).argmin(axis=1)
        return np.abs(x[np.arange(len(x)), i]) * np.sign(x).prod(axis=1)
    said, seen = Lengths((0, 1, 2)).add(1, run(1)).add(2, run(2)).predict(6), curves(run(6), (1, 2))
    assert abs(said["reference"] / seen["reference"] - 1) < 0.03
    assert abs(said["worst"][2] / seen["worst"][1] - 1) < 0.03 and abs(said["all-knowing"][2] / seen["all-knowing"][1] - 1) < 0.05


def test_critical_runs():
    """a file of critical runs gives the error of a decoder behind the check as counting in all runs does"""
    circuit = memory(3, 3, 0.01)
    shots, truth = circuit.compile_detector_sampler(seed=3).sample(60000, separate_observables=True)
    truth = truth[:, 0].astype(np.uint8)
    check = Check(circuit.detector_error_model(decompose_errors=True), 3.0)
    D = check.doubt(check.explanations(shots), truth)
    answers = np.random.default_rng(5).integers(0, 2, len(truth)).astype(np.uint8)
    keep = D <= 3.0
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "runs.npz")
        np.savez_compressed(path, point=json.dumps({"distance": 3}), circuit=np.frombuffer(str(circuit).encode(), dtype=np.uint8), margin=3.0, W=keep.mean(), W_error=0.0, truth=truth[keep], gap=D[keep],
                            detectors=circuit.num_detectors, events=np.packbits(shots[keep], axis=1), check_weights=check.weights, names=np.array(["none"]), wrong=np.zeros((keep.sum(), 1), dtype=np.uint8))
        runs = CriticalRuns(path)
    assert np.array_equal(runs.events, shots[keep]) and runs.circuit == circuit
    for g in (1.0, 3.0):
        guard = runs.check(g)
        counted = np.count_nonzero(guard(shots, answers) != truth) / len(truth)
        rate, low, high = runs.error(answers[keep], g)
        assert abs(rate - counted) < 1e-12 and low < rate < high and runs.all_knowing(g)[0] <= rate <= runs.worst(g)[0]
        assert np.array_equal(guard(runs.events, answers[keep]) != runs.truth, runs.final(answers[keep], g))
    assert abs(runs.reference()[0] - (np.count_nonzero(D < 0) + 0.5 * np.count_nonzero(D == 0)) / len(D)) < 1e-12


def test_answers():
    """what a decoder hands in: one bit for every run is taken, anything else is refused and not rounded"""
    good = np.array([0, 1, 1, 0])
    for a in (good, good.tolist(), good.astype(bool), good.astype(float), good[:, None]):
        assert np.array_equal(bits(a, 4), good)
    for a, error in ((None, TypeError), (["0", "1", "1", "0"], TypeError), ([0.9, 0.1, 1, 0], ValueError), ([-1, 1, 1, -1], ValueError), ([np.nan] * 4, ValueError), (0, ValueError), ([0, 1], ValueError),
                     (np.zeros((4, 2)), ValueError)):
        try:
            bits(a, 4)
        except error:
            continue
        raise AssertionError("taken: %s" % (a,))


def test_ties():
    """a gap that equals the margin is open in every form of the check, although PyMatching rounds its weights (circuit A, where one critical run in five has such a gap)"""
    runs = CriticalRuns(os.path.join(ROOT, "critical_runs", "A_X_d05_p01.npz"))
    check, liar = runs.check(), 1 - runs.truth
    assert np.count_nonzero(np.abs(runs.gap) == 3.0) > 500
    assert runs.final(liar).all() and (check(runs.events, liar) != runs.truth).all() and (check.decide(check.explanations(runs.events), liar) != runs.truth).all()


def test_drawing():
    """critical runs drawn here with the margin 9 against those of the collection, drawn with 3 (circuit B, distance 5): the same probability of a critical run, and two checks hold a liar better than one"""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "new.npz")
        subprocess.run([sys.executable, "-B", os.path.join(ROOT, "examples", "12_draw_critical_runs.py"), "B", "5", "0.001", "9", "40000", path], check=True, stdout=subprocess.DEVNULL)
        new, old = CriticalRuns(path), CriticalRuns(os.path.join(ROOT, "critical_runs", "B_Z_d05_p01.npz"))
        k = np.count_nonzero(new.gap <= 3)
        assert k > 1000 and abs(new.worst(3.0)[0] / old.worst()[0] - 1) < 4 * math.hypot(1 / math.sqrt(k), old.W_error)
        assert new.worst(9.0, inner=3.0)[2] < new.worst(3.0)[1] and new.all_knowing(9.0, inner=3.0)[2] < new.all_knowing(3.0)[1]


def test_joint_measurement():
    """the outcome of a joint measurement of two logical qubits by lattice surgery: distance, the worst decoder behind the check, drawn against counted runs"""
    sys.path.insert(0, os.environ.get("UNTRUSTED_RUNS", os.path.join(ROOT, "runs")))
    import joint_measurement as JM
    circuit = JM.circuit(3, 0.004)
    one = "\n".join(x for x in str(circuit).split("\n") if "OBSERVABLE_INCLUDE" not in x or "(0)" in x)
    assert len(stim.Circuit(one).shortest_graphlike_error(canonicalize_circuit_errors=True)) == 3
    check = Check(circuit.detector_error_model(decompose_errors=True), margin=3.0, observable=0)
    shots, bits = circuit.compile_detector_sampler(seed=4).sample(20000, separate_observables=True)
    truth = bits[:, 0].astype(np.uint8)
    D = Check.doubt(check.explanations(shots), truth)
    assert (check(shots, 1 - truth) != truth).sum() == (D <= 3.0).sum() and (check(shots, truth) != truth).sum() == (D < -3.0).sum()
    drawn, counted = JM.reading([JM._draw(({"d": 3, "p": 0.002, "G": 4.0}, 5, 30000, 60))]), JM.reading([JM._count(({"d": 3, "p": 0.002}, 6, 200000))])
    assert abs(drawn["P"] - counted["P"]) < 4 * np.hypot(drawn["P.se"], counted["P.se"])
    assert abs(drawn["mean"][5] - counted["mean"][5]) < 4 * np.hypot(drawn["mean.se"][5], counted["mean.se"][5])


def test_best_possible():
    """the exact odds against the probability of every record (distance 3, two rounds: 65,536 records with either answer); left out if numba is not there"""
    try:
        import numba  # noqa: F401
    except ImportError:
        return
    from untrusted.limit import BestPossible, _programs
    decoder = BestPossible(memory(3, 2, 0.02, "z"))
    law = _programs()[1].law_of_all(decoder.full)
    records = np.random.default_rng(3).choice(law.shape[1], size=400, p=law.sum(axis=0) / law.sum())
    events = (records[:, None] >> np.arange(decoder.full.nd)) & 1
    L = np.log(law[0] / law[1])[records]
    assert abs(law.sum() - 1) < 1e-9 and np.abs(decoder.odds(events) - L).max() < 0.05 and np.array_equal(decoder(events), L < 0)


def test_failures_tell_the_limit():
    """the errors of the best possible decoder from the failures of another one, against the law of all records (distance 3, two rounds); left out if numba is not there"""
    try:
        import numba  # noqa: F401
    except ImportError:
        return
    from untrusted.limit import BestPossible, _programs
    circuit = memory(3, 2, 0.02, "z")
    decoder = BestPossible(circuit)
    law = _programs()[1].law_of_all(decoder.full)
    records = np.arange(law.shape[1])
    events = ((records[:, None] >> np.arange(decoder.full.nd)) & 1).astype(np.uint8)
    judge = pymatching.Matching.from_detector_error_model(circuit.detector_error_model(decompose_errors=True))
    rng = np.random.default_rng(5)
    for answers in (judge.decode_batch(events)[:, 0], np.zeros(len(records), dtype=np.uint8)):   # matching, and a decoder that always says 0
        lost = law[1 - answers.astype(int), records]                                  # the chance that the record comes and the answer is wrong
        k = rng.choice(len(records), size=600, p=lost / lost.sum())
        left, error = decoder.left(events[k], 1 - answers[k])
        assert abs(left - law.min(axis=0).sum() / lost.sum()) < 4 * error + 0.002 and 0 < error < 0.021


def test_sums_by_chance():
    """the sums by chance against the probability of every record (distance 3, two rounds), and against wide cuts in a longer experiment (distance 3, 12 rounds); left out if numba is not there"""
    try:
        import numba  # noqa: F401
    except ImportError:
        return
    from untrusted.limit import BestPossible, _programs
    F = _programs()[1]
    import fair_sweep
    decoder = BestPossible(memory(3, 2, 0.02, "z"))
    law = F.law_of_all(decoder.full)
    records = np.random.default_rng(8).choice(law.shape[1], size=40, p=law.sum(axis=0) / law.sum())
    events = ((records[:, None] >> np.arange(decoder.full.nd)) & 1).astype(np.uint8)
    odds = lambda D, X: (lambda m: m[:, 0] - m[:, 1])(fair_sweep.ln_mean(fair_sweep.fair(D.full, np.ascontiguousarray(X), seed=2, steps=2000)[0], axis=1))
    assert np.abs(odds(decoder, events) - np.log(law[0] / law[1])[records]).max() < 0.3
    circuit = memory(3, 12, 0.008, "z")
    long_, events = BestPossible(circuit), circuit.compile_detector_sampler(seed=3).sample(30).astype(np.uint8)
    off = odds(long_, events) - long_.odds(events)
    assert abs(off.mean()) < 0.1 and np.sqrt((off ** 2).mean()) < 0.4


def test_wrong_input_is_refused():
    """the limit asks for one right answer for each run, and for at least one run"""
    try:
        import numba  # noqa: F401
    except ImportError:
        return
    from untrusted.limit import BestPossible
    circuit = memory(3, 2, 0.02, "z")
    decoder, events = BestPossible(circuit), circuit.compile_detector_sampler(seed=5).sample(6)
    for bad in ((events, np.zeros(5)), (events, np.zeros(1)), (events[:0], np.zeros(0)), (events, np.full(6, 0.4))):
        try:
            decoder.left(*bad)
        except ValueError:
            continue
        raise AssertionError("accepted: %s events, %s answers" % (bad[0].shape, bad[1].shape))


def test_ties_tell_the_loss():
    """the loss of matching from its ties and from its failures (distance 5, 0.4 %), without and with the truth; left out if numba is not there"""
    try:
        import numba  # noqa: F401
    except ImportError:
        return
    from untrusted.limit import BestPossible
    circuit = memory(5, 5, 0.004, "z")
    decoder = BestPossible(circuit)
    events, truth = circuit.compile_detector_sampler(seed=11).sample(60000, separate_observables=True)
    events, truth = events.astype(np.uint8), truth[:, 0]
    X = events[:, decoder.gap.bit]
    D = decoder._both(X) * np.where((X @ decoder.gap.parity) & 1, -1.0, 1.0)                # positive: the bit is 0
    ties, lost = np.flatnonzero(np.abs(D) < 0.3)[:400], np.flatnonzero((D < 0) != truth)[:400]
    loss, error = decoder.loss_from_ties(events[ties], D[ties])
    left, other = decoder.left(events[lost], truth[lost])
    assert len(ties) > 100 and len(lost) > 100 and loss > 1.3 and abs(math.log(loss * left)) < 0.08 + 3 * math.hypot(error / loss, other / left)


def test_law():
    """a normal law with the mirror symmetry: closed form exact, odds of all open runs near the square root of those at the edge"""
    s = 5.0
    D = np.random.default_rng(4).normal(s * s / 2, s, 2000000)
    c = curves(D, (1, 2, 3))
    worst, best = closed_form(c["reference"], (1, 2, 3))
    assert np.allclose(c["worst"], worst, rtol=0.02) and np.allclose(c["all-knowing"], best, rtol=0.05)
    edge, all_ = edge_and_average(D, 2.0)
    assert abs(all_ / math.sqrt(edge) - 1) < 0.05
    assert np.allclose(one_more_qubit(D, (0.3, 0.1)), half_circle((0.3, 0.1), c["reference"]), rtol=0.01)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("passed:", (f.__doc__ or name).splitlines()[0])
