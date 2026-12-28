<div align="center">

# Guaranteed logical error rates for untrusted decoders in quantum error correction

**Nicolás Bonilla Vargas**<br>
Universidad Nacional de Colombia, Bogotá, Colombia · SRH University, Munich, Germany · Daita AI, Munich, Germany

[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b.svg)](paper/main.pdf)
[![Supplemental Material](https://img.shields.io/badge/supplement-PDF-b31b1b.svg)](paper/supplement.pdf)
[![Extended version](https://img.shields.io/badge/extended_version-PDF-b31b1b.svg)](paper/extended/main.pdf)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25693095.svg)](https://doi.org/10.5281/zenodo.25693095)
[![Lean 4](https://img.shields.io/badge/proofs-Lean%204-5e4fa2.svg)](lean/README.md)
[![Code: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)
[![Paper and data: CC BY 4.0](https://img.shields.io/badge/paper%2C%20data-CC--BY--4.0-lightgrey.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](requirements.txt)

[Test your decoder](#test-your-decoder-in-a-minute) · [Guard a decoder](#guard-a-decoder-in-five-lines) · [Two checks](#two-checks-trust-nobody-and-still-beat-matching) · [The best possible decoder](#how-far-is-a-decoder-from-the-best-possible-one) · [What the paper says](#what-the-paper-says) · [Proofs](#check-the-proofs) · [Reproduce](#reproduce-the-numbers-of-the-paper) · [Cite](#cite)

</div>

Fault-tolerant quantum computation allows at most one logical error in 10¹² rounds of quantum error correction. Neural network decoders are among the most accurate, and **no test with fewer than about 10¹² questions can show that one of them is that good**: *N* questions to a decoder
about which nothing is known cannot exclude an error rate of about 1/*N*, whatever questions are chosen (Theorem 1).

A check of **one more edge in the decoding graph** changes this. It lets the decoder decide where the best explanations for the two answers are nearly equally good, and takes the better one elsewhere. Behind it a decoder can do
harm only in a few **critical runs**, and for a given noise model those can be listed, bounded, and drawn one by one. Ten thousand of them test any decoder within a few per cent, whether it errs once in 10³ runs or once in 10¹⁶.

- **A guarantee for every decoder, even a malicious one.** The sum over the list bounds the error rate behind the check: at 0.1 % simulated circuit noise it is below 10⁻¹² per round from distance 27 on for a surface-code memory and from 43 on for long circuits of CNOT gates.
- **A test at any error rate.** Every critical run is drawn with its exact probability. The runs are in this repository, and a program draws new ones: [test your decoder](#test-your-decoder-in-a-minute).
- **A law for the price of distrust.** With the margin 3 a liar makes in large codes about 4 times the errors of matching, whatever the distance, and a decoder that is told the right answer about 4 times fewer. We prove the law for codes that are long in one direction, and in recorded runs of four processors the odds of the doubtful runs follow it.
- **A second check that turns the price into a gain.** In simulated noise of 0.05 and 0.1 % that the checks know even the worst decoder behind [both](#two-checks-trust-nobody-and-still-beat-matching) errs less often than matching at every distance from 9 to 25 that we drew, and the gain grows with the distance. With a slower second check it beats even *correlated* matching, a harder standard, also in recorded runs of a processor.

The guarantee and the test are as good as the noise model. The law and the rule for two checks can be tried on a machine by counting.

<p align="center"><img src="docs/img/fig_critical.png" width="920" alt="A decoder that may be anything is followed by a check; the probability of critical runs for distances up to 31; questions that a test needs with and without the check"></p>

## Test your decoder in a minute

```bash
git clone https://github.com/nicolasbonilla/untrusted-decoders.git
cd untrusted-decoders
pip install -r requirements.txt                              # numpy, scipy, stim, pymatching

python examples/08_test_your_decoder.py                      # correlated matching, as an example
python examples/08_test_your_decoder.py my_module:my_decoder # yours
```

`my_decoder(circuit, events)` gets a `stim.Circuit` and an array of events and returns one bit for each run. That is all we ask of it: no weights, no source, no training data. The folder [`critical_runs/`](critical_runs/) holds the
questions, 210,000 runs of two circuits of the rotated surface code (A: the one of the released networks below; B: the standard one that Stim generates) at distances 5 to 25, ten thousand for each of 21 experiments, with their right answers, the error rate of matching on the same runs, and what the worst and an all-knowing decoder can do:

```python
from untrusted import CriticalRuns

runs = CriticalRuns("critical_runs/A_X_d13_p01.npz")
# error rate behind the check, with 95 % limits
rate, low, high = runs.error(my_decoder(runs.circuit, runs.events))
```

The limits hold for a decoder that was fixed before it saw these files. Do not train or tune on them. For a decoder that may have seen them, and for another distance, noise or margin, draw new runs; no failure is needed for that:

```bash
# circuit, distance, noise, margin, number of runs, file
python examples/12_draw_critical_runs.py A 13 0.001 3 10000 my_runs.npz
```

All 21 experiments take about two minutes with correlated matching, down to an error rate of 4·10⁻¹⁵. Failures of a whole memory experiment with *d* rounds, circuit A, noise 0.1 %, from all critical runs of the paper (176,061 at distance 21, more at the others; the files in this folder are samples of them, so that the program gives slightly other numbers):

| behind the check | distance 5 | distance 9 | distance 13 | distance 17 | distance 21 |
|---|---:|---:|---:|---:|---:|
| *the worst decoder that is possible* | 1.3·10⁻³ | 2.8·10⁻⁵ | 4.3·10⁻⁷ | 5.8·10⁻⁹ | 7.4·10⁻¹¹ |
| **matching, the reference** | 2.3·10⁻⁴ | 5.9·10⁻⁶ | 9.7·10⁻⁸ | 1.4·10⁻⁹ | 1.7·10⁻¹¹ |
| released network Fast | 1.6·10⁻⁴ | 3.8·10⁻⁶ | 4.5·10⁻⁸ | 5.3·10⁻¹⁰ | 5.9·10⁻¹² |
| released network Accurate | 1.4·10⁻⁴ | 2.5·10⁻⁶ | 3.7·10⁻⁸ | 4.5·10⁻¹⁰ | 4.9·10⁻¹² |
| correlated matching | 1.5·10⁻⁴ | 1.9·10⁻⁶ | 2.4·10⁻⁸ | 3.1·10⁻¹⁰ | 3.9·10⁻¹² |
| *a decoder that is told the right answer* | 7.0·10⁻⁵ | 1.3·10⁻⁶ | 2.1·10⁻⁸ | 3.0·10⁻¹⁰ | 3.9·10⁻¹² |

The two networks are [NVIDIA's open pre-decoders](https://arxiv.org/abs/2604.12841) in front of matching, run as their public program runs them. Their weights are not part of this repository.

## Guard a decoder in five lines

```python
from untrusted import Check

# any Stim circuit with a decoding graph
check = Check(circuit.detector_error_model(decompose_errors=True), margin=3.0)
# answers of ANY decoder, one bit for each run
safe = check(shots, answers)
```

`python examples/01_guard_a_decoder.py` does this with four decoders that nobody should trust. Wrong answers in 40,000 runs, circuit noise 0.5 %, alone and behind the check:

| decoder | distance 3 | distance 5 | distance 7 |
|---|---:|---:|---:|
| a coin | 19882 → 1892 | 19788 → 1211 | 19951 → **618** |
| a liar, who knows the right answer and gives the other one | 40000 → 3253 | 40000 → 2317 | 40000 → **1146** |
| matching that never sees the last layer of events | 3510 → 1480 | 6610 → 891 | 9969 → **498** |
| matching with a mistake in its table | 3284 → 1473 | 3997 → 1018 | 6907 → **552** |
| *matching, the reference* | *1241* | *646* | *323* |

Alone, the decoder with missing input gets worse as the code grows. Behind the check it gets better, and so does the liar.

You do not need this package either. If the decoder is one more qubit, then in the decoding graph it is **one more edge**. Turn the logical bit of your noise model into one more
detector, add one fault that flips this detector alone, and give the usual matching program the answer of the untrusted decoder as the last event:

```python
import numpy as np, pymatching
from untrusted import check_model

# `model`: the detector error model that you already use
judge = pymatching.Matching.from_detector_error_model(check_model(model, margin=3.0))
# the answers of ANY decoder are the last event
overruled = judge.decode_batch(np.column_stack([shots, answers]))[:, 0]
safe = answers ^ overruled
```

One matching for each run, not two, and the same answer as the rule with two, ties aside, in every run that we compared (12 million answers on the graph of `Check`, distances 3 to 21, and 290,000 through the noise model, distances 3 to 13). The recipe works for every program that reads a noise model, not only for matching.
To the matching a lie is one more fault, no worse than the others. The 1591 published sets of 3 to 8 faults on which two released networks fail
([certified test cases](https://github.com/nicolasbonilla/certified-test-cases-qec-decoders), distances 9 to 21) are all corrected if all edges weigh the same and the new one weighs less.
With the margin 3 and weights from the noise the check corrects 1565 of them (weights for 0.1 % noise) or 1400 (for 0.6 %); the others are runs in which both answers are nearly equally likely.

## Two checks: trust nobody, and still beat matching

Behind one check the worst decoder errs about four times as often as matching. The second check looks at both kinds of detectors (the gap of correlated matching, margin 3) and sits inside the first one, whose margin can then be wide (9). The first one
carries a bound for every decoder; it is the closed bound of [`untrusted/guarantee.py`](untrusted/guarantee.py) if its weights are those of the certificate, `weights=certified_weights(circuit, p)`. Errors over those of matching, circuit A with *d* rounds, noise 0.1 %, from critical runs:

| behind two checks | distance 5 | distance 9 | distance 13 | distance 17 | distance 21 | distance 25 |
|---|---:|---:|---:|---:|---:|---:|
| *the worst decoder that is possible* | 2.31 | **0.73** | **0.25** | **0.095** | **0.044** | **0.021** |
| correlated matching | 0.61 | 0.19 | 0.066 | 0.030 | 0.019 | 0.015 |
| *the sign of the joint gap, without any check* | 0.50 | 0.17 | 0.057 | 0.019 | 0.008 | 0.002 |
| *a decoder that is told the right answer* | 0.13 | 0.041 | 0.022 | 0.016 | 0.014 | 0.014 |

Even the worst decoder makes fewer errors than matching from distance 9 on, by a factor that grows with the distance: 3 to 4 at distance 13 and 19 to 23 at 21 (0.1 %, two circuits), 47 to 50 at 25 (0.1 and 0.05 %, one circuit). Up to distance 15 it still costs a factor of four to five (about nine at 25), but now against the joint gap, a better judge than matching. The two prices simply add up: with *P* the error rate of matching and *P*<sub>J</sub> that of the sign of the joint gap, the worst decoder behind margins *G* and *g* makes about *e*<sup>*g*/2</sup> *P*<sub>J</sub> + *e*<sup>−*G*/2</sup> *P* errors, within 10 % at all 44 points that we drew (*G* = 9, *g* = 3), and nothing in this is fitted. Behind the two checks no real decoder reaches the last line: the best possible one, which sees only the events, makes 0.035 at distance 13. At distance 25 the checks themselves make most of the errors that are left, and it hardly matters any more who decides. In small codes, below
distance 9, matching alone is safer than a bad decoder behind the margins 9 and 3. On recorded runs of a superconducting processor at distance 7 the worst decoder makes 0.88 to 0.92 of the errors of matching behind the margins 9 and 1, and about twice as many behind 9 and 3. In qubits: for one error in 10¹² rounds at 0.05 % noise, a code with the *worst* decoder behind one check needs 13 % more qubits than a code with matching, and with the worst decoder behind both checks 16 % fewer.

```python
from untrusted import TwoChecks

two = TwoChecks(circuit.detector_error_model(decompose_errors=True), outer=9.0, inner=3.0)
safe = two(shots, answers)            # answers of ANY decoder
```

**Which inner margin?** If the inner judge errs *r* times less often than matching, set it to 2 ln *r*, which lets any decoder speak up to odds of *r*². The worst one then errs about as often as matching (Eq. (13) of the paper): this is the point of break-even, so stay below it. It erred at most 2 % more often in all 44 simulated cases up to distance 25, and 4 to 11 % less often than matching with fixed weights in recorded runs of a superconducting processor at distances 5 and 7. At the noise of present machines, 0.3 to 0.5 %, the rule had been written down before the runs: there the worst decoder made 0.77 to 0.99 times the errors of matching at all 28 points from distance 7 to 13. No decoder is needed to find this margin, only runs with known answers:

```python
margin, worst = two.heard_up_to(two.gaps(shots), truth)      # worst: errors of the worst decoder over those of matching
```

The yardstick need not be matching, and the inner judge need not be the joint gap. Here the odds from all explanations judge the runs in which the joint gap is in doubt, too, and the worst decoder is held to correlated matching:

```python
import numpy as np
from untrusted.limit import BestPossible                       # needs numba

D, J = two.gaps(shots)
# where the joint gap is small the odds decide; at larger distances they take seconds for a run
k = np.abs(J) <= 4
J[k] = BestPossible(circuit).odds(shots[k])
margin, worst = two.heard_up_to((D, J), truth, yardstick=errors_of_correlated_matching)
```

Judged in this way even the worst decoder errs less often than correlated matching, in all 33 simulated cases up to distance 15, by counting on the test on which the best published decoders are compared (1809 errors in 5.60 million runs at distance 11, where correlated matching makes about 2181) and, by 1 to 6 %, in five sets of recorded runs at distances 5 and 7. The odds take seconds for a run, but they are needed only where both gaps are in doubt: at 0.1 % noise in one experiment of 11 000 at distance 7 and of 27 million at distance 13.

<p align="center"><img src="docs/img/fig_trust.png" width="480" alt="Errors of the worst decoder over those of matching against the lead r of the inner judge, if it is heard up to odds of r, r squared and r cubed: below one, one, and above one; 44 simulated cases and recorded runs of a processor"></p>

`python examples/11_two_checks.py` counts it on ordinary runs, with a liar, a coin and correlated matching. The public files of critical runs hold the margin 3; for two checks draw runs with the margin 9 (`examples/12_draw_critical_runs.py`) and ask
`runs.error(answers, inner=3.0)`.

## Not only memories: joint measurements and CNOT gates

A computation has to act on its qubits. The elementary operation between two surface-code qubits is a joint measurement by lattice surgery, and its outcome is one more bit whose events are the ends of chains between two sides.
A chain of faults that crosses the seam in time spoils it, an error that no memory has. The check needs no change; `observable=0` asks for the bit:

```
$ python examples/13_two_logical_qubits.py
circuit noise 0.3 %, 100000 joint measurements of two logical qubits

wrong outcomes over those of matching           distance 3  distance 5
a liar, alone                                         43.2        94.5
a liar, behind one check                              3.37        3.73
a liar, behind both                                   2.96        2.29
correlated matching, alone                            1.02       0.599
correlated matching, behind one check                 0.86       0.605
correlated matching, behind both                     0.958       0.584
matching: wrong outcomes counted                      2314        1058
```

The bound for every decoder holds here too, for all outcomes and final bits of a whole row of patches at once, however often neighbours are joined (three rounds or more each time), up to 0.25 % noise: Theorem S2 of the Supplemental Material, `joint_bound` in
[`untrusted/guarantee.py`](untrusted/guarantee.py). **It also holds for whole circuits of CNOT gates**, run by joining patches on a grid in both bases. With margin 3, joinings of d rounds and computations of 10 d rounds or more the probability that any parity of the outcomes
that is fixed without noise comes out wrong stays below 10⁻¹² for every patch and round from distance 43 on at 0.1 % noise and from 29 on at 0.05 %, whatever decoders are used: Theorem 8, `grid_bound`.

For a joint measurement the price is that of a memory: on critical runs at 0.1 % noise the worst decoder behind one check (margin 3) makes 3.1, 3.5, 3.7 and 3.8 times the errors of matching at distances 5, 7, 9
and 11. Behind both checks (margins 9 and 3) it makes 0.73 and 0.45 times as many at 9 and 11 (`processors/joint_read.json`).

## How far is a decoder from the best possible one?

*This part belongs to the [extended version](paper/extended/main.pdf) of the paper.*

For a critical run the exact odds of the two answers can be computed from *all* explanations of its events. So the error rate of the best decoder that is possible can be measured where errors are far too rare to count, and
every other decoder can be compared with it.

<p align="center"><img src="docs/img/fig_limit.png" width="920" alt="Errors of matching, correlated matching and the joint gap over those of the best possible decoder, against the distance, at 0.1 percent noise; the most accurate published decoders on their own test; the loss of a decoder told by its ties"></p>

Matching of one kind of detectors loses more with every step in the distance, matching with correlations and the sign of the joint gap much less. Errors over those of the best possible decoder, circuit A, noise 0.1 %:

| | distance 5 | distance 7 | distance 9 | distance 11 | distance 13 | distance 15 |
|---|---:|---:|---:|---:|---:|---:|
| matching | 2.51 | 5.20 | 10.7 | 21.7 | 43.6 | 87.3 |
| correlated matching | 1.61 | 1.91 | 2.17 | 2.56 | 2.97 | 3.33 |
| sign of the joint gap | 1.26 | 1.51 | 1.78 | 2.10 | 2.47 | 2.95 |
| [Tesseract](https://arxiv.org/abs/2503.10988), a public search for the most likely faults | 1.02 | 1.03 | 1.05 | 1.09 | 1.10 | |

That is all there is to gain with this circuit and this noise, for networks too. In qubits it is less than it seems: for one error in 10¹² rounds at 0.05 % noise, with the distance read as a continuous number, the best possible decoder needs 336 qubits for a logical one, correlated matching 372 and matching 485.
**A better decoder can still save about a tenth of the qubits against correlated matching** in this circuit at 0.05 % noise, and no more (`processors/qubits.json`). Behind the search decoder stands no count: its answers were judged on critical runs with exact odds (`processors/search_read.json`). At distance 15 and 0.05 % noise it errs 1.09(3) times as often as the best possible decoder, once in 3·10¹² runs.

**How near are the most accurate published decoders?** They are [compared](https://arxiv.org/abs/2512.07737) on one test: 120 rounds, noise SI1000 of 0.15 %. The failures of matching on this test give its limit, for every decoder that sees the same events. Published errors for one round over those of the best possible decoder (standard errors in brackets):

| | distance 3 | 5 | 7 | 9 | 11 |
|---|---:|---:|---:|---:|---:|
| matching | 1.61(1) | 2.58(2) | 4.29(7) |  | 12.0(3) |
| matching with correlations | 1.57(1) | 1.44(1) | 1.61(3) |  | 2.17(6) |
| Libra | 1.01(1) | 1.03(1) | 1.04(2) |  | 1.13(4) |
| AlphaQubit 2 | 1.00(1) | 1.02(1) | 1.03(2) | 1.04(3) | 1.14(4) |

The brackets hold the statistical error. As far as four tests can tell (Supplemental Material of the extended version, Sec. S5), the calculation behind the limit loses no more than a few per cent; at distance 11 the outcomes of 5.9 million runs fit best with a limit that is 3 % higher and allow a limit that is 5 % higher at most; then the two losses would be 1.08 and 1.07. At distance 9 only AlphaQubit 2 has a published value.

Within the errors, what matching loses is an exponential of the distance (odd distances from 5 to 15), and the lines of all noise rates and both circuits begin near the same place:

<p align="center"><img src="docs/img/fig_lines.png" width="920" alt="Left: errors of matching over those of the best possible decoder, five straight lines on a logarithmic scale that begin near distance 2.4; right: the part of the way to the best possible decoder that the joint gap covers, one number for each noise rate"></p>

The tool works for any Stim circuit of a surface-code memory. It asks for the exact odds only in the few runs that are in doubt:

```python
from untrusted.limit import BestPossible

decoder = BestPossible(circuit)       # needs numba: pip install -r requirements-all.txt
answers = decoder(events)             # the best answer for the noise of `circuit`, up to its cuts
L = decoder.odds(events)              # ln Pr(bit = 0 | events) / Pr(bit = 1 | events)
```

At distance 13 its two thresholds cost up to 9 and 11 %. If you train a network, the odds `L` are a target to learn from.

**The failures of a decoder tell how far it is from this limit**, and nothing else is needed: no run that it got right, no margin, no knowledge about it. If *L* is the odds (logarithm) for the right answer of a run that it got wrong, then
P(best) / P(decoder) is the mean of min(1, *e*<sup>−*L*</sup>) over its failures, for every decoder. Two decoders, one limit:

```
$ python examples/10_failures_tell_the_limit.py
distance 5, 5 rounds, circuit noise 0.3 %, 200000 runs
decoder                 failures   error rate   times the best one's       so the limit is at
matching                     637    3.185e-03            1.95 +- 0.07          1.63e-03 +- 9e-05
correlated matching          488    2.440e-03            1.44 +- 0.04          1.69e-03 +- 9e-05
```

`python examples/09_best_possible_decoder.py 5 0.003 200000` compares it with matching and correlated matching on ordinary runs, here with noise of 0.3 %:

| | runs | matching | correlated matching | sign of the joint gap | **best possible** |
|---|---:|---:|---:|---:|---:|
| distance 5 | 200,000 | 634 errors | 488 | 411 | **350** |
| distance 7 | 100,000 | 124 errors | 84 | 57 | **39** |

(Matching has 634 errors here and 637 in the example above, on the same runs: PyMatching reads a few parts of faults as separate edges, so that some weights differ slightly.)

## What the paper says

The [paper](paper/main.pdf) keeps to the guarantee, the test, the price and the two checks. Its [extended version](paper/extended/main.pdf), with a [Supplemental Material](paper/extended/supplement.pdf) of its own, holds what the paper leaves out: how far matching, its relatives and the most accurate published decoders are from the best possible one, the proofs of the law for concatenated codes and for square codes at vanishing noise, and long runs that are checked round by round. Theorems 1 to 8 have the same numbers in both.

**1. A black box cannot be tested with few questions.** *N* questions, chosen in any way, cannot exclude an error rate of about 1/*N* (Theorem 1). Importance sampling, splitting and the search for bad cases assume something about the decoder.

**2. Critical runs can be listed.** The sum over the list bounds the error of *every* decoder behind the check, also of a malicious one, for any code (Theorem 2). For the rotated surface code with circuit noise up to 0.25 % it falls exponentially with
the distance (Theorem 3). In circuit A, at 0.1 % noise and from distance 27 on, no decoder behind the check with the margin 3 errs with probability above 10⁻¹² per round.

<p align="center"><img src="docs/img/fig_tests.png" width="920" alt="Left: bound on the error per round for every decoder, against the distance; right: correlated matching and two released networks on critical runs, with and without the check"></p>

**3. Critical runs can be drawn, exactly.** Each one comes with the probability that it has among all critical runs (Theorem 4). There is no fit, no extrapolation, and no assumption about the decoder. Matching at distance 25 and 0.05 % noise errs in 1.482(7) of 10¹⁷ runs in circuit A, and in 1.491(9) of 10¹⁸ in circuit B.
The rule of thumb behind cost estimates of quantum computers, 0.1 (100 *p*)<sup>(*d*+1)/2</sup> per round, holds within a factor of 1.7 in one circuit, at 22 points with 0.05 and 0.1 % noise and over 14 orders of magnitude; in the standard circuit it is too high, at 0.1 % noise by a factor that grows from 1.8 at distance 5 to 4.3 at distance 21.

**4. The check has a price, and the price follows a law.** The margin *g* is the largest gap at which the decoder may decide, that is, the largest difference in weight (the logarithm of the odds) between the best explanations of the two answers; Γ = *e*<sup>*g*</sup> are the odds there (*g* = 3: Γ = 20, √Γ = 4.5).
If the check knows the exact odds, the errors that the worst decoder can add are at most Γ times those that a decoder that is told the right answer can remove, and no other check makes a better bargain (Theorem 5). In large codes a liar raises the errors of matching by the same factor by which an all-knowing decoder lowers them, *whatever the check believes about the noise*; if it knows the odds, the factor is √Γ. We prove
this for codes that are long in one direction, with circuit noise and faulty checks (Theorem 6), and in the extended version for concatenated codes and for square surface codes at vanishing noise. For square codes at fixed noise it is not
proven: there it is a computation in simulated noise of 0.05 to 0.25 %, down to 1.5 failures in 10¹⁸ runs, and a measurement on processors.

**5. Two checks hold every decoder below matching.** If the inner check knows the exact odds of the events that it reads, the worst decoder errs at most as often as the outer check insists on a wrong answer, plus 1 + *e*<sup>*g*</sup> times the error rate of the best decoder that sees these events (Theorem 7). This holds for every code, every noise and every outer check. In codes that are long in one direction only the first
term is left: the worst decoder errs as often as an all-knowing one, and, with a wide outer margin, less often than matching. For this the inner check need not know the noise exactly. In large square codes the same holds at low noise (extended version): at vanishing noise the inner check need not even know the relative rates of the faults, and if matching counts faults and the inner check knows the exact odds, or counts faults as well, one very small noise is low enough for all distances. For square codes at the noise of real machines, and for the joint gap, which needs no odds, it is a computation in simulated noise.

**6. The law can be tested on machines by counting.** Let *x* be the odds, right against wrong, of the reference at the edge of the margin, and *y* its odds among all open runs. The law says *y* = √*x*. There is
nothing to fit, and no noise model is needed. On average it holds within about 3 % on three superconducting processors, at distances from 5 on and margins up to 3, for surface codes and a color code, in 1 to 70 cycles, also on data that had not been opened when the limits were
written down. On a fourth processor the noise changes from run to run, and the law misses by 13 % at margin 3; among runs that are alike the formula for finite codes holds again.

<p align="center"><img src="docs/img/fig_processors_short.png" width="920" alt="Left: error per cycle of a network with a silent mistake, alone and behind the check, against the distance; middle: odds of the reference in all open runs against its odds at the edge of the margin, for four processors, on the line of the square root; right: errors in long runs, predicted from short ones"></p>

**7. On today's processors, at distances up to 7, good decoders lose almost nothing behind one check, and bad ones are held.** (In large codes a good decoder pays for a single check: at distance 21 and 0.1 % noise correlated matching makes about 0.007 of the errors of matching alone and 0.23 behind it. This is what the second check is for.) [Published networks](https://arxiv.org/abs/2610.03869) that were trained on data of a superconducting processor make about as many errors at distance 7 as the reference (matching with weights that use both kinds of events) when they are alone. Behind the check
they make 12 % fewer. In doubtful runs they judge better than matching. What they lose, they lose where the odds are clear, and that the check takes back. A check can also harm: in two color-code experiments with a disturbance that the noise model lacks, a network that had learned it errs in 14 and 12 % of the runs alone and in 46 and 44 % behind the check.

On recorded runs of the larger processor of 2024 the odds from all explanations, with the noise model that the owners of the processor had optimized for correlated matching, are better than the answers of all decoders that were deposited with the data: 1206 errors in 100 000 runs at distance 7 with 10 cycles, where the best of them, Libra, makes 1314 and correlated matching 1644 (`processors/device_odds.json`). With 30 cycles we had the odds for half of the runs in doubt, the closest ones first: 2.7(0.9) % fewer errors than Libra, and 5.9(1.6) % if these runs stand for the others.

## Tools

| file | what it does |
|---|---|
| [`untrusted/critical.py`](untrusted/critical.py) | `CriticalRuns`: the public collection of critical runs. Error rate of any decoder behind the check, with confidence limits |
| [`untrusted/limit.py`](untrusted/limit.py) | `BestPossible`: the exact odds of the two answers for any surface-code memory circuit, and the decoder that uses them where it is in doubt |
| [`untrusted/check.py`](untrusted/check.py) | `Check`: the rule. Weights from the noise (`"noise"`), equal weights (`"equal"`), weights that use both kinds of detectors (`"run"`), or your own. `RunningCheck`: the same for a decoder that reports its running answer. `check_model`: both as a noise model, for any other program |
| [`untrusted/two.py`](untrusted/two.py) | `TwoChecks`: one check inside the other |
| [`untrusted/law.py`](untrusted/law.py) | `curves`, `edge_and_average`, `one_more_qubit`, `half_circle`, `closed_form`, `Lengths`: what the worst and an all-knowing decoder can do, from the doubts of many runs |
| [`untrusted/guarantee.py`](untrusted/guarantee.py) | `bound`, `distance_needed`, `certified_weights`: the proven bound, from the certificates |

```bash
python examples/01_guard_a_decoder.py          # the table above
python examples/02_measure_the_price.py        # the square-root law, by counting
python examples/03_long_runs.py                # short runs predict long ones
python examples/04_guarantee.py                # how large a code so that NO decoder fails too often
python examples/05_four_processors.py          # the law on 78 million public runs of processors
python examples/06_one_more_edge.py            # the check with the matching program that you use
python examples/07_running_answer.py           # long runs, checked round by round
python examples/08_test_your_decoder.py        # any decoder at error rates that nobody can count
python examples/09_best_possible_decoder.py    # the best possible decoder on ordinary runs (numba)
python examples/10_failures_tell_the_limit.py  # how far from the limit, from failures alone (numba)
python examples/11_two_checks.py               # a liar behind one check and behind two
python examples/12_draw_critical_runs.py       # draw critical runs: noise up to 0.3 %, margin to 12
python examples/13_two_logical_qubits.py       # not a memory: a joint measurement by lattice surgery
python tests/test_all.py                       # the statements of the paper on small codes
```

**Long runs.** In a long run there is a doubt somewhere almost always, and a check of the final answer then lets every common mistake pass. `RunningCheck` asks the decoder after every round which answer it would give
if the run ended there, one more *row* in the graph and still one matching. The worst decoder errs in exactly the same runs as before (Proposition S3 of the extended version, machine-checked), everybody else is held better: after 200 rounds at distance 7 a decoder with a
faulty memory makes 1.8 times the errors of matching alone, 1.4 times with its final answer checked and 1.1 times with its running answer checked (`examples/07_running_answer.py`).

## Check the proofs

* **Certificates.** `python certificates/check_all.py` verifies the 20 certificates of the threshold (0.05 to 0.25 %, two circuits, both bases) with whole numbers and nothing but the Python language: 2.4 million
  inequalities. `python certificates/check_all.py certificates/half` does the same for the four with weights in halves, `python certificates/verify_joint.py` for the 10 of the joint measurements (3.5 million),
  and `python certificates/verify_grid.py` for the 16 of the circuits of CNOT gates (26.8 million, some minutes).
* **Machine-checked proofs.** [`lean/`](lean/README.md) holds the theorems about every decoder in Lean 4, 230 theorems and lemmas without a gap, and a table that says which statement of the paper is which.
* **What is not machine-checked** is listed there too: the limits (Theorems 6 and 7(ii); in the extended version also 7(iii), S2 and S3), and the step from the kinds of surroundings to codes of every size. These proofs are in the Supplemental Material of the two texts.

## Reproduce the numbers of the paper

Every number in the text is tied to a key in [`results/values.json`](results/values.json); [`docs/REPRODUCE.md`](docs/REPRODUCE.md) says which program computes it, from which run and from which record. From the stored results
all tables, figures and numbers come out again in a few minutes on a laptop.

[`processors/doubts.jsonl.gz`](processors/doubts.jsonl.gz) (1.3 MB) holds the doubts of 2148 public experiments with 78 million runs, as histograms, together with the errors of every published decoder.
It is all that is needed to test the law, or a new check, on real processors without decoding anything:

```bash
python processors/law_from_doubts.py              # the law, record by record
python processors/law_from_doubts.py --decoders   # published decoders alone and behind the check
```

The full runs of the processors are public data of others and are not copied here:

| record | what it holds |
|---|---|
| [10.5281/zenodo.13273331](https://doi.org/10.5281/zenodo.13273331) | surface codes on two processors of 2024 |
| [10.5281/zenodo.14238907](https://doi.org/10.5281/zenodo.14238907) | dynamic surface codes |
| [10.5281/zenodo.14238944](https://doi.org/10.5281/zenodo.14238944) | color code |
| [10.5281/zenodo.6804040](https://doi.org/10.5281/zenodo.6804040) | processor of 2022 |
| [10.5281/zenodo.23335425](https://doi.org/10.5281/zenodo.23335425) | processor of another maker |

The weights of the released networks are not here either; they are available from their makers. This work is independent of the makers of the networks and of the owners of the processors; they took no part in it.

## Limits

The check costs a calculation: one matching with all events that decide the bit. It is as good as its noise model, and a machine whose errors come in bursts needs a check that knows of bursts. Critical runs can be drawn where the list converges, up to circuit noise of about 0.25 % (0.3 % in small codes),
and the numbers hold for the decoder behind the check, not for the decoder alone. The proven threshold is several times smaller than the noise at which decoders work in practice. For square codes the square-root law is proven only at vanishing noise, and what two checks do only at noise far below that of today. The exact odds are sums that are cut
where the rest is small; the paper says how small. It says more about each of these.

## Cite

```bibtex
@misc{bonillavargas2026guaranteed,
  author = {Bonilla Vargas, Nicol{\'a}s},
  title  = {Guaranteed logical error rates for untrusted decoders in quantum error correction},
  year   = {2026},
  doi    = {10.5281/zenodo.25693095},
  url    = {https://github.com/nicolasbonilla/untrusted-decoders}
}
```

The address [10.5281/zenodo.25693095](https://doi.org/10.5281/zenodo.25693095) stands for all versions. See also [`CITATION.cff`](CITATION.cff). Code under the MIT licence; paper, figures and results under CC BY 4.0.

The author conceived, directed and revised this work and takes full responsibility for its content. AI tools (Anthropic's Claude) were used as assistants in its preparation.
