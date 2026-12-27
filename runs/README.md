# Runs

The programs that decoded the data of the processors and sampled the simulations, as they ran. `python runs/run.py` lists the runs, `python runs/run.py NAME` carries one out (hours on four cores),
and with `--small` at the end it does only the first points with few samples: minutes, to see that everything works.

| kind of work | program | what it does |
|---|---|---|
| `conditional`, `device` | `conditional.py`, `device_proof.py` | public records of processors: both lightest explanations of every run, with the weights of the noise model and with weights that depend on the run |
| `colour` | `colour_run.py`, `frontier.py` | the same for the color code, exactly, by dynamic programming |
| `places` | `places.py` | the check applied place by place |
| `ensemble` | `ensemble.py` | 65 matchings with varied weights as the judge |
| `beliefs` | `beliefs.py` | one and the same run, checked with several tables of fault probabilities |
| `margin` | `margin_sample.py` | the worst decoder behind the check, sampled, for the comparison with the proven bound |
| `odds` | `odds_sample.py` | the whole law of the doubt *D* in simulated circuit noise |
| `ladder` | `ladder.py` | the law of *D* near a tie at error rates far below what can be counted |
| `draw` | `exact_draw.py` | independent draws from the runs that the worst decoder behind the check gets wrong, at any error rate |
| `drawn` | `drawn_decoders.py`, `inner.py`, `full_odds.py` | decoders on these runs; with `"inner"` the joint gap of both kinds of events, with `"odds"` the exact odds of the two answers |
| `joint` | `joint_measurement.py` | the circuit of a joint measurement of two logical qubits by lattice surgery, and critical runs of its outcome; with `"two"` both checks |
| `teach` | `teach.py` | a small network that learns from critical runs and their exact odds, and the same network with other lessons |
| `reach` | `reach.py`, `quick_gap.py` | a decoder that works out the exact odds only for the runs in which they matter, on ordinary runs: errors and time |
| `device_odds` | `device_odds.py` | the exact odds of the two answers for recorded runs of a processor |
| `ways`, `waves` | `dangerous_ways.py`, `list_law.py` | the sum of the proof for large codes, and as a function of the margin, without sampling |
| `exact` | `exact_odds.py` | exact odds of the two answers for surface and color codes with random rates |
| `reopen`, `reopen_device`, `reopen_win` | `reopen.py`, `reopen_device.py`, `reopen_win.py` | a released network in front, matching only where it leaves a doubt |
| `frame` | `frame.py` | a released network with and without the last layer of its input |

The other files are helpers. Some comments in the programs name "the log", its entries, or guesses such as W1. The log is the notebook of the study, in which limits were written down before a run was read; it is not part of this repository.
The statements that belong to the paper are in `paper/expected_and_found.pdf`, with their limits and what came; Sec. S7 of the Supplemental Material sums them up.
