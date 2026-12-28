# Theory: computed numbers

Sections and theorems with an S are those of the extended version of the paper (`paper/extended/`).

| program | what it computes | where in the paper |
|---|---|---|
| `half_circle.py` | the decoder as one more qubit: the exact formula for finite codes, committees, repetition codes | Sec. V, S1 |
| `three_values.py` | *W*, *P* and *B* as three values of one function | S1 |
| `long_codes.py`, `tilted.py`, `row_check.py` | strips of the surface code with up to 81 columns under circuit noise, error rates down to 10⁻⁶⁵; conditions of Theorem 6 | Sec. V, S1 |
| `concatenated.py` | concatenated codes, Theorem S2 | S1 |
| `two_checks_row.py` | two checks in strips of the surface code: the conditions of Theorem 7(ii), how fast the better judge wins, wrong tables; the inequality of Theorem 7(i) on small codes | Sec. VI, S1 |
| `two_checks_low_noise.py` | what Theorem 7(iii) asks of the circuits, read off every fault: how far its other events lie from the gap that it crosses, and in how many ways one step can happen | Sec. VI, S1 |
| `doubtful_sets.py` | the limit of low noise itself, distances 3 to 13: the worst decoder behind two checks and the best possible decoder, over matching | Sec. VI, S1 |
| `one_edge.py` | the check as one more edge of the decoding graph, against two matchings and a margin; its time | Sec. III |
| `one_row.py`, `one_row_places.py` | the check of the running answer as one more row, and of the whole correction, in runs of 50 to 1000 rounds | S6 |
| `price_exact.py`, `price_exact_color.py` | exact odds of the two answers for square surface codes and color codes | Sec. V, S1 |
| `dangerous_ways.py`, `recompute_ways.py`, `same_check.py`, `explicit_bound.py` | the sum of Theorem 2 for a whole experiment, or per round of a long one | Sec. III, S2 |
| `check_ways.py` | sampled shots: does a wrong path ever use a piece that the sum leaves out? | S2 |
| `any_code.py`, `other_codes.py` | the one-line bound of Corollary 1 for other codes | Sec. III |

The results lie beside them (`*.json`, `bound/`).
