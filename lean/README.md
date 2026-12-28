# Machine-checked proofs

The statements of the paper about *every* decoder, written in Lean 4 and checked by it. Nothing about a decoder is assumed anywhere.

| paper | name in the files | file |
|---|---|---|
| Theorem 1, what a test can say about a black box | `black_box`, `classes`, `no_test` | `AnyDecoder/Test.lean` |
| Theorem 2 | `any_decoder_bound_correlated`, `any_decoder_bound_weights` | `AnyDecoder/Probability.lean`, `AnyDecoder/Graph.lean` |
| Corollary 1 | `any_decoder_bound_mirror`, `any_decoder_bound_degree_mirror` | `AnyDecoder/Mirror.lean` |
| Theorem 4, exact draws: a test for every decoder | `decoder_error_of_draws`, `exact_draw`, `kept_share`, `event_of_draws` | `AnyDecoder/Draw.lean` |
| mirror symmetry of the odds | `mirror`, `mirror_half` | `AnyDecoder/Price.lean` |
| Theorem 5(i) | `price`, `price_checked`, `price_sharp` | `AnyDecoder/Price.lean` |
| Theorem 5(ii) | `check_is_best_rule`, `allOrOne_is_best` | `AnyDecoder/Price.lean` |
| Theorem 5(iii) | `check_harmless` | `AnyDecoder/Price.lean` |
| odds known only roughly | `price_estimated`, `check_harmless_estimated` | `AnyDecoder/Price.lean` |
| the overlap bound | `sqrt_law`, `overlap_eq` | `AnyDecoder/Price.lean` |
| Theorem S1 (i) and (ii), the law in the exponents | `rate_symmetric`, `rate_slope`, `square_root_law` | `AnyDecoder/Price.lean` |
| Theorem S1 (iii), from the exponents to the law at a fixed margin | `law_of_concave`, `geometric_of_concave`, `chords` | `AnyDecoder/Concave.lean` |
| Theorem S1 (iv), the same for a check with a wrong table or with weights | `law_of_concave_table` | `AnyDecoder/AnyTable.lean` |
| the hyperbola cannot be beaten (finite codes) | `exchange`, `frontier` | `AnyDecoder/Price.lean` |
| Theorem 7(i), two checks; and the last step of (ii) | `two_checks`, `two_checks_limit` | `AnyDecoder/TwoChecks.lean` |
| the failures of a decoder tell the error rate of the best possible one | `limit_of_failures`, `failures_two`, `term_between`, `two_steps` | `AnyDecoder/Limit.lean` |
| Eq. for the errors that no decoder can mend | `refusal_bound_mirror` | `AnyDecoder/Mirror.lean` |
| at most one error at a place of a circuit | `circuitNoise_le`, `circuit_bound_degree`, `circuit_threshold` | `AnyDecoder/Graph.lean` |
| paths that need not be counted | `any_decoder_bound_star` | `AnyDecoder/Graph.lean` |
| a certificate that remembers the last steps gives a bound | `Walker.Checked.any_decoder_bound`, `Walker.Checked.circuit_bound` | `AnyDecoder/Graph.lean` |
| one more edge: a single matching is the check; a lie is one more fault | `one_more_edge`, `lie_is_one_fault` | `AnyDecoder/Edge.lean` |
| Proposition S3 for the running answer | `Graph.running_answer_closed`, `Graph.running_answer_open` | `AnyDecoder/Edge.lean` |
| the same for any code and any report of the decoder | `closed_run`, `open_run` | `AnyDecoder/Edge.lean` |

Numbers with an S are those of the extended version of the paper (`paper/extended/`).

**Not covered:** that the hypotheses of Theorem S1 (iii) and (iv) hold for square codes, Theorems 6 and 7(ii) and Lemma S2 on long codes, Theorem S2 on concatenated ones, Theorems 7(iii) and S3 on square ones at low noise, Lemma S3 on the pieces of a path where more than one mechanism replaces them, Theorems S5 and S6 on joint measurements and on circuits of CNOT gates, Theorem S7 on runs of any length, Propositions S1 and S2, the decoding graph of a definite code, the numbers of the certificates
(`../certificates/check_all.py` checks them with whole numbers), and the step from the list of kinds of surroundings to codes of every size.

## Check them yourself

With [elan](https://github.com/leanprover/elan) installed:

```sh
lake exe cache get        # compiled Mathlib, several gigabytes
lake build                # a few minutes
lake env lean Axioms.lean # what every statement rests on
```

The last command must show the three standard axioms `propext`, `Classical.choice` and `Quot.sound` for every statement (some need fewer), and never `sorryAx`.
Lean 4.37.1 and Mathlib v4.37.1 were used.
