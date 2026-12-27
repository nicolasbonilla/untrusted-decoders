/-
AnyDecoder.lean -- machine-checked proofs for "check the answer, not the decoder".

A finite set `E` of fault mechanisms.  Mechanism `e` triggers the detectors `H e` and does `L e` to the observables; `H` and `L` take values in
groups in which every element is its own negative (for detectors and observables: bits, added modulo two).  Nothing else is assumed: no graph,
no locality, one observable or many.  A set of mechanisms is a `Finset E`, the sum of two sets is their symmetric difference `∆`.

  `syn F`          the events that the faults `F` leave            `obs F`          what they do to the observables
  `Logical P`      no event, but the observables are changed       `Minimal P`      logical, and no smaller part of it is
                                                                   (on a decoding graph with two sides: a simple path between the sides)

Contents
  1.  sums of sets
  2.  a margin turns a wrong answer into many faults on one minimal logical set                 `heavy_of_margin`
  3.  a certificate made of bits on the detectors, checked one mechanism at a time              `certificate_sound`, `right_of_certificate`
  4.  a lightest explanation is certified as far as the weights allow                           `lightest_half`
  5.  whatever the decoder: every set of fewer than d/2 faults is corrected                     `guarded_corrects`
  6.  whatever the decoder: an explicit bound on the probability of a wrong answer              `any_decoder_bound`, `any_decoder_bound_correlated`
  7.  tests with weights bound every explanation from below; the margin from labels             `tests_bound`, `margin_of_tests`
  8.  what a local step that commits its corrections erases                                     `twins_of_commit`
  9.  what trust in a list gives and what it costs                                              `trust_sound`, `trust_line`

The price of an untrusted decoder (Price.lean; `π y a`: probability that `y` is seen and `a` is right)
  1.  the mirror: `D` and `-D` have probabilities with the ratio `exp D`                        `mirror`, `mirror_half`
  2.  the worst decoder behind the check errs at most `1 + Γ` times as often as the best one    `price`, `price_checked`, `price_sharp`
  3.  the check does no harm to a decoder that sees only `y`                                    `check_harmless`
  4.  no other rule makes a better exchange                                                     `check_is_best_rule`, `allOrOne_is_best`
  5.  the square root for every code, through the overlap of the answers                        `sqrt_law`
  6.  odds that are known only up to a factor                                                   `price_estimated`
  7.  the square-root law in the exponents, for codes of growing distance                       `rate_symmetric`, `rate_slope`, `square_root_law`
  8.  the hyperbola cannot be beaten                                                            `exchange`, `frontier`
  9.  the square root at a fixed margin, if the logarithm of the law of the odds is nearly       `increments_of_concave`, `geometric_of_concave`,
      concave and its rate is smooth at the tie (Concave.lean)                                  `law_of_concave`
      the same when the check judges by a wrong table or by weights (AnyTable.lean)             `law_of_concave_table`

A bound with numbers for every decoder (Graph.lean, Mirror.lean)
  3.  one number for every code                                                                 `any_decoder_bound_degree`
  4.  any weights                                                                               `any_decoder_bound_weights`
  5.  a decoding graph with two sides and a number at every detector                            `Graph.Checked.any_decoder_bound`
  7.  paths that need not be counted                                                            `any_decoder_bound_star`
  8.  a certificate that remembers the last steps                                               `Walker.Checked.any_decoder_bound`
  9.  the noise of a circuit: at most one error at a place                                      `circuitNoise_le`, `circuit_bound_degree`,
                                                                                                `Walker.Checked.circuit_bound`
  12. the bound pays for the margin exactly the factor of the law                               `any_decoder_bound_mirror`, `refusal_bound_mirror`

A test for every decoder (Draw.lean)
  1.  draw a pair from the list of the bound, then the other faults; keep the run if the pair is its own:
      every run in which a wrong answer passes comes with its own probability                   `exact_draw`, `kept_share`
  2.  the error of any decoder behind the check, read off the kept runs                         `event_of_draws`, `decoder_error_of_draws`

What a test can say about a decoder of which nothing is known (Test.lean)
  1.  for every test with `N` questions and every `M` one of `M` spoiled decoders passes with a
      probability that is at most `N / M` below that of the good one                            `black_box`
  2.  if nearly all records are rare, it errs more often by about one in `M`                    `classes`, `no_test`

What the failures of a decoder say about the best possible one (Limit.lean)
  1.  the mean of what is left of a failure for the best decoder is the quotient of the error rates  `failures`, `limit_of_failures`
  2.  two answers: the mean of the smaller one of 1 and the odds for the answer of the decoder  `failures_two`

Two checks, one inside the other (TwoChecks.lean)
  1.  the outer check is of any kind, the inner one knows the odds: the bound for every decoder  `two_checks`
  2.  the limit: the worst decoder errs as often as the all-knowing one                         `two_checks_limit`

The decoder as a part of the code (Edge.lean)
  1.  a report of the decoder and new edges for false reports: a closed run is safe            `closed_run`, `open_run`
  2.  one more edge: the check is a single matching; a lie is one more fault                    `one_more_edge`, `lie_is_one_fault`
  3.  one more row: the running answer, reported after every round                              `Graph.running_answer_closed`, `Graph.running_answer_open`
-/
import AnyDecoder.Sets
import AnyDecoder.Probability
import AnyDecoder.Labels
import AnyDecoder.Commit
import AnyDecoder.Price
import AnyDecoder.Concave
import AnyDecoder.AnyTable
import AnyDecoder.Graph
import AnyDecoder.Mirror
import AnyDecoder.Edge
import AnyDecoder.Draw
import AnyDecoder.Test
import AnyDecoder.Limit
import AnyDecoder.TwoChecks
