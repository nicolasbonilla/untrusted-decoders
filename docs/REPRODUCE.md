# How to reproduce the paper

Everything below starts in the root of the repository. Three levels: minutes, hours, and the runs themselves.

There are two texts, the paper (`paper/main.tex`) and its extended version (`paper/extended/main.tex`). Theorems 1 to 8 and Corollary 1 have the same numbers in both. **Numbers with an S are those of the extended version**, in this guide, in the guides of `lean/` and `theory/` and in the programs; its Theorems S4, S5, S6 and S7 are Theorems S1, S2, S3 and S4 in the Supplemental Material of the paper.
Numbers in the comments of older programs follow version 1.0.0. There Theorems 2 to 6 stood in another order: the present Theorems 2, 3, 4, 5 and 6 were Theorems 4, 5, 6, 2 and 3.

## 1. Minutes, on a laptop

```bash
pip install -r requirements-all.txt

python tests/test_all.py                              # the statements of the paper on small codes, most of them without sampling
python certificates/check_all.py                      # the 20 certificates of Theorem 3: 2.4 million inequalities between whole numbers
python certificates/check_all.py certificates/half    # the four with weights in halves (one check for all sizes)
python certificates/verify_joint.py                   # the 10 of Theorem S5, joint measurements of logical qubits: 3.5 million
python certificates/verify_grid.py                    # the 16 of Theorem S6, circuits of logical CNOT gates: 26.8 million, some minutes
python examples/08_test_your_decoder.py               # a decoder on the critical runs of critical_runs/: its error rate where nobody can count
python processors/trace_circuit.py trace_circuit.json # the share of faults that leave no trace, read off the circuit without any decoding
python processors/law_from_doubts.py --compare        # 5896 counts of the processor data, from the histograms
python processors/doubt_shape.py processors/doubt_shape.json   # the law of the gaps near the tie, from the same histograms (Fig. S2)
python processors/place_curve.py processors/place_curve.json   # what one more qubit is worth, piece by piece of d cycles, from the same histograms
python results/values.py                              # every number of the text, from the stored results
python results/values.py --check paper/main.tex       # ... against the text; the same for paper/supplement.tex and for the two files in paper/extended/
python paper/make_tables.py                           # the tables
python paper/short_tables.py                          # those of the paper that are a part of a table of the extended version
python paper/expectations.py                          # what was written down before the runs against what came
python paper/figures/fig_critical.py                  # the figures: every program of this folder makes one
cd paper && sh build.sh main && sh build.sh supplement    # the text (needs LaTeX); in paper/extended/ the same for the extended version
```

In the source of the paper a number is written `\val{key}{text}`; the key is an entry of `results/values.json`, and `results/values.py` says how it is computed.
Where a comment in a program says *log*, it means the dated work journal of the study. All statements that were written there before a result was known are in `paper/expected_and_found.pdf`, with their limits and with what came.

The proofs in Lean 4: see [`lean/README.md`](../lean/README.md).

## 2. Hours: the computed theory

Run these in `theory/`.

| result | command | what for |
|---|---|---|
| `bound/half_circle.json` | `python half_circle.py` | one more qubit, exact formula, repetition codes |
| `bound/three_values.json` | `python three_values.py` | three values of one function |
| `concatenated.json` | `python concatenated.py` | Theorem S2 |
| `bound/low_noise.json`, `bound/low_noise_test.json` | `python low_noise.py bound/low_noise.json`, `python low_noise.py --test bound/low_noise_test.json` | Theorem S3: chains of faults in square codes, tested against all small sets of faults |
| `one_edge.json` | `python one_edge.py .. one_edge.json` | the check as one more edge: the same answers as two matchings, and its time |
| `one_row.json`, `one_row_places.json` | `python one_row.py .. one_row.json`, `python one_row_places.py .. one_row_places.json` | long runs: the final answer, the running answer or the whole correction checked |
| `row_check.json` | `python row_check.py row_check.json` | conditions of Theorem 6 for strips of the surface code |
| `two_checks_rows.json`, `two_checks_perfect.json`, `two_checks_tables.json`, `two_checks_random.json` | `python two_checks_row.py rows two_checks_rows.json`, `python two_checks_row.py perfect two_checks_perfect.json 4000 10`, `python two_checks_row.py tables two_checks_tables.json`, `python two_checks_row.py random two_checks_random.json` | Theorem 7: its conditions in strips of the surface code, how fast the better judge wins, wrong tables in both checks, its inequality on small codes |
| `two_checks_low_noise.json` | `python two_checks_low_noise.py two_checks_low_noise.json 11` (a minute) | Theorem 7(iii): what its proof asks of the two circuits |
| `doubtful_sets.json` | for `A X` with seed 11 and `B Z` with seed 12: `python doubtful_sets.py doubtful_sets.json A X D DRAWS 11 along` with D, DRAWS = 3, 0; 5, 80000; 7, 120000; 9, 160000; 11, 160000; 13, 200000; for `B X` with seed 13 up to distance 7 (numba; about three hours; distance 3 takes seconds) | the limit of zero noise at distances 3 to 13: two checks (Theorem S3) and what matching loses |
| `long_codes.jsonl` | `python long_codes.py CODE d m T p CHECK N BATCHES SEED OUT.jsonl`, once for each line of the file | strips with up to 81 columns |
| `bound/price_exact.jsonl`, `bound/price_exact_color.jsonl` | `python price_exact.py d p SPREAD SHOTS SEED OUT.jsonl`, and the same with `price_exact_color.py` | exact odds of square codes |
| `bound/finite_ways.jsonl`, `strip_ways.jsonl`, `finite_whole.jsonl`, `strip_whole.jsonl` | `python recompute_ways.py WORKERS`; the largest sizes: runs `law-waves` | the sums of Theorem 2 |
| `bound/same_ways.jsonl` | `python same_check.py TABLE d BASIS p MARGIN ...`, once for each line | the same with the weights of one certificate |
| `bound/other_rates.jsonl` | `python other_rates.py bound/other_rates.jsonl BASIS p f d`, once for each line | the same if all faults are `f` times as likely as the check assumes, for margins up to 12 |
| `bound/rule_test.json` | `python ../certificates/test_rule.py CERTIFICATE.json CIRCUIT BASIS D T SHOTS BOOST SEED`, `python check_ways.py` | what the proof forbids does not occur on real wrong paths |
| `bound/any_code.json` | `python any_code.py` | Corollary 1 for other codes |

New certificates: `python certificates/find.py` (the search is not trusted; `verify.py` checks what it finds). For the joint measurements `python certificates/joint_kinds.py certificates/joint/kinds_joint.json` reads the surroundings
off 505 circuits (about 12 minutes) and `python certificates/joint_find.py certificates/joint/kinds_joint.json 0.0010 0.79 0.355 0.330 FOLDER` makes the two certificates for one noise (7 to 15 minutes).
For the circuits of CNOT gates `python certificates/grid_kinds.py certificates/grid/kinds_grid.json corner:5 long:7` reads the surroundings off 288 circuits (about 25 minutes),
`python certificates/grid_find.py certificates/grid/kinds_grid.json certificates 0 across 0.0010 0.79 0.395 FOLDER` makes one of the four certificates for one noise (4 minutes; the factors are in `grid/checked.json`), and
`python certificates/grid_lemma.py certificates/grid 0.0010 lemma.json 7:7:2:2:20:1:6 7:7:3:2:24:21:24 5:7:3:2:26:11:18 5:5:3:3:22:31:36` tests the two steps of the proof that do not come from the tables (about 25 minutes).
`python certificates/grid_layout.py 200` places the patches and the joinings for random CNOT circuits, and tests that they act as the gates and keep the rules of the theorem (one minute).

## 3. The runs

`python runs/run.py NAME` carries out one run and writes to `runs/output/NAME`; `runs/jobs.json` holds everything that belongs to it. Public records are fetched from Zenodo. Then, in `processors/`:

| result | runs | command |
|---|---|---|
| `price_final_conditional.json` | `law-device-w`, `law-margin-dev`, `law-margin-rec` | in `runs/output`: `python ../../processors/price_final.py conditional ../../processors/price_final_conditional.json` |
| `price_global_conditional.json`, `edge_average_conditional.json`, `signed_tail_conditional.json` | the same | the same with `price_global.py`, `edge_average.py`, `signed_tail.py` |
| `harm_benefit.json`, `probit_law.json` | the same | `python harm_benefit.py harm_benefit.json`, `python probit_law.py probit_law.json` |
| `half_circle_read.json`, `half_circle_plain.json`, `one_number.json`, `run_to_run.json` | the same, `law-g72-0` to `-3`, `law-colour`, `law-odds`, `law-odds2` | `python half_circle_read.py half_circle_read.json`, and so on |
| `uneven_runs.json` | none, it samples | `python uneven_runs.py OUT.json RUNS P SCATTER [SCATTER ...]` |
| `fourth_processor.json`, `fourth_processor_tables.json` | `law-g72-0` to `-3` | `python fourth_processor.py fourth_processor.json ../runs/output/law-g72-0 ... ../runs/output/law-g72-3`, and the same with `fourth_processor_tables.py` |
| `colour_law.json` | `law-colour` | `python colour_law.py colour_law.json ../runs/output/law-colour` |
| `open_shots.json`, `doubts.jsonl.gz` | `law-device-*`, `law-margin-*`, `law-g72-*`, `law-colour` | `python open_shots.py ../runs/output OUTCOMES open_shots.json`, `python doubts.py ../runs/output OUTCOMES doubts.jsonl.gz` |
| `places_margin.json`, `places_read.json` | `law-places-5`, `law-places-7` | `python places_margin.py places_margin.json`, `python places_read.py places_read.json ../runs/output/law-places-7 ../runs/output/law-places-5` |
| `known_failures.json` | the repository of the [certified test cases](https://doi.org/10.5281/zenodo.25459425) | `python known_failures.py FOLDER known_failures.json` |
| `row_device.json` | `law-places-7` | `python row_device.py ../runs ../runs/output/law-places-7 row_device.json` |
| `ensemble_read.json`, `ensemble_law.json` | `law-ens` | `python ensemble_read.py ensemble_read.json ../runs/output/law-ens`, `python ensemble_law.py ../runs/output/law-ens ensemble_law.json` |
| `reopen_read.json`, `reopen_device_read.json`, `reopen_device_read_all.json`, `reopen_win_read.json` | `law-reopen-a`; `law-redev-a`, `-b`, `-acc`; `law-win-9`, `-9b`, `-13` | `python reopen_read.py OUT.json FOLDER ...`, and so on |
| `odds_read.json` | `law-odds`, `law-odds2` | `python odds_read.py odds_read.json ../runs/output/law-odds/own_odds.json ../runs/output/law-odds2/two_odds.json` |
| `bound_read.json` | `law-margin` | `python bound_read.py bound_read.json` |
| `frame_read.json`, `joins_read.json`, `envelope_read.json`, `conditional_read.json`, `device_read_abc.json`, `margin_read.json` | `law-frame-fast`, `law-device-*`, `law-margin-*` | see the first lines of each program |
| `exact_read.json` | `law-exact-s`, `law-exact-c` | `python exact_read.py exact_read.json ../runs/output/law-exact-s/surface_exact.json ../runs/output/law-exact-c/color_exact.json` |
| `exact_shape.json` | the same | `python exact_shape.py exact_shape.json ../runs/output/law-exact-s/surface_exact.json ../runs/output/law-exact-c/color_exact.json ../theory/long_codes.jsonl` |
| `concavity.json` | the same, and the histograms `doubts.jsonl.gz` | `python concavity.py concavity.json ../runs/output/law-exact-s/surface_exact.json ../runs/output/law-exact-c/color_exact.json ../theory/long_codes.jsonl` |
| `ladder_read.json`, `half_circle_ladder.json`, `ladder_window.json`, `law_curves.json` | `law-ladder-a1` to `-a5`, `-b1` to `-b3`, `-c1` to `-c4` | `python ladder_read.py ladder_read.json ../runs/output/law-ladder-*/*_ladder.json`, and the same with `half_circle_ladder.py`, `ladder_window.py` (the two conditions of Theorem S1(iv)) and `law_curves.py` (Fig. 1) |
| `ladder_spoiled.json` | `law-spoil-1` to `-5` | `python ladder_spoiled.py ladder_spoiled.json ../runs/output/law-spoil-*/*_ladder.json`: the check with a table that is wrong on purpose |
| `typical_records.json` | none, it samples | `python typical_records.py typical_records.json ../runs ours:5:0.001:2000:9 ours:7:0.001:1000:9 ours:9:0.001:400:9 ours:13:0.001:200:9`: how unlikely the record of an ordinary run is (Sec. II) |
| `draw_read.json` | `law-draw-a1`, `-a2`, `-b1` | `python draw_read.py draw_read.json ../runs/output/law-draw-*/*_exact.json`: exact draws (Theorem 4) down to 1.5 failures in 10¹⁸ runs |
| `draw_checks.json` | none | `python draw_checks.py draw_checks.json`: the draws against sums over all sets of faults, against counting, and against the sampler of the circuit |
| `draw_histograms.json` | none, it samples | `python draw_histograms.py draw_histograms.json`: the histogram of the drawn gaps at distance 3 against the list of all sets of up to six faults |
| `distance_law.json` | `law-draw-*`, `law-ladder-*` | `python distance_law.py distance_law.json draw_read.json ../theory/bound/finite_ways.jsonl ladder_read.json`: how the errors of matching fall with the distance |
| `free_directions.json`, `free_law.json` | none, they sample | `python free_directions.py ../runs free_directions.json WORKERS SECONDS`, then `python free_law.py free_directions.json free_law.json`: the same power law in three simpler memories |
| `drawn_read.json` | `law-drawn-1` to `-5`, `law-lib-1`, `-2` | `python drawn_read.py drawn_read.json ../runs/output/law-drawn-*/*_drawn.json ../runs/output/law-lib-*/li*_drawn.json`: released networks and matching on critical runs |
| `net_law.json` | none | `python net_law.py net_law.json drawn_read.json`: where networks err that no check holds, by the gap of matching |
| `whole_read.json` | `law-whole-1`, `-2` | `python whole_read.py whole_read.json drawn_read.json net_law.json ../runs/output/law-whole-*/wc*_whole.json`: all errors of a released network without a check, counted on ordinary runs |
| `two_nets.json` | `law-drawn-4`, `law-two-f`, `law-two-h` | `python two_read.py two_nets.json ../runs/output/law-drawn-4/de4_two_*.npz ../runs/output/law-two-f/tg_two_*.npz ../runs/output/law-two-h/th_two_*.npz`: the same networks behind two checks |
| `search_read.json` | `law-tess-a1`, `-a2`, `-b`, `-c1`, `-c2`, `-c3` | `python search_read.py search_read.json limit_read.json ../runs/output/law-lim-a1 ../runs/output/law-lim-a2 ../runs/output/law-lim-b1 ../runs/output/law-lim-b2 ../runs/output/law-lim-b3 -- ../runs/output/law-tess-*`: a published search decoder (Tesseract) on critical runs with exact odds |
| `share_si1000.json`, `si1000_published.json` | `law-sf-1`, `-6`, `-11`, `-21` to `-27`, `law-si-1` | `python share_read.py share_si1000.json si1000_published.json ../runs/output/law-si-1/si1_share.json ../runs/output/law-sf-1/sf1_share.json ../runs/output/law-sf-11/sfj_share.json ../runs/output/law-sf-6/sf6_share.json ../runs/output/law-sf-2[1-7]/sfc[1-7]_share.json`: the best possible decoder on the test on which the most accurate decoders are compared, from the failures of matching with sums by chance (`runs/fair_sweep.py`). The runs `law-si-1` used cut sums that lose an answer in this noise; they serve for the errors of matching, for distance 3 and as a check. `law-sf-1` was made with `runs/fair_sweep_first.py`, an earlier form of the sums that agrees with the present one at its distances. `law-sf-5` (distance 15) is not used: it holds the odds of 41 failures only, and matching errs 1.5 times as often in it as published (next line). The published values were read off the vector graphics of arXiv:2512.07737, Fig. 3a |
| `share_d15.json` | `law-sf-15` to `-19` | `python share_read.py share_d15.json si1000_published.json ../runs/output/law-sf-1[5-9]/sf1[5-9]_share.json`: the same at distance 15; these sets do not meet the conditions of Sec. S5, and nothing is claimed from them |
| `count_control.json` | `law-si-1`, `-2`, `law-sf-1`, `-5`, `-6`, `-15` to `-19`, `-21` to `-27` | `python count_control.py count_control.json si1000_published.json ../runs/output/law-si-1/si1_share.json ../runs/output/law-sf-1/sf1_share.json ../runs/output/law-sf-6/sf6_share.json ../runs/output/law-si-2/si2_share.json ../runs/output/law-sf-5/sf5_share.json ../runs/output/law-sf-1[5-9]/sf1[5-9]_share.json ../runs/output/law-sf-2[1-7]/sfc[1-7]_share.json`: how often matching errs in every file of counted runs, against its published error rate. A file that is off by more than 3 standard errors is not used |
| `odd_set.json` | `law-sf-5`, `-5b`, `-15` to `-19`; `processors/now/odd_set_*.json`, here in the repository | `python odd_set.py read odd_set.json si1000_published.json ../runs/output/law-sf-5/sf5_share_0.npz ../runs/output/law-sf-5b/sf5b_share_0.npz ../runs/output/law-sf-1[5-9]/sf1[5-9]_share_0.npz -- now/odd_set_a.json now/odd_set_b.json`: the one file that is off by more than 3 standard errors, calculated again with the same random numbers on another computer, and new runs of the same test (`python odd_set.py count OUT.json FIRST LAST`) |
| `share_shift.json`, `share_shift_all.json` | `law-sf-1`, `-6`, `-11`, `-21` to `-27` | `python share_shift.py share_shift.json ../runs/output/law-sf-11/sfj_share.json -- ../runs/output/law-sf-1/sf1_share.json ../runs/output/law-sf-6/sf6_share.json`: by how much the limit would change if the odds were shifted as the outcomes allow. Before `--` stand the runs in which the odds had to name the answer, after it those that the limit comes from. For `share_shift_all.json` put `../runs/output/law-sf-2[1-7]/sfc[1-7]_share.json` before `--` and after it as well |
| `count_si1000.json`, `count_first.json` (the first three files alone, for the statements that were written for them) | `law-sf-21` to `-27` | `python count_read.py count_si1000.json si1000_published.json share_si1000.json ../runs/output/law-sf-2[1-7]/sfc[1-7]_share.json`: a plain count of the errors of a decoder that uses the odds, at distance 11 of the published test, and what two checks do in the same runs |
| `fair_test.json` | none, it samples | `python fair_test.py fair_test.json 5 420`, then the same with `7`: sums by chance against sums with wide cuts |
| `fair_exact.json` | none | `python fair_exact.py fair_exact.json 1000`: the whole way from the failures of matching to the best possible decoder against the law of all 65,536 records of a small code |
| `fair_region.json` | none, it samples | `python fair_region.py fair_region.json 5 10 11 200`, then `7 14 11 300` and `9 14 9 300 16`: which part of the circuit has to take part in the sums |
| `share_sh.json` | `law-sh-a1` to `-a3`, `-b1` to `-b3` | `python share_read.py share_sh.json si1000_published.json ../runs/output/law-sh-*/*_share.json`: the same for circuits A and B, from failures of matching that are drawn from their exact law |
| `share_ab.json` | `law-sf-10` | the same command with `../runs/output/law-sf-10/*_share.json`: four of these points with sums by chance |
| `../critical_runs/*.npz` | `law-library` | ready for use; `untrusted/critical.py` reads them |
| `limit_read.json` | `law-lim-a1` to `-a4`, `-b1` to `-b5` | `python limit_read.py limit_read.json ../runs/output/law-lim-*/*_two_*.npz`: the best possible decoder |
| `two_read.json` | the same, `law-two-a`, `-b` | `python two_read.py two_read.json ../runs/output/law-lim-*/*_two_*.npz ../runs/output/law-two-*/t[abgh]_two_*.npz`: one check inside the other |
| `rule_margin.json` | `law-lim-*`, `law-two-*`, `law-dev-5`, `-7x`, `-7z`, `-q1` to `-q3` | `python rule_margin.py rule_margin.json drawn ../runs/output/law-lim-*/*_two_*.npz ../runs/output/law-two-*/t[abgh]_two_*.npz recorded ../runs/output/law-dev-5 ../runs/output/law-dev-7x ../runs/output/law-dev-7z ../runs/output/law-dev-q1/dq_dev_d7_q6_7_[XZ]_r010.npz ../runs/output/law-dev-q[23]/dq_dev_d7_q6_7_[XZ]_r030.npz counted now/now_*.npz`: how far a decoder may be heard behind two checks, Eq. (13) |
| `rule_any.json` | `law-lim-*`, `law-dev-5`, `-7x`, `-7z`, `-q1` to `-q3` | `python rule_any.py rule_any.json recorded ../runs/output/law-dev-5 ../runs/output/law-dev-7x ../runs/output/law-dev-7z ../runs/output/law-dev-q1/dq_dev_d7_q6_7_[XZ]_r010.npz ../runs/output/law-dev-q[23]/dq_dev_d7_q6_7_[XZ]_r030.npz drawn ../runs/output/law-lim-*/*_two_*.npz counted now/now_*.npz`: the same rule with correlated matching as the yardstick and the odds from all explanations as the inner judge |
| `rule_any_check.json` | `law-lim-*`, `rule_any.json` | `python rule_any_check.py rule_any_check.json rule_any.json ../runs/output/law-lim-*/*_two_*.npz`: a second program for the drawn runs, without odds as weights |
| `rule_any_time.json` | `critical_runs/*.npz`, here in the repository; `rule_any.json` | `python rule_any_time.py rule_any_time.json rule_any.json ../critical_runs 8`: the time that the inner judge takes (needs the folder `untrusted` on the path) |
| `rule_any_failures.json` | `law-sf-1`, `law-sf-6`, `law-si-1` | `python rule_any_failures.py rule_any_failures.json ../runs/output/law-sf-1/sf1_share.json ../runs/output/law-sf-6/sf6_share.json -- ../runs/output/law-si-1/si1_share.json ../runs/output/law-sf-1/sf1_share.json`: the worst decoder against correlated matching on the test of the published decoders, from the failures of matching |
| `now_read.json` | `law-now-1`; its runs are here in the repository, `processors/now/now_*.npz`: all runs with a gap of at most 9, and the sums over all runs | `python now_read.py now_read.json now/now_*.npz`: one check and two checks at 0.3 to 0.5 % noise, by plain counting (at 0.2 % for a comparison with the drawn runs) |
| `now_read_small.json` | a first, smaller set of such runs, made by `python runs/now_count.py '{"code": "stim", "d": 9, "T": 10, "basis": "Z", "p": 0.003, "block": 4000}' RUNS SEED OUT.npz` | the same program |
| `limit_converged.json`, `outer_share.json` | `law-lim-*` | `python limit_converged.py limit_converged.json ../runs/output/law-lim-*/*_two_*.npz`: what the runs hold whose odds had not settled; the same with `outer_share.py`: what the outer one of two checks costs |
| `rates_up.json` | none, it samples | `python rates_up.py rates_up.json ours:5:0.001:3 ours:7:0.001:3 ours:9:0.001:3 ours:11:0.001:3 ours:13:0.001:3 stim:5:0.001:3 stim:7:0.001:3 stim:9:0.001:3 stim:11:0.001:3`: how the proven sums grow if all faults are likelier than the check assumes |
| `two_recorded.json` | `law-dev-5`, `-7x`, `-7z`, `-q1` to `-q3` | `python two_recorded.py two_recorded.json ../runs/output/law-dev-5 ../runs/output/law-dev-7x ../runs/output/law-dev-7z ../runs/output/law-dev-q1/dq_dev_d7_q6_7_[XZ]_r010.npz ../runs/output/law-dev-q[23]/dq_dev_d7_q6_7_[XZ]_r030.npz`: two checks on recorded runs of a processor |
| `limit_worth.json` | the same as `limit_read.json` | `python limit_worth.py limit_worth.json limit_read.json ladder_read.json`: what the distance to the best possible decoder is worth |
| `loss_law.json` | the runs of `limit_worth.json` (and of `share_si1000.json`) | `python loss_law.py loss_law.json limit_worth.json share_si1000.json`: the loss as an exponential of the distance, and what it said for later points |
| `joint_read.json` | `law-joint-1` to `-4` | `python joint_read.py joint_read.json ../runs/output/law-joint-*/*_joint.json`: the check for the outcome of a joint measurement of two logical qubits by lattice surgery, one check and two, against a memory |
| `qubits.json` | none | `python qubits.py qubits.json draw_read.json limit_worth.json loss_law.json search_read.json two_read.json`: the distance and the qubits that each decoder needs for a wanted error rate, and that any decoder needs behind one check and behind both |
| `qubits_si1000.json` | none | `python qubits_test.py qubits_si1000.json share_si1000.json si1000_published.json`: the same for the published decoders on the test on which they are compared |
| `si1000_counts.json` | nothing is run | `python si1000_counts.py si1000_counts.json`: the law of the counts for the circuit of the published decoders |
| `limit_even.json`, `limit_zero.json`, `limit_zero_far.json` | `small-even`, `small-zero`, `law-zero` | `python limit_read.py limit_even.json ../runs/output/small-even/*_two_*.npz`, and so on: even distances, and almost no noise. The odds of the runs at almost no noise end at a joint gap of 6; so for the best possible decoder at odd distances the paper uses `theory/doubtful_sets.json` |
| `limit_checks.json` | none | `python limit_checks.py limit_checks.json ../runs`: the exact odds against numbers that need no sweep |
| `limit_again.json` | none; it reads `law-lim-*` | `python limit_again.py limit_again.json 60 ../runs/output/law-lim-*`: the exact odds with two kinds of prices, and the runs beyond the margins |
| `states_kept.json` | none; it reads `law-lim-*` | `python states_kept.py states_kept.json 60` and the files `la1_open_0.npz`, `la1_open_6.npz`, `la1_open_12.npz` of `law-lim-a1` and `lb3_open_0.npz` of `law-lim-b3`: how many sets of open detectors a sum keeps |
| `tie_law.json`, `tie_law_wide.json`, `tie_law_even.json`, `tie_law_zero.json`, `tie_law_late.json` | `law-lim-*`; `law-lib-1`, `-2`; `small-even`; `small-zero`, `law-zero`; `law-lim-a4`, `-b4`, `-b5` | `python tie_law.py tie_law.json limit_read.json ../runs/output/law-lim-*/*_two_*.npz`, and so on: what a decoder loses, told by the runs in which it is undecided |
| `tie_device.json`, `tie_device_own.json` | `law-dev-*`; `law-own-*` | `python tie_device.py tie_device.json NAME=../runs/output/law-dev-.../*_dev_*.npz ...`: the same on recorded runs |
| `failures_check.json` | none, it samples | `python failures_check.py failures_check.json`: five very different decoders, one limit |
| `trace_circuit.json` | none | `python trace_circuit.py trace_circuit.json`: where the share φ comes from |
| `noise_law.json` | none | `python noise_law.py noise_law.json limit_worth.json`: the law for what matching loses at any noise, with one constant *m*; it needs `limit_zero.json` and `trace_circuit.json` beside it. Without the second file it gives the numbers that were written down before the runs |
| `noise_exact.json` | none | `python -W ignore noise_exact.py noise_exact.json ../runs`: the same law at distance 3 from the probability of every record, nothing drawn; about half an hour |
| `trace_touch.json` | none | `python trace_touch.py trace_touch.json`: how many other faults can disturb a trace, counted on the circuit |
| `trace_sites.json` | none | `python trace_sites.py trace_sites.json limit_worth.json`: what matching loses at any noise from these counts, nothing fitted; it needs `trace_touch.json`, `trace_circuit.json`, `limit_zero.json` and `noise_law.json` beside it. Without the second file it gives the numbers that were written down before the runs |
| `sites_test.json` | none | `python sites_test.py sites_test.json`: how good this law is with the share measured, counted, calibrated or taken from the limit of zero noise |
| `reach_read.json` | `law-reach-b`, `-b2` | `python reach_join.py reach_read.json ../runs/output/law-reach-b/rb_reach.json ../runs/output/law-reach-b2/rb2_reach.json`: the decoder in three steps on ordinary runs: errors and time |
| `teach_5.json`, `teach_7.json`, `teach_9.json` | `law-teach-5`, `-7`, `-9` | the files `tc*_teach.json` of the runs: how the networks were taught |
| `start_compare.json` | `law-own-st` | `python start_compare.py start_compare.json ../runs/output/law-own-st`: does the learned noise depend on where the fit begins? |
| `teach_read.json` | `law-lib-1`, `-2`, `law-lim-a1` to `-a3`, then `law-teach-5`, `-7`, `-9` | `python limit_read.py teach_read.json ../runs/output/law-teach-*/tc*_two_*.npz`: networks taught with critical runs and their exact odds |
| `device_odds.json`, `device_odds_second.json` | `law-dev-5`, `-7x`, `-7z`, `-q1` to `-q3` | `python device_odds_read.py device_odds.json ../runs/output/law-dev-5 ../runs/output/law-dev-7x ../runs/output/law-dev-7z ../runs/output/law-dev-q1/dq_dev_d7_q6_7_[XZ]_r010.npz ../runs/output/law-dev-q[23]/dq_dev_d7_q6_7_[XZ]_r030.npz`: exact odds of recorded runs; the second file from `dq_dev_d7_q6_7_[XZ]_r013.npz`, the runs with 13 cycles once more with wider sums |
| `device_learn.json` | `law-own-*` | `python device_learn_read.py device_learn.json ../runs/output/law-own-* --old ../runs/output/law-dev-7x ../runs/output/law-dev-7z ../runs/output/law-dev-5`: exact odds of recorded runs with a noise model that is learned from the events of the other half of the runs |
| `beliefs_read.json`, `half_circle_tables.json`, `tables_curve.json` | `law-beliefs` | `python beliefs_read.py beliefs_read.json ../runs/output/law-beliefs`, `python half_circle_read.py half_circle_tables.json --tables ../runs/output/law-beliefs`, `python tables_curve.py tables_curve.json ../runs/output/law-beliefs` |
| `like_runs.json`, `one_curve.json`, `one_sample.json` | `law-device-*`, `law-margin-*`, `law-g72-*`, `law-colour` | `python colour_events.py colour_events.npz` (fetches the numbers of detection events of the color code), then `python like_runs.py like_runs.json`, `python one_curve.py one_curve.json`, `python one_sample.py one_sample.json`: runs that are alike, and one curve for all machines |
| `price_unseen.json` | `law-syc-fast`, `-fast2`, `-fast3` | in `runs/output`: `python ../../processors/price_unseen.py ../../processors/price_unseen.json`: the processor of 2022 |
| `second_program_check.json` | `law-device-w` | `python second_program_check.py second_program_check.json FOLDER EXPERIMENT[,EXPERIMENT...]`: the doubts again with a second program |
| `trained_behind.json`, `published_2610_03869.json` | `law-trained`, `law-gen-a`, `law-gen-b`, `law-device-*`, `law-margin-*`, `law-g72-*` | in `runs/output`: `python ../../processors/trained_behind.py ../../processors/trained_behind.json law-trained law-device-* law-margin-* law-g72-* --simulated law-gen-a law-gen-b`: published networks behind the check (Fig. S5a) |

The runs `law-trained` and `law-gen-*` execute the public program of arXiv:2610.03869 (MIT licence) with its published networks. It is not copied here: the run fetches it at a fixed commit, compares its contents and starts only if you set
`LAW_RUN_THEIR_PROGRAM=1`.

`OUTCOMES` is a folder with the outcomes published with arXiv:2609.04557 (CC0). The weight files of the released networks are not here; their makers publish them. Names like `law-odds` are the names of the runs.
