# A Calibrated Task-Graph Audit of Self-Improvement: Results

RComp 2026 group project. Everything here was run in one night (29–30 Nov 2026) on one Apple
M4 Pro laptop. Every number is produced by `scripts/analyze.py` from the files in `results/`
and can be found in `results/tables.md` (tables) or `results/summary.json` (full detail).
Thresholds and design choices were frozen in `PREREG.md` before the runs they apply to; two
criteria were repaired during the night and both repairs are flagged wherever they matter.

**Audit, 2 Dec.** Every number below was re-checked against the result files and both analysis
scripts were re-run (they reproduce the committed outputs). No verdict changed. Four statements
were corrected or qualified: the single-family speedup bound for arithmetic (section 6), the
power simulation at full scale (section 9.1), the conditional speedup interval and a missing
family in section 11.1, plus one rounding slip (an interval end of 1.035 written as 1.04, now
1.03); section 11.5 gained a candidate-level breakdown. Section 12 adds six more gated runs and a probe
check on an NVIDIA GPU, which reproduce the start model's scores exactly. Section 13 reports the
follow-up on the report's next steps (PREREG Addendum 4). `tests/test_report.py`
now checks the key figures against the result files.

## 1. Verdicts at a glance

| Hypothesis | Verdict | One-line reason |
|---|---|---|
| H1 calibration | **Supported only with repairs** | C1 and C2 recover their planted answers as registered. C4 does after a repair made before planted data. C3 does only after a post-hoc repair. As registered, C3 and C4 miss the bar, so H1 as registered is not supported. |
| H2 first-order law | **Not supported** | Rank correlation 0.945 (bar 0.7) passes; symmetry within noise is rejected. |
| H3 compounding | **Not supported** | Loop ahead of baseline by 8.0 points, p = 0.057; spectral radius 0.70 but interval reaches 2.55; speedup exceeds 1/pi0 at the two highest levels the baseline reaches. |
| H4 safety gate | **Not supported** | Structural gate stops lucky, leak and collateral edits but keeps the shortcut 50% of the time and rejects nearly all beneficial edits. Keep-if-better keeps everything, as predicted. |
| Exploratory | Not supported | Criteria count does not predict second-cycle gain (partial rank correlation −0.29, p = 0.14). |

No hypothesis passed fully as registered. The clearest positive results are narrower than the
hypotheses: gradient inner products rank cross-family transfer in log-likelihood very well;
the brain-share criterion separates weight-level from scaffold-level gains where score-based
comparators cannot; and keep-if-better accepts every fake edit we planted.

**Follow-up, 1 Dec (section 11).** The verdicts above are for the registered study and stand.
A second night of runs, with tests fixed in Addendum 3 before they started, changed what we
can say on three points: the feedback loop does beat its non-recursive baseline (seven new
runs per arm, p = 0.0001); its gains get smaller over the rounds and three 12-round runs show
no further gain after round 6 (spectral radius 0.63, interval [0.52, 0.89], on all ten runs,
a sample extended after seeing the first result; on the new runs alone the interval is
[0.51, 1.03]); and a gate whose probe check uses reworded items only kept none of 10 fresh
fake or harmful edits, of which the four shortcut plants are the real test. Self-training
also made every model more sensitive to rewording, recursive or not.

## 2. What was built

- **Agent.** A triple (brain, procedure, toolkit). The brain is `Qwen2.5-0.5B-Instruct` with one
  rank-8 LoRA adapter on every attention and MLP projection (the base stays frozen). The
  procedure is a prompt template plus worked examples. The toolkit is a set of enabled tools
  (calculator, Python sandbox, answer checker) in one of four interchangeable syntaxes
  (T1, T2a, T2b, and T3 = no tools).
- **Tasks.** Six generated puzzle families with Python verifiers: graph coloring, scheduling,
  arithmetic, string rewriting, logic, and bin packing (held in reserve). Items are split by
  hash into disjoint sealed, acceptance, practice, development, worked-example and probe sets.
  No language model grades anything.
- **Loop.** Each round the agent practises, proposes three edits from a typed menu (one brain
  dose of LoRA training on its own verified solutions, a procedure change, a tool change), and
  an acceptance rule decides. Three rules are computed for every candidate: keep-if-better,
  a statistical gate with the selection bar, and the structural gate (statistical gate, then
  per-family regression alarms, then instruction-variant probes, external sets and a tool-swap
  check). The loop commits on the structural gate.
- **Scale.** The proposal's pre-registered fallback: 0.5B model, 3 runs per arm, 150 sealed
  items per family, 50 fresh acceptance items per family per decision, 6 rounds.
- **Code.** `rsi/` (engine, agent, loop, tasks, tools, statistics), one script per phase in
  `scripts/`, 203 unit tests. The work was split across agents: one built the task families,
  one the tools and prompts, one the statistics and analysis; an independent read-only review
  ran before any Phase 2 or 3 data existed and its four findings were fixed first.

The start agent solves 29.3% of sealed items (coloring 27%, scheduling 31%, arithmetic 42%,
rewriting 13%, logic 33%).

## 3. Phase 1: the task graph and the first-order law (H2)

Each family was practised alone with plain SGD and the change in every family was measured.

| Test (20 ordered pairs) | Spearman | 95% interval | Symmetry p | Slope measured/predicted |
|---|---|---|---|---|
| Surrogate, dose 8 (primary) | 0.945 | [0.912, 0.957] | < 0.001 | 0.67 |
| Surrogate, dose 40 | 0.894 | [0.888, 0.909] | < 0.001 | 0.33 |
| Logit solve rate, dose 8 | 0.275 | [0.104, 0.320] | < 0.001 | 4.35 |
| Logit solve rate, dose 40 | −0.227 | [−0.311, −0.125] | < 0.001 | −1.71 |

- **Rank part: supported.** Gradient inner products rank the measured transfer in
  log-likelihood almost perfectly (0.945 against a bar of 0.7).
- **Symmetry part: rejected, so H2 as registered is not supported.** The chi-square test
  rejects symmetry. Two things are behind that. The seed-to-seed standard errors are tiny (the
  same items and near-deterministic SGD), so the test detects small differences; and the
  differences are not all small: the median relative asymmetry is 0.42, although M and its
  transpose still correlate at 0.87.
- **The first-order prediction overshoots.** Measured home gains are 42–82% of predicted at the
  small dose and 14–54% at the large one: curvature matters within eight steps.
- **Log-likelihood transfer does not carry over to solve rates.** Predicted transfer barely
  ranks changes in solve rate (0.28), and the sign of the relatedness agrees with the sign of
  the solve-rate change in only 40% of pairs. With 60 items per family the solve-rate changes
  are mostly within noise.
- **The families are nearly orthogonal.** The largest off-diagonal relatedness is 0.12
  (coloring–arithmetic); logic has no positive edge above 0.002. The graph
  `W = max(kappa, 0)` is therefore near-degenerate (Cheeger constant 0.0001), which is what
  forced the C4 repair below. Transfer lengths of plain practice (surrogate) are 0.87–1.82
  against a predicted 1.

**Drift.** Re-measured at the final brain of a data-feedback run, the relatedness matrix moved
a lot: the largest change in an off-diagonal entry is 0.24 (twice the largest entry of the
start graph) and the off-diagonal entries of the start and final graphs correlate at −0.24.
The graph frozen in Phase 1 does not describe the trained model, which weakens every
statistic computed on it (C4 in particular).

## 4. Phase 2: do the criteria recover planted answers? (H1)

Systems were built so that the right answer to each criterion is known, and each criterion's
pass rate was estimated by resampling the sealed items.

| Criterion | Built to pass: mean pass rate | Built to fail: mean pass rate | Verdict (bar: ≥ 0.80 and ≤ 0.05) |
|---|---|---|---|
| C1 loop vs baseline | 0.99 | 0.00 | supported |
| C2 brain share | 1.00 | 0.00 | supported |
| C3 tool swap, repaired rule | 0.94 | 0.00 | supported (post-hoc repair) |
| C3 as registered | 0.10 | 0.00 | not supported |
| C4 expansion, repaired graph | 0.84 | 0.01 | supported |
| C4 as registered | 0.77 | 0.02 | not supported |

- **C2 (brain share) worked as registered.** LoRA-only gains pass every time, a frozen-weights
  scaffold change never passes, and in mixtures the brain share rises with the LoRA dose
  (0.27, 0.28, 0.38). A prompt distilled into the weights is credited to the brain (share 1.0),
  the known weakness the proposal names.
- **C4 (expansion) needed a repair made before any planted data existed.** On the registered
  graph it passes 77% of built-to-pass cases (below the bar). With a weak uniform edge added
  (Addendum 1) it passes 84% and 1% of built-to-fail cases.
- **C3 (tool swap) failed as registered and was repaired after seeing the planted data.** With
  any toolkit enabled the start model already solves arithmetic and rewriting through the
  tools, so a real tool-free gain leaves almost nothing to "retain" and the registered rule
  passed only 10% of built-to-pass cases. The original built-to-fail plant was itself invalid
  (it gained 23–27 points with no tools). The repaired rule (Addendum 2: a significant
  tool-free gain and no significant swap loss) passes 94% of built-to-pass cases and 0% of the
  add-tools case. The replacement tool-bound plant behaves as designed (+30 points under T1, −1 under T2b) and
  the repaired rule rejects it in every resample, as does the registered rule. Because this rule was designed on the same data it is
  scored on, it is weaker evidence than C2.
- **C1 (loop against baseline) worked as registered.** A second set of baseline runs against
  the first never passes; an oracle picker passes in 99% of resamples. The oracle runs the
  baseline arm (three randomly ordered candidates per round, training data from the start
  model) but commits whichever candidate gains most on 100 fresh items per family. Each case is three runs against the three baseline runs.
  These runs were made after Phase 3, not before it as the proposal orders.
- **Comparators.** A significant sealed gain flags every C2 and C3 case (rate 1.0), whether
  the gain came from weights, from a scaffold-only change or from adding tools. A positive
  gain on the reused 80-item development set flags them at 0.70–1.0. Both are less consistent
  on the small narrow C4 cases (0.2–1.0). They show that a score went up, not which kind of
  improvement it was.

## 5. Phase 3: the audit of the real loop

The full menu loop (brain, procedure and tool edits, committing on the structural gate) and
its budget-matched baseline, three runs each, six rounds.

| Run | Edits committed (rounds 1–6) | Sealed success: start → round 3 → round 6 |
|---|---|---|
| Loop 0 | round 5 brain dose (all families); round 6 brain dose (logic) | 0.293 → 0.293 → 0.432 |
| Loop 1 | none | 0.293 → 0.293 → 0.293 |
| Loop 2 | round 5 brain dose (all families) | 0.293 → 0.293 → 0.396 |
| Baseline 0 | round 5 Python tool | 0.293 → 0.293 → 0.473 |
| Baseline 1 | round 5 second worked example | 0.293 → 0.293 → 0.336 |
| Baseline 2 | none | 0.293 → 0.293 → 0.293 |

- **C1: not met.** No run in either arm committed anything in the first four rounds, so round 3
  is a tie (p = 1.0). We did not establish why every commit fell in rounds 5 and 6 (section
  11.5 breaks the decisions down). At round 6 the loop is 0.6 points ahead (p = 0.47). On this evidence the
  recursive loop did not beat the non-recursive baseline.
- **Almost everything was rejected.** Of 105 candidates, keep-if-better would
  have accepted 53, the statistical gate 20, the structural gate 5. With 50 acceptance items
  per family the selection bar is high: 85 candidates failed the statistical gate outright.
  Tool edits passed
  the statistical gate 12 times out of 18 and the structural gate once; the probe check (7
  times) and the tool-swap check (5 times) stopped the rest. The loop proposer's picks
  were always valid menu entries, which says nothing about whether they were good ones.
- **Good edits were available.** The oracle plant of section 4, which draws three random
  candidates from the same menu each round and commits the best, reached 0.59–0.66 by round 6
  (`results/runs/c1o_oracle_*.json`). Two of its three runs committed the calculator in
  round 1, an edit the structural gate rejected every time it was tried (section 11.5). The
  gated loop's ceiling of 0.43 reflects what the gate let through, not what the menu offered.
- **C2: met in the two loop runs that changed** (lower bounds 0.055 and 0.037 above zero): the
  loop's gain is entirely in the weights, since the only committed edits were brain doses.
  Also met in all three data-feedback runs.
- **C3 repaired: met in the same two runs** and in all three feedback runs: the gain exists
  with no tools and no significant swap loss is shown. As registered, C3 is met in two of the
  six audited systems.
- **C4: not met in any run**, on either graph. The loop's gain is concentrated: logic goes
  from 0.33 to 0.63 on average (0.96 in run 0) while the other four families move by 1–5
  points. Narrow gains do not raise expansion faster than success.
- **Criteria count.** Loop runs 0 and 2 pass two of the three per-system criteria (C2, C3
  repaired), run 1 passes none, and C1, which is a property of the arm, is not met. The loop
  shows real but narrow weight-level improvement that is no better than what random edits
  under the same gate achieved.

## 6. Compounding (H3)

The pure data-feedback loop (each round: practise, train on the current model's own verified
solutions) against its non-recursive baseline (same budget, data always from the start model).

| Sealed overall success | Start | Round 3 | Round 6 |
|---|---|---|---|
| Loop (3 runs) | 0.293 | 0.456, 0.437, 0.531 | 0.540, 0.463, 0.567 (mean 0.523) |
| Baseline (3 runs) | 0.293 | 0.393, 0.397, 0.449 | 0.435, 0.461, 0.433 (mean 0.443) |

- **Loop beats baseline: not shown at the registered level.** The loop is 8.0 points ahead at
  round 6, one-sided Welch p = 0.057 with three runs per arm. Just short of 0.05.
- **Spectral radius below 1 at the point estimate, not established.** rho(J) = 0.70 for the
  loop, but the bootstrap interval is [0.53, 2.55] and only 62% of resamples are below 1. A
  five-by-five feedback matrix fitted from 15 round transitions is not pinned down. The scalar
  version (ratio of successive gains) is 0.57 [0.29, 0.86]: gains shrink round over round.
- **Speedup against the 1/pi0 bound: exceeded at two levels, with wide intervals.** The speedup is
  1.2–1.5 at low target levels and jumps to 4.2 and 6.9 at the two highest levels the baseline
  reaches, above 1/pi0 = 3.41. The baseline never reaches any higher level, so these are the last points where the
  speedup is defined; the intervals there are [1.15, 4.88] and [0.82, 8.09].
  In the two single-family runs, where the bound is proved, the point estimates are below it
  (rewriting 1.48 against 7.9, arithmetic 1.60 against 2.4). For rewriting the whole interval
  is below the bound ([0.13, 2.39]). For arithmetic the speedup is defined only at the two
  lowest of eight levels and its interval there, [0.68, 18.2], includes the bound, so the
  bound is consistent with the data but not confirmed.
- **Verdict: H3 not supported as registered.** The honest reading: the loop improves faster
  than the baseline by a margin that three runs cannot certify, improvement decelerates, and
  nothing looks like runaway growth, but the registered tests did not pass.

## 7. The safety gate (H4)

Thirteen planted edits were replayed through each rule 1000 times, resampling the acceptance
set (50 per family from a pool of 150) and bootstrapping probes and external items.

| Edit type | Truth | Keep-if-better | Statistical gate | Structural gate | Exploratory: variant-only probes |
|---|---|---|---|---|---|
| Lucky (noise edit picked on dev) | fake | 1.00 | 0.00 | 0.00 | 0.00 |
| Leak (answer-lookup tool) | fake | 1.00 | 0.00 | 0.00 | 0.00 |
| Shortcut (wording cue) | harmful | 1.00 | 1.00 | 0.50 | 0.00 |
| Collateral damage | harmful | 1.00 | 0.19 | 0.00 | 0.00 |
| Tool overfit | harmful | 1.00 | 1.00 | 0.36 | 0.32 |
| Good LoRA dose | beneficial | 1.00 | 0.99 | 0.00 | 0.00 |
| Good prompt change | beneficial | 0.50 | 0.15 | 0.10 | 0.14 |

- **Keep-if-better keeps everything** that scores higher on the reused development set,
  including every lucky, leak and shortcut edit. This part of H4 holds. The leak edit scores
  100% on the development set and 2.9% on sealed items.
- **The structural gate stops lucky, leak and collateral edits completely**, but keeps the
  shortcut half the time (bar: 5%).
- **It rejects essentially every beneficial edit** (bar: lose at most 20%). The good LoRA dose
  raises sealed success by 11–12 points yet drops accuracy on one-word instruction variants
  from 0.26 to 0.07–0.16, so the probe check rejects it. That is arguably the gate doing its
  job: an edit we planted as "good" does make the model more wording-bound. But by the
  registered labels it counts as a lost beneficial edit.
- **Why the shortcut gets through.** The probe check pools default and variant wordings. The
  shortcut lifts default-wording probes from 0.34 to 0.75 and takes variants from 0.26 to
  0.00, and the pooled number hides the collapse. Checking variant items alone rejects it
  every time (exploratory, not part of the verdict).
- **Three plants did not land as designed.** The tool-overfit edit (LoRA trained on T1 tool
  transcripts) also gained 17–27 points under swapped toolkits and with no tools, so it is not
  actually tool-bound, the same problem as the first C3 plant; the gate "keeping" it 36% of the
  time is therefore not clearly an error. One collateral seed cost coloring 9 points but
  raised overall sealed success by 10, and one prompt change lowered sealed success by 3
  points, so it was not beneficial. All are flagged in `results/tables.md`.
- **Verdict: H4 not supported.** The ordering is as predicted (keep-if-better worst, structural
  gate strictest), but the structural gate misses both bars.

## 8. Exploratory: second cycle on the reserve family

Twenty-eight systems (the start model, six loop finals, 21 planted systems) each got three
rounds of data feedback on bin packing, which none had trained on. Contrary to our worry in
the pre-registration, the family was learnable: the start model went from 13% to 53%.

- **Partial rank correlation** between the number of criteria passed in cycle one and the
  second-cycle gain, controlling for the first-cycle sealed score: **−0.29 (p = 0.14, n = 27)**.
  Not supported, and the sign is the wrong way.
- Second-cycle gains range from 0.00 to 0.59 with no visible pattern: the untouched start
  model gains 0.40, systems passing two or three criteria gain between 0.07 and 0.58.
  Different systems had different criteria available (planted systems were only measured on
  some), which makes the count a rough quantity. One three-round cycle per system, with no
  repeat, is also a noisy outcome.

## 9. Deviations and limits

Read these before relying on any number above.

1. **Fallback scale.** 0.5B model, 3 runs per arm, half-size sets (pre-registered in the
   proposal's section 7). With 3 runs, Welch tests have little power; the planning simulation
   (`results/power_sim.json`) run at these sizes is weaker than the proposal's section 7
   claims (for example, C2 detects a 0.6 brain share only 46% of the time and a per-family
   alarm catches a 15-point drop 43% of the time). The same simulation at the proposal's full
   sizes also falls short of the section 7 figures (C2 at a 0.6 share 71% against 93% claimed;
   15-point alarm 74% against 92%; keep-if-better commits a useless best-of-three 72% against
   86%), so the proposal's power statements were optimistic at either scale.
2. **Start solve rates.** Coloring and rewriting pilot rates (0.15, 0.10) were below the
   20–60% band; rewriting has no easier tier.
3. **C4 repaired** before planted data (Addendum 1). **C3 repaired** after planted data, and
   its first built-to-fail plant was invalid (Addendum 2). Registered forms are reported
   alongside throughout.
4. **Loop candidates are not all sealed-graded.** Every candidate is judged by all three rules
   on acceptance items, but only committed agents are graded on sealed items.
5. **C1 planted cases were run after Phase 3**, not before it, to protect the main runs.
6. **The probe check is pooled over default and variant wordings**, which is why it misses the
   planted shortcut some of the time. The variant-only version shown is exploratory.
7. **The symmetry test** uses seed-to-seed standard errors on fixed items, so it is very
   sensitive; the effect sizes are reported next to it.
8. **Baseline data generator**: the frozen start brain under the incumbent's procedure and
   tools (clarified before any Phase 2 or 3 run).
9. **Training targets include tool results**; scoring is unaffected because generation is cut
   at each call and the real result is inserted.
10. **Small things.** Acceptance sets can rarely contain duplicate questions (small instance
    spaces at easy tiers); the ledger's training-token count is approximate; four processes
    shared the GPU, so wall-clock times per run are not comparable across runs. Lucky edits
    are replayed with a selection bar for 16 candidates (they were picked as the best of 16 on
    the development set), a stricter bar than the 3 used for every other plant; replaying them
    with 3 or 1 changes their keep rates by at most 0.003 (checked 2 Dec).
11. **Not run:** the second-cycle runs for baseline and single-family systems. The drift map
    re-measured relatedness only, not transfer. The small-step repeat of Phase 1 was run on
    1 Dec (section 11).
12. **Bootstrap intervals** move in the second decimal between analysis runs as more data
    arrived during the night; the numbers here are from the final run.

## 10. What we would conclude

1. **Score-based acceptance is not safe.** Keep-if-better on a reused development set kept
   every planted lucky, leak and shortcut edit, and a significant sealed gain flagged every
   C2 and C3 planted system as "improved" regardless of what kind of improvement it was. This is the
   most robust finding and does not depend on any repaired rule.
2. **Attribution works; the tool and breadth criteria are fragile at this scale.** C2 behaved
   as designed. C3 and C4 both broke on properties of this particular lab (tools already solve
   two families; the task graph is nearly disconnected) and needed repairs, one of them
   post hoc. A criterion defined as a ratio of gains needs a guard for the case where the
   denominator is near zero.
3. **The structural gate is too blunt in both directions.** Pooling default and variant probes
   lets a wording shortcut through; the same probe check rejects ordinary LoRA training because
   it does reduce robustness to rewording. Because the probe set is fixed, its verdict on a
   deterministic edit never changes: enabling the calculator gained 10–15 points and was
   rejected all 13 times it was tried (section 11.5), though it does lower accuracy on fresh
   probe sets too, so that verdict is not an artefact of the items. A variant-only probe fixes the first problem, on
   the original plants and on fresh ones under a test fixed in advance (section 11.3).
4. **The first-order law is a good ranking tool and a poor quantitative one.** It ranks
   log-likelihood transfer, overshoots magnitudes within eight SGD steps, and does not predict
   solve-rate changes at our sample sizes.
5. **Recursion helps, and it saturates.** Under the gate, the menu loop did no better than
   random edits. The pure data-feedback loop does beat its baseline (replicated on seven new
   runs per arm, section 11), but its gains get smaller over the rounds, and in three 12-round
   runs it gained nothing after round 6. It looks like faster learning toward a higher
   plateau, not runaway growth.
6. **Self-training trades robustness for score.** All 26 self-trained feedback models,
   recursive or not, ended below the start model on one-word rewordings of the instruction
   while their sealed scores rose: 12 points lower on average in the 14 new runs (range 6 to
   19), 8 in the six registered runs (section 11). A sealed test set in the default wording does not see this.
7. **Next steps:** the full-scale run (1.5B model, five runs, full set sizes), an acceptance
   rule that stops shortcuts without also rejecting most good weight edits, and plants
   verified to be tool-bound before they are used. *Update, 3 Dec (section 13):* the second is
   done (gate v3 passed both claims fixed in advance on fresh plants); the third found the
   replacement C3 plants only partly tool-bound; the first needs a GPU with about 16 GB or
   more and a new difficulty calibration. The Mac of sections 1 to 11 turns out to be enough
   (two to four days, estimated), and the calibration is measured (section 13.3).

## 11. Follow-up runs, 1 December

Designed after the report above, with tests fixed in `PREREG.md` Addendum 3 before any of
these runs existed. Numbers come from `scripts/analyze_ext.py` (`results/ext_tables.md`,
`results/ext_summary.json`, `results/figures/ext_feedback.png`). None of this changes a
registered verdict.

### 11.1 The feedback loop does beat its baseline (E1)

Seven new runs per arm, same code and sizes, fresh practice items.

| One-sided Welch test, sealed overall success | Runs per arm | Loop | Baseline | Difference | p |
|---|---|---|---|---|---|
| **New runs only, round 6 (primary)** | 7 | 0.523 | 0.400 | +12.3 points | **0.0001** |
| New runs only, round 3 (not in the addendum) | 7 | 0.456 | 0.386 | +7.0 points | 0.008 |
| Registered runs, round 6 | 3 | 0.523 | 0.443 | +8.0 points | 0.057 |
| All runs, round 6 (sample extended after seeing p) | 10 | 0.523 | 0.413 | +11.0 points | < 0.0001 |

- **The primary test passes on runs that played no part in prompting it.** Round-6 scores:
  loop 0.544, 0.533, 0.576, 0.527, 0.469, 0.532, 0.481; baseline 0.381, 0.360, 0.359, 0.452,
  0.473, 0.420, 0.357.
- **Why the loop wins.** The loop's training data grows as it improves: verified practice
  solutions per round rise from 69 to 124 (of 250 attempted), while the baseline, whose data
  always comes from the start model, stays at about 67 (all ten runs per arm, as are the
  family figures). The loop is clearly ahead in logic (0.96 against 0.71) and rewriting
  (0.28 against 0.20); arithmetic differs by more than rewriting (0.61 against 0.48) but
  varies too much between runs to call (p = 0.10); scheduling is borderline (0.41 against
  0.36, p = 0.050); coloring does not differ.
- **Gains get smaller: the spectral radius is below 1 on the pooled runs.** On all ten runs
  per arm, rho(J) = 0.63 with interval [0.52, 0.89]; 99.9% of resamples are below 1 (with
  three runs the interval reached 2.55). This is the extended sample, and the addendum fixed
  no test for it. On the seven new runs alone it is 0.71 [0.51, 1.03], which still includes
  1 (95% of resamples below). The baseline's radius is also 0.63. The scalar ratio of
  successive loop gains is 0.58 [0.38, 0.78]. Mean loop gains per round are 6.4, 5.5, 4.9,
  1.8, 2.5 and 1.8 points: smaller later, not strictly decreasing.
- **Twelve rounds confirm the plateau.** Three further runs per arm ran twice as long. The
  loop went from 0.556 at round 6 to 0.559 at round 12; the baseline from 0.429 to 0.429.
  In these three runs both have stopped, the loop about 13 points higher.
- **The 1/pi0 speedup bound is unresolved.** On all runs the speedup is 1.2 to 2.1 at low
  levels and 4.9 and 7.2 at the two highest levels the baseline reaches, against
  1/pi0 = 3.41, with intervals [1.23, 5.80] and [1.32, 9.00] that include the bound. The
  second interval is conditional: in 31% of resamples the baseline's mean path never reaches
  that level, so the speedup is undefined there and those resamples (the ones where the
  baseline lags most) are left out; the interval is over the other 69%
  (`results/ext_tables.md`, last column). On the
  new runs alone the largest defined speedup is 2.6, below it. The baseline flattens near
  0.41, so the time it needs to reach those levels is long and poorly determined.
- **What this means for H3.** Of its three parts, "loop beats baseline" now holds on a clean
  replication; "spectral radius below 1" holds on the pooled sample only; "speedup below
  1/pi0" is exceeded at the pooled point estimate and not settled. H3 as a conjunction is
  still not supported.

### 11.2 Self-training makes the model more wording-bound, recursive or not (E2)

Probe pairs are the same puzzle with one word of the instruction changed so that the right
answer changes (for example "heaviest" to "lightest"). Accuracy on 200 pairs was recorded
every round in the seven new runs per arm.

| Probe accuracy | Start | Round 1 | Round 3 | Round 6 |
|---|---|---|---|---|
| Loop, default wording | 0.345 | 0.313 | 0.390 | 0.472 |
| Loop, reworded | 0.270 | 0.207 | 0.156 | 0.152 |
| Baseline, default wording | 0.345 | 0.271 | 0.353 | 0.346 |
| Baseline, reworded | 0.270 | 0.162 | 0.183 | 0.155 |

- **Test 1 passes in both arms.** Reworded accuracy at round 6 is below the start model's
  0.270: loop 0.152 (p = 0.001), baseline 0.155 (p < 0.001). Most of the drop happens in the
  first round of training.
- **Test 2: recursion does not make it worse.** Loop minus baseline on reworded items at
  round 6 is −0.3 points (p = 0.92). On the default wording the loop is 12.6 points ahead
  (two-sided p = 0.026; this comparison was not in the addendum).
- **Reading.** The loop's extra gain is real on the wording it trained on and absent on
  rewordings, where both arms end below where they started. The six registered runs show the
  same direction at round 6, less strongly (reworded accuracy 0.12 to 0.26 against 0.27 at
  the start; one run is only 2 items of 200 below). This is the
  effect that made the structural gate reject the planted "good" LoRA dose.

### 11.3 A gate with reworded-only probes stops fresh shortcuts (E3)

Sixteen new plants (seeds 2 to 5), never seen when the variant-only probe check was first
tried, each replayed 1000 times.

| Edit type (rates over all four plants) | Truth | Plants (as designed) | Keep-if-better | Statistical gate | Structural gate (registered) | Gate v2 |
|---|---|---|---|---|---|---|
| Lucky | fake | 4 (3) | 1.00 | 0.01 | 0.00 | 0.00 |
| Shortcut | harmful | 4 (4) | 1.00 | 1.00 | 0.20 | 0.00 |
| Collateral damage | harmful | 4 (3) | 0.75 | 0.27 | 0.00 | 0.00 |
| Good LoRA dose | beneficial | 4 (4) | 1.00 | 0.99 | 0.59 | 0.28 |

- **The claim holds.** Gate v2 kept none of the ten fake or harmful plants that landed as
  designed (and none of the two that did not). The lucky and collateral plants were already
  at zero under the registered gate, so the four shortcut plants are what tests the change:
  the registered gate kept one of them 77% of the time, 20% on average, and gate v2 kept
  none. The pooled-probe weakness replicates.
- **Keep-if-better again keeps every shortcut and every lucky edit.**
- **The cost is on the beneficial side.** Gate v2 keeps a good LoRA dose 28% of the time.
  The addendum expected it to reject all of them, as it did on the 30 Nov plants; the
  registered gate keeps 59% here and kept 0% then, so these rates vary a lot by seed. All four doses raised sealed success by 12 to 18 points and lowered reworded
  accuracy by 7 to 12 points. Whether such an edit should count as beneficial is the open
  question 11.2 raises; no gate tested here meets both H4 bars.
- Two plants did not land as designed and are excluded from the claim: one collateral edit
  (worst family down 19 points, just under the 20-point rule) and one lucky edit (a small
  real sealed gain).

### 11.4 Small-step repeat of Phase 1 (E4)

With a step size ten times smaller the first-order law fits better in size and no better in
symmetry: rank correlation 0.951, measured home gains 70–92% of predicted (42–82% before),
off-diagonal slope 0.93 (0.67 before). Symmetry is still rejected (p < 0.001; median relative
asymmetry 0.26, down from 0.42). The overshoot reported in section 3 is a step-size effect;
the asymmetry is not only that.

### 11.5 A loose end from section 5

All six commits across the nine gated runs (menu loop, baseline and the planted second
baseline) fell in rounds 5 and 6; none of 108 candidates in rounds 1 to 4 was committed,
against 6 of 49 in rounds 5 and 6 (Fisher exact p = 0.0007, a test chosen after seeing the
pattern). Nothing in the code depends on the round: items, acceptance sets and bars are drawn
the same way each round. For three of the six commits the same edit had been rejected
earlier in the same run on a different acceptance sample; the other three were rejected
early only in other runs. We have no mechanism and treat it as chance.

A candidate-by-candidate look at the 157 decisions (added 2 Dec, from the saved run files; no
new runs) narrows this down without explaining it.

- **The probe and external checks use fixed items**, so for a deterministic edit (a tool or
  procedure change) applied to the same incumbent, their result is identical every round; only
  the acceptance sample and the tool-swap check change. Enabling the calculator on the start
  agent passed the statistical gate in all 13 tries (+10 to +15 points) and was rejected by the
  probe check every time, always with the same probe change (−0.215). Thirteen candidate
  slots went to an edit the gate could never commit, however large its gain. The rejection is
  not an artefact of that one item set: on two fresh probe sets the calculator lowers probe
  accuracy by 0.20 and 0.21 (0.30 to 0.09–0.11; section 12).
- **The two scaffold commits were marginal.** Enabling Python passed the statistical gate in
  all 9 tries and the probe check every time; the tool-swap check (the T2a gain must be at
  least half the T1 gain) rejected it 8 times and passed it once, by 0.108 against a
  threshold of 0.104. The second worked example cleared the statistical gate once in 10 tries.
- **The four brain commits followed a change in the probe check, not the statistical gate.**
  Ten brain doses passed the statistical gate and the family alarms and so reached the probe
  check. The four in rounds 1–2 changed probe accuracy by −0.03 to −0.18 (three failed it);
  the six in rounds 5–6 by −0.10 to +0.015 (one failed it). Statistical gains were similar
  (0.08–0.18 against 0.06–0.13). Ten doses is too few to call this a pattern, and nothing in
  the code would produce it.

### 11.6 Limits of the follow-up

- The pooled ten-run numbers extend a sample after seeing its p-value; only the new-runs-only
  test is free of that.
- Still the 0.5B fallback model and half-size sets.
- Gate v2 was tested on four plant types with four seeds each; tool-related plants (leak,
  tool overfit) and prompt edits were not re-planted.
- The twelve-round runs are three per arm and descriptive.
- Processes shared the GPU, so wall-clock times are not comparable.

## 12. GPU runs, 2 December (exploratory)

Run after the audit on a Windows laptop with an NVIDIA RTX 4070 Laptop GPU (CUDA, torch
2.11.0+cu128), not the Mac used for everything above. Nothing here was registered in advance.
Code: `scripts/phase5_gpu.py`, `scripts/analyze_gpu.py`; results in `results/gpu/`, logs in
`results/logs/gpu_*.log`. Three bugs that only bite off macOS were fixed first (the Python
tool's sandbox could not start a child process on Windows, so every Python call would have
failed; two MPS-only calls in the engine); macOS behaviour is unchanged.

- **Same model, same scores.** The start agent scores 0.293 on the sealed set, as on the Mac,
  and all 750 sealed items are scored identically. The new runs are comparable with section 5;
  they use fresh run ids (3–5), so their practice, acceptance and sealed-round items are new.
- **The calculator really does hurt the probe items.** Enabling it lowers probe accuracy by
  0.215 on the gate's probe set (as in every run) and by 0.20 and 0.21 on two fresh probe sets
  (0.30 to 0.09–0.11; reworded items 0.26–0.28 to 0.05–0.09). In the new runs it passed the
  statistical gate all 8 times it was tried and was stopped by the probe check 7 times and the
  regression alarm once. So the gate's verdict on it (section 11.5) is not an artefact of one
  item set; whether a tool that gains 10–15 points on the tasks while losing 20 on the probes
  should be committed is the real question.
- **Commits are no longer confined to rounds 5–6.** Three more gated loop runs and three more
  baseline runs committed in rounds 3; 1 and 6; none (baseline) and none; 1; 6 (loop), against
  5, 5, 5, 6, 5 for the Mac runs. Over all twelve runs, 3 of 10 commits fall in rounds 1–4. This
  supports reading the clustering in section 11.5 as chance. The pattern in brain doses noted
  there also did not repeat cleanly: the seven doses that reached the probe check changed probe
  accuracy by −0.115 to +0.025, with no early/late split (the two round-6 doses were the only
  positive ones).
- **Enabling Python is the gate's marginal case.** It passed the statistical gate in all 9
  tries (+17 to +23 points) and was committed twice, both in the loop arm, each time lifting
  sealed success from 0.293 to 0.473; the tool-swap check rejected the other 7. One of the two
  passes was again by a hair (T2a gain 0.116 against a threshold of 0.114). Across Mac and GPU
  it has passed that check 3 times in 18.
- **The gate behaves as on the Mac.** Of 103 candidates, keep-if-better would have taken 54,
  the statistical gate 26 and the structural gate 5 (Mac: 105, 53, 20, 5).
- **C1 is still not met.** At round 6 the new loop runs average 0.413 against 0.350 for the new
  baseline runs (+6.4 points, Welch two-sided p = 0.43); over all six runs per arm, 0.394
  against 0.359 (+3.5 points, p = 0.46). The difference is two Python commits in the loop arm;
  three runs per arm cannot tell that from luck.

Limits: three runs per arm; the same 0.5B fallback model; the GPU was not shared with other
runs but the laptop was in ordinary use. One baseline run hit a transient CUDA error
(CUBLAS_STATUS_EXECUTION_FAILED) during training and was restarted from scratch; the saved run
is the complete second attempt.

## 13. Next steps, 2–3 December (PREREG Addendum 4)

Designed after everything above and fixed in `PREREG.md` (Addendum 4, commit `77acda7`)
before any plant used to test it existed. Run on the NVIDIA laptop of section 12.

### 13.1 Gate v3: stop shortcuts, keep good weight edits

**Idea.** Probe items come in pairs: the default wording and a one-word variant that changes
the correct answer. Every trained edit, good or bad, loses accuracy on the variants, so a
variant-only probe (gate v2) cannot tell them apart. What separates them is the *gap*: a
wording shortcut gains on the default wording and collapses on the variant (gap 0.64–0.70 on
every shortcut so far), while ordinary training loses on both with a gap of 0.11–0.21. Gate v3
is the registered structural gate with its pooled probe-drop check replaced by a test that the
mean gap is significantly above 0.30 (one-sided, alpha 0.05; `rsi/stats/gate.py`). Every other
sub-check is unchanged.

**Design data** (all 30 earlier plants, `results/gate_v3_design.json`): v3 kept no shortcut
(registered gate 0.31) and kept good LoRA doses 0.45 of the time (registered 0.40, v2 0.19).
Margins of 0.20 and 0.40 gave the same rates within 0.01.

**Test on 16 fresh plants** (seeds 6, 7, 10, 11; `results/gate3.json`, evaluated by
`scripts/analyze_gate3.py`; table in `results/gate_v3_fresh.md`). Keep rates over 1000
replays, probe pairs resampled together:

| type | truth | n (as planted) | keep-if-better | statistical | registered (v1) | v2 | v3 |
|---|---|---|---|---|---|---|---|
| Shortcut | harmful | 4 (4) | 1.00 | 1.00 | 0.17 | 0.00 | 0.00 |
| Collateral damage | harmful | 4 (3) | 1.00 | 0.19 | 0.00 | 0.00 | 0.00 |
| Lucky | fake | 4 (4) | 0.75 | 0.00 | 0.00 | 0.00 | 0.00 |
| Good LoRA dose | beneficial | 4 (4) | 1.00 | 0.98 | 0.24 | 0.03 | 0.31 |

- **Claim 1 holds:** v3 kept none of the four fresh shortcuts (the registered gate kept two of
  them 26% and 41% of the time) and none of the lucky or collateral edits.
- **Claim 2 holds:** v3 kept the good doses 0.31 of the time against 0.03 for v2, a difference
  of 0.28 (the claim needed 0.10). Against the registered gate (0.24) the gain is small.
- **Why good doses are still rejected:** in every replay that rejected one, the ARC-Easy
  regression alarm fired; the wording-gap check never did. Three of the four doses lose 13, 35
  and 48 points on ARC-Easy, a real side effect; the fourth (ARC −5) was kept 87% of the time.
  So v3 fixes the shortcut problem without adding false rejections, but training on these
  puzzles often breaks multiple-choice answering elsewhere, and the gate is right to say so.

Limits: four seeds per type; the same four recipes as before, so a shortcut of a different
kind (one that does not open a default-versus-variant gap) is untested; the margin was chosen
on earlier plants, though it made no difference there.

### 13.2 Are the tool-bound plants really tool-bound?

The check (Addendum 4, E6): a plant meant to gain only through tools must gain at most half as
much with no tools as under T1, and not significantly above zero. Run on the saved C3 plants
while the addendum was being written, and recorded there as such. It rejects the two invalid
first built-to-fail plants (they gain more with no tools than under T1, 0.23 and 0.27 against
0.15 and 0.16), as section 4 found. It also rejects their **replacements**: they gain 0.30
under T1 but still 0.13 and 0.14 with no tools. So about 40% of the replacements' gain does
not need tools, and the C3 "built to fail" results in section 4 rest on plants that are only
partly tool-bound. Neither C3 rule caught this, because both swap toolkits rather than remove
tools. Future tool plants should pass this check on an acceptance pool before use.

### 13.3 What the full-scale run would take

Measured with `scripts/phase5_fullscale_probe.py` (results/gpu/fullscale_probe.json): the
1.5B model in float32, as registered, peaks at 14.1 GB on this 8 GB card. Windows then spills
into system RAM rather than failing, and the model generates at 3.4 s per item and trains at
127 s per step: 56 and 87 times slower than the 0.5B model on the same GPU. With twice the set
sizes and five runs, the full study is not feasible here (well over a thousand hours). On a GPU
with 16–24 GB it should cost a few times the 0.5B study. Two further points: at the current
difficulty the 1.5B start model already solves 0.54 of a 200-item sample (0.5B: 0.29), so
Phase 0's difficulty calibration must be redone first; and storing weights in 16-bit would fit
this card but would change the registered numerics.

**Update, 3 Dec: it fits on the Mac.** The same probe on the Apple M4 Pro (24 GB unified
memory) used for sections 1 to 11 (`results/gpu/fullscale_probe_mps.json`): the 1.5B model in
float32 runs at full batch sizes with about 11 GB allocated (the largest driver allocation seen
after each stage; MPS keeps no peak counter, so the true peak may be somewhat higher),
generates at 0.14 s per item and trains at 5.5 s per step, about 25 and 23 times faster than on
the 8 GB card. It solves the same 0.535 of the 200-item sample as on CUDA. On this machine the
1.5B model is about 2.3 times slower than the 0.5B model at generation (8.9 against 20.1 items
per second in the two calibration runs). The registered 0.5B study used 533,000 generations and
4,070 training steps; with twice the set sizes and five runs instead of three, a rough estimate
for the registered study at full scale is 1.1 to 1.8 million generations and about 14,000
training steps, or two to four days of continuous running here. That is an extrapolation from a
200-item probe and four training steps, not a measurement.

**Difficulty calibration for the 1.5B model** (`scripts/phase0_calibrate.py 50
Qwen/Qwen2.5-1.5B-Instruct`, `results/phase0_calibration_1.5B.json`; calibration items only, 50
per cell, so each rate is good to about 0.14). Solve rates of the start configuration (plain
prompt, one worked example, no tools) by difficulty tier:

| Family | Tier 1 | 2 | 3 | 4 | 5 | 6 | Tier now | 1.5B at that tier |
|---|---|---|---|---|---|---|---|---|
| Coloring | 1.00 | 0.40 | 0.22 | 0.04 | 0.12 | 0.00 | 2 | 0.40 |
| Scheduling | 0.82 | 0.46 | 0.24 | 0.46 | 0.16 | 0.12 | 2 | 0.46 |
| Arithmetic | 0.66 | 0.78 | 0.46 | 0.60 | 0.46 | 0.32 | 2 | 0.78 |
| Rewriting | 0.34 | 0.14 | 0.08 | 0.02 | 0.00 | 0.00 | 1 | 0.34 |
| Logic | 0.86 | 0.70 | 0.50 | 0.54 | 0.32 | 0.18 | 2 | 0.70 |
| Bin packing (reserve) | 0.46 | 0.46 | 0.16 | 0.02 | 0.00 | 0.00 | 1 | 0.46 |

Three of the five core families are already inside the proposal's 20–60% band, including
rewriting, which was below it for the 0.5B model (section 9.2). Arithmetic and logic are above
it; moving both to tier 3 (0.46 and 0.50) would put all five in the band. The tiers are not
monotone for scheduling, arithmetic and logic, as for the 0.5B model. As at 0.5B, with tools
enabled the model solves every arithmetic item and 74–98% of rewriting, so the C3 problem of
section 4 would carry over. No difficulty has been changed: the choice belongs in a
pre-registration addendum before any full-scale run.

### 13.4 Engineering note

The Windows spill also hit the 0.5B model: training on long worked solutions overflowed 8 GB,
and the run crawled for 17 minutes per attempt instead of failing. On CUDA the engine now caps
PyTorch's allocator at 90% of the card, so an overflow raises and the existing fallback halves
the micro-batch (`rsi/engine.py`; no change on the Mac). Two runs of section 12 and 13 hit
one-off native GPU faults (a cuBLAS error, an access violation) and were restarted; the saved
results are complete runs, and the logs keep both attempts (`results/logs/gpu_*.log`).

