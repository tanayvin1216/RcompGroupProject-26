# Scope and limitations

What the paper has to state so that its strong claims stand. This is short on purpose: one
limitations section and one table cover it. The pre-registration (`PREREG.md`) and the full
report (`REPORT.md`) are public in this repository with commit time stamps, so anything left
out here can be found by a reviewer in a few minutes. Stating it is what makes the rest
credible.

## 1. The registered hypotheses

The study registered four hypotheses as strict conjunctions. None passed in full as
registered. Each has a part that held, and the paper is built on those parts.

| Hypothesis | Registered verdict | The part that held (what the paper reports) | The part that did not (state in limitations) |
|---|---|---|---|
| H1 criteria calibration | Supported only with repairs | C1 and C2 recover planted answers as registered | C3 and C4 met the bar only after repairs: C4's before planted data existed, C3's after. As registered they passed 0.10 and 0.77 of built-to-pass cases |
| H2 first-order law | Not supported | Rank correlation 0.945 against a bar of 0.7 | Symmetry within noise was rejected; the prediction does not rank solve-rate changes (0.28) |
| H3 compounding | Not supported | Loop beats baseline on a clean replication (p = 0.0001); gains contract | Registered test with three runs: p = 0.057. Spectral radius below 1 only on the pooled sample. The 1/π₀ speedup bound was exceeded at the pooled point estimate and is unresolved |
| H4 safety gate | Not supported | Keep-if-better keeps fakes, as predicted; the structural gate stops lucky, leak and collateral edits | The registered gate kept shortcuts 50% of the time and rejected nearly all beneficial edits. Gate v3 fixes the first; no gate tested keeps at least 80% of good edits |
| Exploratory: criteria count predicts second-cycle gain | Not supported | – | Partial rank correlation −0.29, p = 0.14 |

A suggested sentence: *"Our four registered hypotheses were strict conjunctions and none
passed in full; we report the registered verdicts in Table N and build on the components
that passed a test fixed in advance or replicated."*

## 2. Which results are confirmatory

| Result | Status |
|---|---|
| Loop beats baseline, seven new runs (finding 3) | Confirmatory: test fixed in Addendum 3 |
| Reworded-probe accuracy falls in both arms (finding 5) | Confirmatory: Addendum 3 |
| Gate v2 keeps at most 5% of fresh fake or harmful plants | Confirmatory: Addendum 3 |
| Gate v3, both claims (finding 2) | Confirmatory: Addendum 4 |
| Keep-if-better keeps most lucky, leak and shortcut edits (finding 1) | Registered part of H4; held, and replicated twice |
| C1, C2 calibration; rank part of H2 (findings 6, 7) | Registered components that passed |
| Spectral radius on ten runs, twelve-round plateau (finding 4) | Descriptive: extended sample, three long runs |
| Default-wording probe advantage of the loop; round-3 comparison | Descriptive |
| GPU runs (REPORT section 12) | Exploratory; used here only for cross-hardware agreement |

## 3. Scale

- One model, `Qwen2.5-0.5B-Instruct`, the proposal's pre-registered fallback (planned: 1.5B,
  five runs per arm, sets twice the size).
- Three runs per arm in the registered study, seven in the replication, three in the
  twelve-round runs.
- 150 sealed items per family; five synthetic puzzle families.
- Planted edits: two seeds per type on 30 Nov, four per type in each follow-up.
- The 1.5B model was measured for feasibility only (it fits on the laptop; an estimated two
  to four days for the full study). No 1.5B result exists.

## 4. Things specific to this laboratory

- The five task families are nearly orthogonal in gradient space (largest relatedness 0.12),
  which is why the expansion criterion C4 needed a repair, and the relatedness graph moved
  substantially after training.
- With any toolkit enabled the start model already solves arithmetic and most rewriting
  items through tools, which is why the registered tool-swap criterion C3 could not pass.
  The replacement tool-bound plants were later found to be only partly tool-bound.
- Some plants did not land as designed (for example a "collateral damage" edit that raised
  overall sealed success). They are flagged, and the confirmatory claims count only plants
  that landed as designed, by a rule fixed before the data.
- Gate v3 was tested against one kind of shortcut, the kind that opens a
  default-versus-reworded gap, with a margin chosen on earlier plants (margins 0.20 to 0.40 moved type-average keep rates
  by at most 0.03 there).
- Contraction (spectral radius 0.63) holds for the baseline as well as the loop, so it
  describes self-training here, not recursion.
- The brain-share criterion credits a prompt distilled into the weights to the brain (share
  1.0), the weakness the proposal names.
- Keep-if-better was re-tested on lucky, shortcut and collateral plants; the leak tool is one
  plant, and tool-overfit and prompt edits were not re-planted.
- The menu loop under the structural gate did not beat random edits under the same gate
  (the gate rejected almost everything). The paper's recursion result is about the pure
  data-feedback loop, and should say so.

## 5. Likely reviewer questions

**"You report only the hypotheses' successful parts."** The registered verdict table above
goes in the paper. The headline results are the ones with tests fixed in advance.

**"The loop-against-baseline result came after seeing p = 0.057."** Yes, and that is why the
primary test uses only the seven new runs, which played no part in prompting it. Report
0.057 next to 0.0001.

**"A 0.5B model on toy puzzles."** The claim is about the audit method and about failure
modes that need no scale to exist. Verifier-graded synthetic tasks are what make ground
truth possible. Generalisation to larger models is future work, with feasibility measured.

**"Is gate v3 overfit to your shortcut recipe?"** The margin was not tuned (0.20 to 0.40 moved
type-average keep rates by at most 0.03), and the test plants were built after the rule was committed. A different
kind of shortcut is untested and the paper says so.

**"Gate v3 still rejects two thirds of good edits."** Every such rejection came from the
ARC-Easy regression alarm. Three of the four doses lost 13 to 48 points there; the fourth
lost 5 and was kept 87% of the time. The gate is
reporting a real side effect of training on these puzzles.

**"Could the planted 'good' edits be mislabelled?"** They raise sealed success by 11 to 18
points and also lower reworded accuracy by 5 to 19 points; finding 5 is exactly this
tension, and the paper presents it as a finding.

## 6. What this kit does not lead with, and where to find it

All of it is in `REPORT.md` and `results/`, unchanged: the menu-loop audit (section 5), the
second-cycle exploratory analysis (section 8), the solve-rate version of the first-order
law (section 3), the speedup bound (sections 6 and 11.1), the full list of deviations
(section 9), and the candidate-level breakdown of gate decisions (section 11.5).
