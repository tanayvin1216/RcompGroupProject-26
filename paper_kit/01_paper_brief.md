# Paper brief

A suggested shape for the paper. Everything here is a draft to edit; the numbers are exact
and come from `numbers.md`.

## The story in three sentences

When an AI agent edits itself and its score goes up, the score cannot say whether the agent
improved, got lucky, or learned the test. We built a small laboratory where the right answer
is known by construction and used it to show that score-based acceptance keeps fake and
harmful self-edits, that a simple wording-gap check stops them, and that a recursive
self-training loop does beat its non-recursive baseline but saturates instead of running
away. Along the way we found a cost that a sealed test set cannot see: every self-trained
model became less robust to rewording.

## Framing

The strongest framing is **a calibrated audit method and what it found**, not "we built a
self-improving agent". The paper's contribution is the measuring instrument (planted cases
with known answers, tests fixed in advance, replication on fresh plants) and four findings
it produced. This framing is also the accurate one: the registered hypotheses were written
as strict conjunctions and none passed in full as registered (see
`04_scope_and_limitations.md`), while the narrower results below are the ones that passed a test fixed in advance,
replicated on fresh plants, or worked as registered (`02_key_findings.md` grades each one). A paper built on those results is solid; a paper claiming the
original hypotheses were confirmed would not be.

## Title options

1. Did the Agent Really Improve? A Calibrated Audit of Self-Improvement with Planted Ground Truth
2. Score Gains Are Not Self-Improvement: Auditing a Self-Editing Language Agent Against Known Answers
3. A Calibrated Task-Graph Audit of Self-Improvement (the proposal's title)

## Draft abstract (about 200 words)

> When a language agent edits its own weights, prompts and tools and its score rises, the
> score alone cannot distinguish real improvement from luck, leakage or a learned shortcut.
> We study this in a laboratory where the answer is known by construction: a 0.5B open-weight
> model with a LoRA adapter, five families of generated puzzles graded by Python verifiers,
> and self-edits planted to be fake, harmful or beneficial. Hypotheses were pre-registered
> and each follow-up test was fixed before the data it was applied to. Three results stand out. First, keeping any edit that scores higher on a reused
> development set accepted 25 of 27 planted fake or harmful edits in every replay; all ten
> wording shortcuts also passed a statistical gate on fresh items. Second, a gate that tests
> the gap between default and reworded probe items rejected every fresh shortcut while
> keeping good weight edits 31% of the time, against 3% for a reworded-only
> probe. Third, a
> recursive data-feedback loop beat its budget-matched non-recursive baseline by 12.3 points
> (seven runs per arm, p = 0.0001), but its gains shrank round over round and three
> twelve-round runs gained nothing after round six.
> Every self-trained model also lost accuracy on one-word rewordings (0.27 to 0.15), a cost
> invisible to a sealed test set. The main study took about 14 accelerator hours on one laptop; code,
> data and the pre-registration are public.

## Contributions (for the end of the introduction)

1. **A laboratory with ground truth for self-improvement claims.** Planted self-edits and
   planted systems whose correct verdict is known, verifier-graded tasks, a sealed test set disjoint from all practice, acceptance and
   training items, and three edit channels (weights, procedure, tools) in one loop.
2. **Evidence that score-based acceptance is unsafe**, replicated on three independent sets
   of planted edits, including a class of edit (wording shortcuts) that fresh held-out items
   and a multiple-comparison bar cannot catch.
3. **Gate v3, a wording-gap check** that separates shortcuts from ordinary training, tested
   on fresh plants with both claims fixed in advance. (The check itself never rejected a good
   edit; the gate as a whole still rejects most of them through its ARC-Easy alarm.)
4. **A clean replication showing recursion helps**: the loop beats its non-recursive
   baseline on seven new runs per arm. Descriptively, its gains then shrink and twelve-round
   runs plateau.
5. **A robustness cost of self-training** that sealed default-wording evaluation misses.
6. **Calibrated criteria and a transfer predictor**: a brain-share criterion that attributes
   gains to weights or scaffold as registered, and gradient inner products that rank cross-family transfer in
   log-likelihood (rank correlation 0.945).

## Section outline

| Section | Content | Figures and tables | Findings |
|---|---|---|---|
| 1. Introduction | The question; why scores are not enough; the laboratory idea; contributions | fig01 | – |
| 2. Related work | Self-improving agents and RSI benchmarks; selection noise and benchmark reuse in self-improvement; attribution of harness against weight gains; transfer graphs and gradient predictions; self-training collapse | – | – |
| 3. Laboratory | Agent triple; task families and verifiers; splits; the loop and its baseline; acceptance rules; planted edits; pre-registration | fig01, tab01 | 8 |
| 4. Score-based acceptance is unsafe | Planted edits under each rule, three plant sets | fig06, tab10, tab17 | 1 |
| 5. A gate that stops shortcuts | Pooled probes miss shortcuts; the wording gap; gate v3 on fresh plants | fig07, fig06b, tab12, tab13 | 2 |
| 6. Does recursion help? | Loop against baseline; mechanism; contraction; plateau | fig02, fig03, fig04, tab03, tab06, tab08 | 3, 4 |
| 7. The hidden cost of self-training | Reworded probes, both arms | fig05, tab09 | 5 |
| 8. Measuring what kind of improvement | Criteria calibration; brain share; gradient transfer ranking | fig08, fig09, tab02, tab14 | 6, 7 |
| 9. Limitations | Scale, registered verdicts, repaired criteria, plant coverage | – | see `04_scope_and_limitations.md` |
| 10. Conclusion | Three recommendations below | – | – |
| Appendix | Example items per family, full per-edit tables, relatedness matrix, compute ledger, 1.5B feasibility | tab04, tab05, tab07, tab09, tab11, tab13, tab15, tab16 | – |

## Related work: where each finding sits

Reference numbers are the proposal's, kept in `references.bib`.

- **Self-improving agents and RSI evaluation** [1–9]: Good's intelligence explosion, STOP,
  the Darwin Gödel Machine, and the 2026 RSI benchmarks. Position: these measure whether a
  score rises; this work asks whether a rise can be trusted, using known answers.
- **Selection noise and benchmark reuse** [10–12, 34]: the winner's curse in self-improvement
  loops, anytime-valid acceptance tests, reusing benchmarks, the reusable holdout. Finding 1
  is the planted-case demonstration; finding 2 goes past what any fresh-item test can do,
  since a shortcut's gain is real on the tested wording.
- **Attribution of gains** [13–17, 29]: failure traces with frozen weights, harness-delta
  attribution, component interference, when weight training should begin, Shapley values.
  Finding 6 (brain share) belongs here.
- **Tool robustness** [18] and **breadth of transfer** [19–23]: RoTBench, SelfImprove-Bench,
  task groupings, TracIn, LoRA transfer probes. Finding 7 belongs here.
- **Dynamics of recursion** [24–28]: recursive criticality, economics of RSI, dynamics of
  intelligence explosions, "amplifies but does not compound", rise-and-collapse in
  self-training. Findings 3 to 5 belong here: the loop beats its baseline, contracts, and
  pays in robustness.
- **Infrastructure** [30–36]: spectral graph theory, intersection-union tests, Qwen2.5,
  LoRA, self-taught programming, GSM8K, ARC.

## Three recommendations the data support (for the conclusion)

1. Do not accept a self-edit because a score rose, even on fresh items with a
   multiple-comparison bar: test paired rewordings and look at the gap.
2. Report a self-improving loop against a budget-matched non-recursive baseline, and for
   more rounds than the headline: here the advantage was real and the growth was not
   compounding.
3. Track robustness to rewording alongside the sealed score for any self-trained model.

## Style notes

- Use "planted" for edits and systems with known answers, "fixed in advance" for tests in
  `PREREG.md`, and "replication" only for the seven new runs per arm.
- Give the sample size with every p-value.
- Say "0.5B model" in the abstract and the setup; do not generalise to larger models.
- The proposal names a team of eight at NCSSM; the author list and affiliations are for the
  team to supply.
