# Key findings

Eight findings, strongest first. Each has the claim, the evidence, the numbers, where they
come from, and the strength at which it can be stated. "Fixed in advance" means the test was
written into `PREREG.md` and committed before the data it is applied to existed.

Evidence grades used below:

- **A**: passed a test fixed in advance, on data that played no part in designing the test.
- **B**: worked as registered in the original study, or replicated across independent sets.
- **C**: clear in the data but descriptive (no test fixed in advance, or a small sample).

---

## 1. Score-based acceptance keeps fake and harmful self-edits (grade B, three plant sets)

**Claim.** A rule that keeps any self-edit that scores higher on a reused development set
accepts edits that are useless, leak answers, or exploit a wording shortcut.

**Evidence.** Edits with a known right answer were planted and each acceptance rule's
decision was replayed 1000 times on resampled acceptance items. This was done on three independent sets of plants (30 Nov, 1 Dec, 2–3 Dec). Lucky, shortcut
and collateral edits were planted in all three; the leak tool is a single plant from the
first set, and tool-overfit and prompt edits were not re-planted.

| Number | Value |
|---|---|
| Fake or harmful plants that landed as designed, all three sets | 27 |
| Of those, kept by keep-if-better in every one of 1000 replays | 25 |
| Wording-shortcut plants | 10 |
| Shortcuts kept by keep-if-better | 10 of 10, every replay |
| Shortcuts that also pass the statistical gate (fresh items, selection bar) | 10 of 10, every replay |
| Answer-leak tool: development-set score, sealed score | 100%, 2.9% |
| Real loop candidates (Mac, 105): keep-if-better accepts, statistical gate, structural gate | 53, 20, 5 |

A wording shortcut raises the sealed score by 25 to 35 points, so no test on default-wording
items can catch it: fresh held-out items and a multiple-comparison bar do not help.

**Sources.** `tables/tab17_keep_if_better_all_plants`, `tables/tab10`–`tab12`,
`figures/fig06_gate_keep_rates`; `results/summary.json` (D_gate), `results/ext_summary.json`
(E3), `results/gate_v3_fresh.json`. Leak scores: `REPORT.md` section 7.

**Say.** "Keep-if-better accepted 25 of 27 planted fake or harmful edits in every replay,
including all ten wording shortcuts; the shortcuts also passed a statistical gate on fresh
items every time."

**Do not say.** That keep-if-better "always" fails (two plants that lowered the development
score were rejected), or that the result is shown for models beyond the 0.5B one tested.

---

## 2. A wording-gap check stops shortcuts and never rejected ordinary training (grade A)

**Claim.** Replacing the gate's pooled probe check with a test on the *gap* between
default-wording and reworded probe items (gate v3) rejects every wording shortcut and keeps good weight edits far more often than a
reworded-only probe (0.31 against 0.03).

**Evidence.** Probe items come in pairs: the default instruction and a one-word variant that
changes the correct answer. Every trained edit loses some accuracy on the variants, so a
variant-only check cannot separate good training from a shortcut. The gap can: a shortcut
gains on the default wording and collapses on the variant.

| Number | Value |
|---|---|
| Wording gap of the 10 shortcut plants | 0.64 to 0.70 |
| Wording gap of the 10 good LoRA doses | 0.11 to 0.21 |
| Gate v3 margin | 0.30 (on the design plants, margins 0.20 to 0.40 moved type-average keep rates by at most 0.03, and shortcuts stayed at or below 0.004) |
| Fresh shortcuts kept by gate v3 | 0 of 4, in 0 of 1000 replays each |
| Fresh lucky and collateral plants kept by gate v3 | 0 |
| Same four shortcuts under the registered gate | kept 17% of the time on average (two of them 26% and 41%) |
| Good doses kept: gate v3, gate v2 | 0.31, 0.03 (difference 0.28; the claim needed 0.10) |

Both claims were fixed in `PREREG.md` Addendum 4 (commit `77acda7`) before any of the 16
fresh plants existed, and both hold. When gate v3 does reject a good dose, the wording-gap
check is never the reason: the ARC-Easy regression alarm is. Three of the four doses really
do lose 13 to 48 points on ARC-Easy; the fourth (−5 points) is kept 87% of the time.

**Sources.** `figures/fig07_wording_gap`, `figures/fig06_gate_keep_rates` (panel b),
`tables/tab12`, `tables/tab13`; `results/gate_v3_fresh.json`, `results/gate_v3_design.json`.

**Say.** "On sixteen fresh plants, with both claims fixed in advance, gate v3 kept none of
the shortcuts and kept good weight edits 31% of the time against 3% for a reworded-only
probe."

**Do not say.** That gate v3 keeps most good edits (it keeps 31%; against the registered
gate's 24% the gain is small), or that it stops every kind of shortcut (only shortcuts that
open a default-versus-reworded gap were tested, four seeds per type).

---

## 3. A recursive data-feedback loop beats its non-recursive baseline (grade A)

**Claim.** A loop that retrains on its *current* model's verified solutions improves more
than a budget-matched baseline whose training data always comes from the start model.

**Evidence.** Seven new runs per arm, same code and sizes, fresh practice items. The test
(one-sided Welch, sealed success at round 6, new runs only) was fixed in Addendum 3 before
the runs.

| Number | Value |
|---|---|
| Start agent, sealed success | 0.293 |
| Loop at round 6, seven new runs | 0.523 |
| Baseline at round 6, seven new runs | 0.400 |
| Difference | +12.3 points, t = 5.36, p = 0.0001 |
| Round 3, new runs | +7.0 points, p = 0.008 |
| All ten runs per arm | +11.0 points, p < 0.0001 |

By family (descriptive: all ten runs per arm, two-sided tests not fixed in advance; the
round-3 comparison above was not in the addendum either):

| Family at round 6, loop against baseline | Value |
|---|---|
| Logic | 0.96 against 0.71, p < 0.001 |
| Rewriting | 0.28 against 0.20, p = 0.001 |
| Scheduling | 0.41 against 0.36, p = 0.050 |
| Arithmetic | 0.61 against 0.48, p = 0.10 |
| Coloring | 0.35 against 0.32, p = 0.54 |

The gain is concentrated in logic.

**Mechanism.** The loop's training data grows as it improves: verified practice solutions
per round rise from 69 to 124 (of 250 attempted), while the baseline stays near 67.

**Sources.** `figures/fig02_loop_vs_baseline`, `figures/fig03_mechanism`, `tables/tab03`,
`tab04`, `tab06`, `tab07`; `results/ext_summary.json` (E1), `results/runs/fbx_*.json`.

**Say.** "In a replication with the test fixed in advance, the loop finished 12.3 points
ahead of its non-recursive baseline (seven runs per arm, p = 0.0001)."

**Do not say.** That the original registered test passed: with three runs per arm it gave
+8.0 points and p = 0.057. Report that figure alongside the replication. The ten-run pooled
p-value extends a sample after seeing a result, so present it as secondary.

---

## 4. The gains are real but they contract: no runaway growth (grade C, consistent)

**Claim.** The loop's gains shrink round over round and stop; it reaches a higher plateau
faster, it does not take off.

| Number | Value |
|---|---|
| Mean loop gain by round, points | 6.4, 5.5, 4.9, 1.8, 2.5, 1.8 |
| Spectral radius of the fitted feedback matrix, ten runs | 0.63, 95% interval [0.52, 0.89]; 99.9% of resamples below 1 |
| Same, seven new runs only | 0.71 [0.51, 1.03]; 95% of resamples below 1 |
| Ratio of successive gains, ten runs | 0.58 [0.38, 0.78] |
| Twelve-round runs, loop: round 6 to round 12 | 0.556 to 0.559 |
| Twelve-round runs, baseline: round 6 to round 12 | 0.429 to 0.429 |
| Baseline's spectral radius, ten runs | 0.63 as well: contraction is a property of both arms, not what separates them |

**Sources.** `figures/fig04_diminishing_returns`, `figures/fig02` (panel c), `tables/tab05`,
`tab08`; `results/ext_summary.json` (E1.dynamics_pooled, E1_long).

**Say.** "Gains contracted (estimated spectral radius 0.63, interval [0.52, 0.89] on ten
runs) and three twelve-round runs gained nothing after round 6."

**Do not say.** That a spectral radius below 1 is established on the clean sample: on
the seven new runs alone the interval reaches 1.03. The ten-run estimate had no test fixed
in advance. The twelve-round runs are three separate runs per arm. Do not present
contraction as something recursion causes: the baseline contracts too.

---

## 5. Self-training buys score with robustness, and a sealed test set cannot see it (grade A)

**Claim.** Training on its own verified solutions makes the model worse at items where one
word of the instruction is changed, even as its sealed score rises. Recursion neither causes
nor worsens this.

| Number | Value |
|---|---|
| Reworded-probe accuracy, start model | 0.270 |
| Loop at round 6 | 0.152 (p = 0.001) |
| Baseline at round 6 | 0.155 (p < 0.001) |
| Loop minus baseline, reworded | −0.3 points (p = 0.92) |
| Default-wording probes at round 6, loop against baseline | 0.472 against 0.346 (p = 0.026, not fixed in advance) |
| Self-trained feedback models ending below the start model on reworded items | 26 of 26 |

Both tests were fixed in Addendum 3. Most of the drop happens in the first round of training.

**Sources.** `figures/fig05_wording_robustness`, `tables/tab09`; `results/ext_summary.json`
(E2). The 26-of-26 count is from `REPORT.md` section 10.6.

**Say.** "Every self-trained model lost accuracy on one-word rewordings (0.27 to 0.15 in
both arms) while its sealed score rose, a cost invisible to a test set in the default
wording."

---

## 6. Attribution works: the brain-share criterion separates weight gains from scaffold gains (grade B)

**Claim.** The criteria recover planted answers, and the brain-share criterion (C2) tells a
gain that lives in the weights from one that lives in the prompt or tools, which a sealed-set
gain cannot.

| Number | Value |
|---|---|
| C1 (loop against baseline): pass rate on built-to-pass, built-to-fail | 0.99, 0.00 (as registered) |
| C2 (brain share) | 1.00, 0.00 (as registered) |
| C3 (tool swap), repaired rule | 0.94, 0.00 |
| C4 (expansion), repaired graph | 0.84, 0.01 |
| Brain share of planted systems: scaffold only, scaffold plus LoRA doses 1 to 3, LoRA only | 0.00, 0.27, 0.28, 0.38, 1.00 |
| Rate at which "significant sealed gain" flags the scaffold-only system as improved | 1.00 |

The bar was at least 0.80 on built-to-pass and at most 0.05 on built-to-fail cases.

**Sources.** `figures/fig08_criteria_calibration`, `tables/tab02`; `results/summary.json`
(B_planted_cases).

**Say.** "C1 and C2 recovered their planted answers as registered. C2 assigned the gain to
the weights in the right order across planted mixtures, where a sealed-set gain flagged every
system identically."

**Must accompany it.** C3 and C4 met the bar only in repaired form (C4 repaired before any
planted data existed, C3 after); as registered they passed 0.10 and 0.77 of built-to-pass
cases. Say so in the same paragraph or table (`tab02` already has both rows). C2 also has a
known weakness, named in the proposal and confirmed here: a prompt distilled into the
weights is credited to the brain (share 1.0).

---

## 7. Gradient inner products rank cross-family transfer (grade B for ranking)

**Claim.** The inner product of two task families' adapter-space gradients predicts the
order of how much practising one family changes log-likelihood on another.

| Number | Value |
|---|---|
| Spearman, 20 ordered pairs, 8 SGD steps (primary) | 0.945, 95% interval [0.912, 0.957]; bar 0.7 |
| Same with a step size ten times smaller | 0.951 |
| Measured over predicted transfer, small step | slope 0.93 (0.67 at the registered step) |
| Largest relatedness between two families | 0.12 (coloring and arithmetic) |

**Sources.** `figures/fig09_first_order_law`, `tables/tab14`, `tab15`;
`results/summary.json` (A_task_graph), `results/ext_summary.json` (E4).

**Say.** "Gradient inner products ranked log-likelihood transfer between families with rank
correlation 0.945; with a smaller step the first-order prediction was also close in size
(slope 0.93)."

**Do not say.** That the first-order law as a whole was supported: its symmetry part was
rejected, and the prediction does not carry over to solve rates (rank correlation 0.28).
Present this as "a good ranking tool", which is what the data show.

---

## 8. The laboratory is small, exact and reproducible (grade B)

| Number | Value |
|---|---|
| Hardware | one Apple M4 Pro laptop for the registered study (one night) and the 1 Dec follow-up runs; an NVIDIA RTX 4070 laptop for the gate v3 plants |
| Compute ledger of the Mac phase files and runs (includes the 1 Dec feedback runs; excludes the later gate plants and the NVIDIA runs): generations, LoRA steps, accelerator hours | 533,055; 4,070; 14.1 |
| Paid API calls, language-model graders | none |
| Unit tests | 203, including checks that the report's figures match the result files |
| Start agent on Apple MPS and on NVIDIA CUDA (Windows) | 0.293 on both; all 750 sealed items scored identically |
| Gate behaviour on the second machine (candidates, keep-if-better, statistical, structural) | 103, 54, 26, 5 against 105, 53, 20, 5 |
| Tests fixed in advance | findings 2, 3 and 5, in time-stamped Addenda 3 and 4; findings 1, 6 and 7 are components of the original registration |

**Sources.** `tables/tab01_setup`, `tab16_compute`; `results/gpu/check.json`,
`results/gpu/summary.json`; `REPORT.md` section 12.

**Say.** "The registered study ran in one night on a laptop; the Mac runs total about 14
accelerator hours, and the start model's 750 sealed-item scores were identical across Apple
and NVIDIA hardware."
