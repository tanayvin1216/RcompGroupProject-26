# A Calibrated Task-Graph Audit of Self-Improvement

RComp 2026 group project. A small laboratory in which the answer to "did the agent really
improve?" is known by construction: an open-weight model, six families of generated puzzles
graded by Python verifiers, and a self-improvement loop that may edit its weights (LoRA), its
prompting procedure and its tools.

- `PREREG.md` — hypotheses, thresholds and design choices, frozen before the main runs.
- `REPORT.md` — results.
- `results/summary.json`, `results/tables.md`, `results/figures/` — everything the report cites.
- `results/ext_summary.json`, `results/ext_tables.md` — the follow-up runs of 1 Dec (report section 11).

## Layout

| Path | What it holds |
|---|---|
| `rsi/tasks/` | Six task families (generator, verifier, reference solver, probes), disjoint splits, GSM8K and ARC-Easy loaders |
| `rsi/tools/` | Toolkits T1, T2a, T2b, T3, the Python sandbox, the planted decoy tool |
| `rsi/prompts.py` | Prompt templates and worked examples (the procedure) |
| `rsi/engine.py` | Frozen base model plus one LoRA adapter: batched greedy decoding, log-likelihood, adapter-space gradients, training |
| `rsi/agent.py` | The agent triple (brain, procedure, toolkit) and the cached evaluation lab |
| `rsi/loop.py` | Typed edit menu, proposer, the three acceptance rules, loop, baseline, data-feedback loop |
| `rsi/stats/` | Criteria C1–C4, task-graph statistics, feedback matrix and speedup, gate rules |
| `scripts/` | One script per phase, the analysis script and the power simulation |
| `configs/fallback.yaml` | Every size and hyperparameter |

## Reproduce

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch transformers peft accelerate numpy scipy matplotlib datasets pytest pyyaml
.venv/bin/python -m pytest -q tests                      # 198 unit tests, no model needed (incl. report-vs-results checks)
PYTHONPATH=. .venv/bin/python scripts/power_sim.py       # planning simulation
PYTHONPATH=. .venv/bin/python scripts/phase0_calibrate.py
PYTHONPATH=. .venv/bin/python scripts/phase0_pilot.py
PYTHONPATH=. .venv/bin/python scripts/phase1_map.py      # task graph, H2
scripts/run_all.sh                                       # Phases 2 and 3, gate, second cycle (run_side/third/fourth/fifth.sh are the parallel chains used on the night)
PYTHONPATH=. .venv/bin/python scripts/analyze.py         # summary, tables, figures
PYTHONPATH=. .venv/bin/python scripts/phase4_extend.py   # follow-up: replication runs, probes, 12-round runs
PYTHONPATH=. .venv/bin/python scripts/phase4_gate2.py    # follow-up: fresh gate plants
PYTHONPATH=. .venv/bin/python scripts/analyze_ext.py     # follow-up tables and figure
PYTHONPATH=. .venv/bin/python scripts/phase5_gpu.py check menu   # 2 Dec, NVIDIA GPU: probe check + 6 more gated runs
PYTHONPATH=. .venv/bin/python scripts/analyze_gpu.py     # GPU runs next to the Mac runs (REPORT section 12)
```

Every stage is resumable: generations are cached in `results/cache.sqlite` and finished cases
and runs are skipped. The whole study took one night on an Apple M4 Pro (24 GB). No paid API is
used and no language model grades anything. The section 12 runs used an NVIDIA RTX 4070 Laptop GPU on Windows (CUDA);
the code picks MPS, then CUDA, then CPU.
