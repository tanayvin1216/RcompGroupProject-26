# Paper kit

Everything needed to write the research paper for the RComp 2026 project *A Calibrated
Task-Graph Audit of Self-Improvement*, without reading the code or the lab notebook.

The kit leads with the results that held up: the ones that passed a test fixed in advance,
replicated on fresh data, or worked exactly as registered. Start with the brief, quote
numbers only from `numbers.md`, and read `04_scope_and_limitations.md` before you write the
abstract.

## Read in this order

| File | What it is | Use it for |
|---|---|---|
| `01_paper_brief.md` | Suggested title, abstract, contribution list and a section-by-section outline that says which figure, table and numbers go where | The skeleton of the paper |
| `02_key_findings.md` | Eight findings, each with the claim in one sentence, the evidence, the exact numbers, the source file and the wording that is safe to use | Results section |
| `03_methods.md` | The full method, taken from the code: agent, task families with example items, splits, the loop, the acceptance rules, the criteria, the statistics, and a glossary | Methods section and appendix |
| `04_scope_and_limitations.md` | What the paper must state about scale, pre-registration and the hypotheses that were not supported, plus answers to likely reviewer questions | Limitations section, rebuttal |
| `05_figures_and_tables.md` | Every figure and table with a ready caption and the data behind it | Figures, tables, captions |
| `numbers.md` / `numbers.json` | 183 quotable numbers, each with the result file it comes from | Any number you type |
| `references.bib` | The proposal's reference list as BibTeX | Related work |

## Folders

| Path | Contents |
|---|---|
| `figures/` | Nine figures, each as 300 dpi PNG and vector PDF |
| `tables/` | Seventeen tables, each as CSV, Markdown and LaTeX (`booktabs`), plus two long-format data files for re-plotting (`data_runs_long.csv`, `data_wording_gap.csv`) |
| `build_kit.py` | Regenerates every figure, table and number from `../results/` |

## Where the underlying material lives

| Path (from the repo root) | Contents |
|---|---|
| `REPORT.md` | The full lab report, every result including the ones this kit does not lead with |
| `PREREG.md` | Hypotheses, thresholds and the four addenda, with commit times as time stamps |
| `rsi_audit_proposal_8.pdf` | The original proposal |
| `results/` | Raw result files: one JSON per run in `results/runs/`, phase files, gate replays, GPU runs, logs |
| `results/summary.json`, `results/ext_summary.json` | The analysis scripts' full output |
| `rsi/`, `scripts/`, `tests/`, `configs/` | The code, one script per phase, 203 unit tests, every hyperparameter |

## Rebuilding

```bash
PYTHONPATH=. .venv/bin/python paper_kit/build_kit.py
```

About ten seconds, no model or GPU. The script reads only the committed result files and
cross-checks its own reading of the run files against the analysis scripts' summaries, so the
kit cannot drift from the data. If a figure needs restyling, edit the script, not the image.

## Two rules for writers

1. **Quote numbers from `numbers.md`.** Each one names its source file. If a number you want
   is not there, add it to `build_kit.py` so it is traceable.
2. **Keep each claim at the strength given in `02_key_findings.md`.** Every finding there has
   a "say" line and a "do not say" line. The study is pre-registered and the registration is
   public in this repository, so a claim stronger than the evidence is easy for a reviewer to
   check and costs more than it gains.
