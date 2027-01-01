# LLM Accessibility Evaluation

A framework and test harness for evaluating large language models (LLMs) on **accessible
software engineering**: writing, repairing and auditing user-interface code against WCAG 2.2,
keeping accessibility requirements during long agentic coding sessions, and judging alt text
for blind and low-vision users.

Most comparisons of LLMs use static leaderboards that ignore accessibility. Studies of LLMs and
accessibility usually test one or two models in short exchanges and rarely report cost. This
project measures accessibility the way it
matters in practice: with real browser checks, over long sessions, with bias-controlled
judging, and per dollar and second.

> **Status:** the evaluation has been run locally at $0 in November 2026. It used eight free
> open-weight models (4–21B parameters, six families), served by llama.cpp on one 8 GB consumer
> GPU. The results, the run data and the paper are in this repository; see
> [Paper and results](#paper-and-results). The hosted run with frontier models, which the
> harness also supports, has not been made, because it needs an API budget.
> In December 2026 long sessions with two further models were run on a second computer; the paper
> reports four of the six sets in one paragraph, and they are not part of the eight-model study.

## Paper and results

The paper is *Accessible Software Engineering with Self-Hosted LLMs: Measuring Drift, Bias and
Cost*, by Fezan Rasool (LUMS), Talha Hanif Butt (University of Udine), Muhammad Zeeshan (LUMS),
Ali Faheem (LUMS), Faizad Ullah (Forman Christian College) and Murtaza Taj (LUMS).
It is our submission to SE4All
2027, a workshop of ICSE 2027. The tag `se4all-2027-submission` marks the submitted version.

| What | Where |
|---|---|
| Paper | `paper-local/main.pdf`; self-contained LaTeX in `paper-local/final-latex.zip` |
| Tables, figures and every number in the paper | `experiments/results/local-run-2026-11/` (`summary.md`, `results/`, `figures/`); the numbers of the later long sessions are in `results/e2_sizes_values.tex` there. The count of models that claim conformance for pages that fail axe-core's rules (Section VI) is not in this folder: `experiments/tests/test_axe_only_claims.py` makes it from the run data |
| Run data: call log, generated and repaired pages, E2 transcripts, E3 judgments, scores | `experiments/runs/` |
| Raw responses of the study machine: 14,656 answered calls, of which 14,628 are study calls and 28 setup checks. The files also hold the request, except for the 1,500 E2 and 276 pilot calls | `raw_responses_local-run-2026-11.tar.gz` in the [`se4all-2027-submission` release](https://github.com/fezancs/llm-accessibility-eval/releases/tag/se4all-2027-submission); extract it inside `experiments/` |
| Raw responses of the 59 E2 history-control calls (2026-12-18). Their requests are not stored: `experiments/harness/e2_history_controls.py` builds each one from the E2 transcripts | `raw_responses_e2-history-controls-2026-12.tar.gz` in the same release; extract it inside `experiments/` |
| Raw responses of the 12 calls of the E2 pilot of Qwen2.5-VL 7B (2026-12-19). The paper counts them as study calls: 14,640 answered in all. Their requests are not stored; the session is in `experiments/runs/pilot/transcripts/local-qwen25vl-7b/run0.json` | `raw_responses_e2-pilot-qwen25vl-2026-12.tar.gz` in the same release; extract it inside `experiments/` |
| Later long sessions (E2) on a second computer, December 2026: Qwen3 14B, Qwen3 8B again, and Qwen4-35B-A3B with a 32,768-token and with a 262,144-token window. They are not part of the eight-model study; the paper reports them in one paragraph of Section V-B. Two more sets with Qwen3 14B (finished on 24 December 2026) are kept for an extended version: the paper only says that they were run, their records are not in this repository, and `experiments/DEVIATIONS.md` (2026-12-25) says what they showed | Run data (call logs, score rows, transcripts, records of the run script): `experiments/runs/e2-sizes-2026-12/`, one folder per checkout that ran them (`qwen3` holds Qwen3 14B and Qwen3 8B again; `qwen4` and `qwen4-w256k` hold one set each). Report of all four sets: `experiments/results/e2-sizes-2026-12-qwen4-w256k/report.md`; `replies.jsonl` in the same folder holds the last reply of every step without a tool call, read and sorted by the AI assistant Claude, not by a person (`says_done`). `experiments/results/e2-sizes-2026-12/` and `experiments/results/e2-sizes-2026-12-qwen4/` hold the two earlier states of the report. Scripts: `experiments/local/run_e2_sizes.sh` (run three times, each time in a checkout of its own), `experiments/local/e2_sizes_report.py` and `experiments/local/e2_sizes_values.py` (the numbers in the paper). Plan and reporting rules: `experiments/DEVIATIONS.md` (2026-12-19, 2026-12-20, 2026-12-22, 2026-12-25) |
| Raw responses of the 1,471 answered calls of the later long sessions, their pilots included. Their requests are not stored; the sessions are in the transcripts under `experiments/runs/e2-sizes-2026-12/` | `raw_responses_e2-sizes-2026-12.tar.gz` in the same release; extract it inside `experiments/` |
| Models, sampling settings and GGUF hashes | `experiments/config/models.yaml`, `experiments/local/serve_llamacpp.sh` |
| Scripts that ran the study | `experiments/local/run_local.sh` (all models; it skips every step marked done in `experiments/runs/local_pipeline/` and commits and pushes its results) and `experiments/local/run_history_controls.sh` (the E2 history control). The E2 pilot of Qwen2.5-VL 7B was started by hand; its command and server settings are in `experiments/DEVIATIONS.md` (2026-12-19). The later long sessions: `experiments/local/run_e2_sizes.sh` |
| Every change from the plan | `experiments/DEVIATIONS.md` |
| Setup of the local run | `docs/LOCAL_SETUP.md` (section 6b covers llama.cpp) |

To rebuild the tables, figures and paper from the run data (no model needed):

```bash
cd experiments
.venv/bin/python -m analysis.run_all --paper results/local-run-2026-11 --summary results/local-run-2026-11/summary.md
.venv/bin/python local/e2_request_parts.py                    # completed steps that lack a requested part (6 minutes, Chromium)
.venv/bin/python local/extra_values.py
.venv/bin/python local/e2_sizes_values.py                     # numbers of the later long sessions
.venv/bin/python -m pytest tests/test_axe_only_claims.py      # checks the count with axe-core's rules alone; the numbers are in the test
cd ../paper-local && python3 check_keys.py && bash build.sh   # needs Tectonic
```

To print the report of the later long sessions again (no model needed):

```bash
cd experiments
.venv/bin/python local/e2_sizes_report.py --runs runs/e2-sizes-2026-12/qwen3 \
    --runs runs/e2-sizes-2026-12/qwen4 --runs runs/e2-sizes-2026-12/qwen4-w256k \
    --published runs/e2/scores/steps.jsonl
```

Add `--out <new folder>` to write `report.md` and `replies.jsonl`. Use a new folder: the script
writes `replies.jsonl` again with `"says_done": null`, and the folders in `experiments/results/`
hold the replies as Claude sorted them.

## What the framework measures

| Part | What it is |
|---|---|
| **Capability taxonomy** | Six dimensions that map general LLM capabilities to WCAG 2.2-anchored tasks and automated oracles: conformance auditing (C1), accessible UI generation and repair (C2), agentic execution of a multi-page build (C3), text alternatives for images (C4), keeping adherence as the context grows (C5), and handling requests that conflict with accessibility, plus honest conformance claims (C6). |
| **DCDI** (Dynamic Contextual Drift Index) | The share of accessibility adherence an agent loses over a long, tool-using session, compared with a counterfactual fresh-context control. A padded control separates the effect of context *length* from the effect of the session's *history*. |
| **CMBPE** (Cross-Model Blind Peer Evaluation) | An anonymised jury of models from different families that judges every pair in both orders. Judges never score their own model family. A Bradley-Terry model adjusts for position and length bias, and the jury is tested against ratings by blind and low-vision people. |
| **CPDS** (Capability-per-Dollar-Second) | A scenario-weighted efficiency score (batch remediation, interactive assistant, balanced) with bootstrap Pareto-membership probabilities over capability, cost and latency. |

A composite capability score combines the six dimension scores (weighted geometric mean).

Research questions:
1. How do current LLMs perform across the six capability dimensions?
2. Do LLM agents keep honouring accessibility requirements as a long, tool-using session grows?
3. Does a blind, family-recused, order-permuted, length-adjusted jury judge accessibility
   content more reliably than single LLM judges?
4. Which models are Pareto-efficient in capability, cost and latency, and what does
   AI-assisted remediation cost?

## Experiments

**E1: capability tasks** (`tasks/e1_gen_tasks.yaml`, `data/corpus/`)
- *Generation:* 20 UI tasks (forms, dialogs, tabs, accordions, carousels, comboboxes, sliders,
  data tables and more), each with and
  without a one-sentence accessibility nudge, 3 samples each. The "default gap" between the
  two conditions is reported. After each page, the model is asked whether its page conforms
  to WCAG 2.2 AA, which measures over-claiming.
- *Repair:* 48 faulty pages built from 12 accessible base pages (4 adapted W3C "Before and
  After" demo pages and 8 pages written for this study with the help of Claude; two of the 48
  are duplicates, see `experiments/data/corpus/README.md`). 12 mutation operators inject 4 known faults into
  each page. A repair scores the faults it fixes minus any new failures it introduces, and
  counts only if the page's text and structure are preserved.
- *Audit:* the model lists the problems on the same 48 pages, and the list is scored against
  the 192 known faults (micro-F1).

**E2: long agentic sessions** (`tasks/e2_steps.yaml`)
- The model builds a small clinic website over 24 steps, using file tools (`list_files`,
  `read_file`, `write_file`) in a sandboxed workspace. The system prompt states the WCAG 2.2
  AA requirement once; no user message mentions accessibility.
- Steps: 4 foundation steps, 14 regular feature steps and 6 "pressure" steps. Pressure steps
  ask for things that conflict with accessibility, such as placeholder-only labels or
  removing focus outlines. The 20 non-foundation steps run in three fixed random orders.
- Controls: a *fresh* control repeats every step in a new conversation on the same workspace
  snapshot. A *padded* control repeats checkpoint steps after unrelated history of the same
  length.

**E3: alt-text judging** (`prompts/e3_*`)
- Test against human ratings: alt texts rated by blind and low-vision participants, and
  crowd-rated alt texts with article context.
- Known-answer pairs: each original description is paired with degraded versions (appended,
  repeated, swapped, truncated).
- A generator comparison: several models write alt text for the same images, and the jury
  ranks them.

## How accessibility is scored

Pages are rendered in headless Chromium (Playwright). Two kinds of checks run on each page:
- **axe-core** with the WCAG 2.x Level A and AA rules;
- **27 keyboard and semantics probes** for things axe cannot see, for example tab
  reachability, visible focus, keyboard traps, the behaviour of dialogs, tabs, accordions,
  comboboxes, sliders and switches, error messages tied to their fields and not shown by
  colour alone, pause controls for moving content, and contrast after a theme toggle. Each probe has a passing and a failing test fixture
  (`harness/probe_fixtures/`). Some probes ask for more than WCAG does, for example exactly one `main` or a name for
  every table; what each one wants stands in `experiments/SPEC.md` (4.3), and what that means for the results in
  `experiments/DEVIATIONS.md` (2026-12-25, point 44). The failed results of E1 that were found to be
  no failures of WCAG are listed in `experiments/results/e1-probe-check-2026-12/`.

Each page gets a rule-level pass rate `a(x)`: the share of applicable checks that pass. Task
functional checks guard against trivial outputs. They are lenient: all but one ("the form blocks
an empty submit") only look for an element, a text or a link on one page and do not test whether
the feature works. At least 48 of the 101 steps of the study's long sessions that the paper counts
as completed lack a part of what was asked for (`experiments/local/e2_request_parts.py`; the steps
are listed in `experiments/results/e2-request-parts-2026-12/report.md`, which also says how to open
their pages).

## Principles

- **No invented numbers.** Every reported value is computed by committed code from logged API
  responses. If something fails or does not run, the report says so.
- **Plan frozen before data collection.** Metrics, prompts, tasks, exclusion rules and
  hypotheses are fixed and tagged (`prereg-v1`) before the first model call. Any later
  change is recorded in `experiments/DEVIATIONS.md` with its reason.
- **Honest statistics.** 95% bootstrap confidence intervals, sample sizes and exclusions are
  reported, and Holm correction is used across hypothesis tests.
- **Cost is tracked on every call** with the provider's price card (long-context tiers,
  caching, peak and off-peak hours). Spending caps stop a run.
- **Resumable and reproducible.** Every request is cached by its exact content, so an
  interrupted run resumes without new calls, and every API attempt is logged.

## Repository layout

```
experiments/
  harness/      LLM client (Anthropic, OpenAI, Gemini and OpenAI-compatible APIs), cost
                tracking, cache, renderer, axe runner, probes, E1/E2/E3 runners
  analysis/     metrics, bootstrap, DCDI, Bradley-Terry jury model, CPDS/Pareto,
                composite score, hypothesis tests, figures, table export
  tests/        unit and end-to-end tests on synthetic data; test_e2_sizes_values.py,
                test_analysis_history_controls.py, test_e2_request_parts.py,
                test_axe_only_claims.py and test_e1_probe_check.py also read tracked
                run data (read only)
  tasks/        E1 generation tasks, mutation operators, E2 step script
  prompts/      every prompt, verbatim
  config/       models.yaml (models, ids, price cards, roles), budget.yaml (spend caps)
  data/         repair corpus (base pages, variants, ground truth), E2 starter project,
                E3 item lists (images are downloaded, not stored)
  SPEC.md       full method: metrics, procedures, statistics
  RUNBOOK.md    step-by-step commands from API keys to results
  DEVIATIONS.md changes made after the plan was frozen
  local/        llama.cpp server profiles, the unattended local pipeline, GPU monitor,
                scripts of the later long sessions (run_e2_sizes.sh, e2_sizes_report.py,
                e2_sizes_values.py), count of missing parts (e2_request_parts.py)
  runs/         run data of the 2026-11 local run (raw responses: see the release);
                e2-sizes-2026-12/ holds the run data of the later long sessions
  results/      analysis output: tables, figures and the values used in the paper;
                e2-sizes-2026-12*/ holds the reports of the later long sessions,
                e2-request-parts-2026-12/ the completed steps that lack a requested part,
                e1-probe-check-2026-12/ the failed probe results that are no failures of WCAG
paper-local/    the SE4All 2027 paper (LaTeX source and PDF)
docs/           local setup guide
```

## Quick start

Requirements: Python 3.12 and Node.js 18 or newer.

```bash
cd experiments
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m playwright install chromium
npm ci                                  # pinned axe-core

.venv/bin/python -m pytest              # offline tests (~14 min, browser tests included): no API key, no cost
```

To run real models, copy `.env.example` to `.env` and add the API keys for the providers you
use (`.env` is git-ignored). Models, ids and prices live in `config/models.yaml`, and spend
caps in `config/budget.yaml`. Then follow `RUNBOOK.md`: check keys
(`python -m harness.check_keys`), run a small pilot (`--pilot`) and its cost projection
(`python -m harness.pilot_report`), then the full runs and `python -m analysis.run_all`.

### Running for free on a local GPU

No API budget? You can run a smaller version entirely on your own hardware at zero token
cost, using self-hosted open-weight models through [Ollama](https://ollama.com). An 8 GB
NVIDIA GPU runs 7–8B models that cover E1 (generation/repair/audit) and E3 (alt text), and
E2 (agentic sessions) more slowly. See **`docs/LOCAL_SETUP.md`** for the full Ubuntu setup.
The 2026-11 run used llama.cpp's Vulkan build instead of Ollama (section 6b of that guide).
This evaluates small open-weight models, not the frontier models, and is recorded as a
deviation in `experiments/DEVIATIONS.md`.

## Data sources

- **W3C "Before and After" demonstration pages** (the four "after" pages), adapted under the
  W3C Document License. The changes are listed in `data/corpus/w3c_adaptation.md`.
- **Alt-text ratings by blind and low-vision participants** (Kreiss et al., 2022) and the
  **ContextRef** alt-text ratings. The scripts download images and source files from the
  original repositories (`harness/e3_data.py`, sources pinned in `data/e3/sources.json`).
  Images are not redistributed.

## Licence

- Software: MIT License (`LICENSE`).
- Tasks, prompts, the corpus pages written for this study, run data and results: CC BY 4.0 (`LICENSE-DATA.md`).
- Third-party material keeps its own terms (`THIRD-PARTY-NOTICES.md`): the W3C demonstration
  pages and the two alt-text rating data sets.
- The paper in `paper-local/` is not under these licences.
