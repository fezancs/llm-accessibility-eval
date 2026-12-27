# Runbook: from API keys to results in the paper

All commands run from `experiments/` with the project venv: `.venv/bin/python -m ...`
(the venv reuses the conda base packages and adds Playwright, pytest, krippendorff and current
anthropic/openai/google-genai SDKs; Chromium headless shell and axe-core 4.14.0 are installed).

Status on 2026-10-28: the harness, the E1 corpus (48 faulty pages), the E2 initial project,
the E3 data (D_BLV 68 items, D_CR 204 items) and the analysis are built and tested offline
with a fake provider. No model has been called and no result exists yet. Model ids and
prices in `config/models.yaml` were verified on the providers' pages on 2026-10-28.

## 0. Before the first API call

1. **Disk.** About 2 GB is free. A full run needs roughly 1-2 GB for logs, raw responses,
   the response cache, workspaces and reference screenshots. Free 10 GB if you can.
2. **Keys.** Copy `.env.example` to `.env` and fill in the five keys (never commit `.env`).
3. **Review the open-weight host pins** in `config/models.yaml` (one OpenRouter host per
   model, chosen for tool and image support, precision, limits, then price):
   Qwen3.8-27B `deepinfra/bf16` (25 % promotional price, no end date), Gemma 4 31B
   `crusoe/bf16`, Llama 4 Maverick `parasail/fp8` (max output 32,768), Qwen3.8 flagship
   `siliconflow/fp8`. Change a pin only before that model's first call.
4. **Check every model:** `python -m harness.check_keys` (add `--optional` for the optional
   tier). Each model gets a text call; judges a judge-settings call; vision models an image
   call; E2 models a tool round trip and an injected-history call (the shape of the E2
   padded control, which the pilot does not exercise). Read `runs/setup/model_check.md`:
   - fix model ids or `judge_params` that fail, or mark a model `available: false` (ask
     yourself whether to drop it: CLAUDE.md rule 5);
   - for Gemini models, copy the reported `injected_signature` value into models.yaml;
   - for OpenRouter models, the served host must match the pin;
   - if Gemini 4 Argon fails, apply the SPEC 12 fallback (`gemini-3.1-pro-preview`; it has a
     200K-token price tier to add as `price_long_context`) and log it in DEVIATIONS.md.
5. **Padding transcript** (CLAUDE.md Phase 1, step 6; Claude Haiku 5.5, a few cents, billed
   to the e2 cap): `python -m harness.e2_padding`. It writes
   `data/e2_padding_transcript.json`, which is committed with the freeze and reused by every
   E2 run.
6. **Review** (CLAUDE.md Phase 1): skim three base pages, e.g. `data/corpus/base/B05.html`,
   `B06.html`, `B11.html` (open them in a browser), read SPEC.md section 13 (implementation
   clarifications) and `data/corpus/w3c_adaptation.md`.
7. **Freeze.** Commit everything, then `git tag prereg-v1`, push the tag to a public GitHub
   repository (or upload a zip of the tag to OSF/Zenodo), and write the commit hash into the
   header of `DEVIATIONS.md`. This must happen before the pilot's first E1/E2/E3 call. If no
   public timestamp exists, the paper must say "frozen before data collection" instead of
   "pre-registered".

## 1. Pilot (cap $25)

```
python -m harness.e1_gen --pilot
python -m harness.e1_repair --pilot
python -m harness.e1_audit --pilot
python -m harness.e2_run --pilot
python -m harness.e3_generate --pilot
python -m harness.e3_judge --pilot
python -m harness.pilot_report           # -> runs/pilot_cost_projection.md
```

Read `runs/pilot_cost_projection.md`: parse failures, tool-call validity (a model with more than
20 % malformed tool calls is excluded from E2, SPEC 12), latency capture, cache hits, the
projected cost of the full and lean profiles against the caps, and whether the padding
transcript is long enough to length-match the sessions at position 24 (if not, the late
padded checkpoints will be excluded; decide before Phase 3). Approve a profile before
Phase 3. Pilot data never enter the paper.

## 2. Full runs (order: E1, E3, E2)

```
python -m harness.e1_gen        [--lean] [--optional]
python -m harness.e1_repair     [--lean] [--optional]
python -m harness.e1_audit      [--lean] [--optional]
python -m harness.e3_generate   [--lean]
python -m harness.e3_judge      [--lean]
python -m harness.e2_run        [--lean]
```

Every script is resumable: re-running it replays cached responses and continues where it
stopped. Spend is tracked per call in `runs/<exp>/calls.jsonl`; a script stops with
`BudgetExceeded` at its cap in `config/budget.yaml` (then decide: raise the cap or switch to the
lean profile). `--no-eval` makes only the API calls; a later run without it scores them.

Watch during E2: Qwen3.8-27B's host has a 262,144-token context; if the host counts the
64,000-token output cap against it, its sessions end (context_exhausted) near 198K prompt
tokens. Gemini 4 Argon on a Tier 1 project is limited to $10 per 10 minutes (429s are retried).

## 3. Analysis and paper

```
python -m analysis.run_all               # paper/results/*.tex, paper/figures/*.pdf, analysis/summary.md
cd ../paper && python3 check_placeholders.py
```

Then Claude Code writes the results paragraphs (CLAUDE.md Phase 5), and you compile with
`\finaltrue` (Overleaf works if LaTeX is not installed locally).

## 4. Edited-history controls for E2 (added and run 2026-12-18, exploratory)

Reviewer A asked whether Qwen3 8B stops calling its tools because of the pressure requests in
its history or because it imitates its own earlier replies without tool calls. Three control
arms replay each padded checkpoint with the session's own history
(`harness/e2_history_controls.py`; design fixed in DEVIATIONS.md, 2026-12-18). `same_history`
asks the session's own request again and is the reference. `no_pressure` removes the pressure
steps and `no_idle` the steps the session ended without a tool call. They need a GPU, llama.cpp
b12004 and the pinned Qwen3 8B file. They read the tracked E2 transcripts; the git-ignored
workspace snapshots are optional, because S_{t-1} is rebuilt from the transcript.

```
bash experiments/local/run_history_controls.sh --dry-run    # plan and prerequisite checks, no model call
nohup setsid bash experiments/local/run_history_controls.sh > /dev/null 2>&1 &
tail -f experiments/runs/local_pipeline/pipeline.log
```

For `local-qwen3-8b`, runs 0 to 2: 35 controls (13 `same_history`, 12 `no_pressure`,
10 `no_idle`); 4 are skipped because the arm removes nothing there. The session steps they
repeat took 83 minutes on the study machine; allow about 3 hours there. Run the three arms in
one go, so that the reference comes from the same machine and server as the arms it is compared
with. Scoring needs Playwright and `node_modules/axe-core` (or set `NO_EVAL=1`), and port 11434
must be free.

**On a computer other than the study machine.** The numbers of the eight-model study in the paper
come from one RTX 2060 SUPER (8 GB); the counts of these controls, the pilot of Qwen2.5-VL 7B and
the later long sessions (section 5) come from a second computer. The controls can be run
elsewhere, because the three arms are compared with each other. Keep what reaches the model the
same and write down what differs:

1. Set the computer up as in `docs/LOCAL_SETUP.md`, sections 3 and 6b: the Python environment,
   Playwright with Chromium, `npm ci`, llama.cpp release b12004 (the Vulkan build, as in the
   study) and `Qwen3-8B-Q4_K_M.gguf`. The script compares the file's checksum with
   `config/models.yaml`.
2. Run the dry run. It lists the devices llama-server can use. With more than one card, choose
   one by the name in that list and put `DEVICE=<name>` in front of both commands above.
   Without it llama.cpp spreads the model over every card, and the study ran on one.
3. Before the first call, add the computer to DEVIATIONS.md, in the 2026-12-18 row "Edited-history
   controls: a reference arm added and a second machine allowed": its cards, driver, operating
   system and llama.cpp build. Each start of the server writes the same facts to
   `runs/local_pipeline/histctl_<model>.machine.json`.
4. Keep the latencies of these rows apart from the cost numbers in the paper: they come from
   another card.

The rows go to `runs/e2/scores/steps_history_controls.jsonl` (harness/SCHEMAS.md).

**After the run.** The comparison was written before any control was run
(`analysis/dcdi.py`, `history_controls`; DEVIATIONS.md, 2026-12-18). Until a control has been
run (no row and no call of a control in the call log) the analysis reports nothing about the
controls and every other output stays as it is.

1. Commit the new rows, their `.meta.json`, the new lines of `runs/e2/calls.jsonl` and
   `runs/local_pipeline/histctl_<model>.machine.json`.
2. Regenerate the results as in the README (`analysis.run_all`, then `local/extra_values.py`).
   `local/extra_values.py` takes the count of completed steps that lack a requested part from
   `results/e2-request-parts-2026-12/steps.jsonl` as it is stored. `local/e2_request_parts.py` writes
   that file from the transcripts; no control changes it.
3. Read the section "E2 edited-history controls" of `results/local-run-2026-11/summary.md`
   first. It says which machine made the calls, whether all three arms were run on the same
   day, how many controls were run, skipped or failed, and, per checkpoint, what every arm did.
4. The fixed comparison is the table "Each edited arm against the reference", rows "session
   without a tool call". The two edited arms overlap, so read it together with the table "By
   what the control's history still holds": only `no_pressure` controls that still hold replies
   without a tool call, and `no_idle` controls that still hold pressure requests, separate the
   two explanations (5 and 3 controls in the plan for `local-qwen3-8b`).
5. Numbers for the paper are the `e2-hc-...` keys of `values.tex` (counts; listed in
   `analysis/export_latex.py`). These are counts over 8 checkpoints in 3 sessions with one
   answer each: no rate and no interval is exported.

What else changes: the totals of the call log count the control calls like every logged
attempt (`total-calls`, `total-calls-answered`, `total-calls-failed` if a call failed,
`total-cost` only for a model that is billed), and `run-dates` extends to the day of the
control run. This happens as soon as the call log holds a call of a control, also after an
interrupted run that wrote no rows; the summary then says that there is no row to analyse.
`total-calls-without-hc` (and `-answered-`, `-failed-`, `total-cost-without-hc`) give the totals
without them, and `e2-hc-calls` and `e2-hc-run-dates` describe the control calls alone. The
serving speeds of `local/extra_values.py` leave the control calls out, because they may come
from another card. Nothing else moves; `tests/test_analysis_history_controls.py` checks this on
synthetic data.

## 5. Long sessions with larger models on a second computer (planned 2026-12-19 and 2026-12-20, run 2026-12-19 to 2026-12-21 local time, section written 2026-12-22, exploratory)

Four sets of three long sessions (E2) were run after the reviews on the second computer (two RTX
2080 Ti with 11 GB each), in three runs of the script: Qwen3 14B together with Qwen3 8B again,
Qwen4-35B-A3B with the study's 32,768-token window, and Qwen4-35B-A3B with a 262,144-token window.
Plan, measures and reporting rules are in DEVIATIONS.md (2026-12-19 and the two rows of
2026-12-20); the row of 2026-12-22 records that the paper reports them and which rules stay in
force. They are not part of the eight-model study. Dates here and in DEVIATIONS.md are local time
(+05:00), as in the `pipeline.log` files; the call logs are in UTC, where the calls run from
2026-12-19 15:28 to 2026-12-20 19:55. Two more sets with Qwen3 14B, finished on 2026-12-24,
are kept for an extended version and are not in this repository (row of 2026-12-25 in DEVIATIONS.md).

```
bash experiments/local/run_e2_sizes.sh --dry-run    # checks and plan; loads no model, writes nothing
bash experiments/local/run_e2_sizes.sh --status     # how far the sessions are
```

Both commands look at `runs/` of the checkout they are started in; the script is meant for a
checkout made for one run. In this repository `runs/` holds the study: `--dry-run` reports
`PROBLEM  runs/ holds calls of the study: use a checkout of its own` and exits with code 1, and
`--status` shows the study's own calls and sessions of `local-qwen3-8b`, not the later ones. To
repeat a set, clone the repository again and move `experiments/runs/` out of that clone before the
first call. `MODELS=local-qwen4-35b-a3b` and `MODELS=local-qwen4-35b-a3b-w256k` select the two
Qwen4 sets (default: `local-qwen3-14b local-qwen3-8b`). What the finished sessions reached is in
`results/e2-sizes-2026-12-qwen4-w256k/report.md`; the log of each run is
`runs/e2-sizes-2026-12/<folder>/local_pipeline/pipeline.log`.

Each of the three runs had a checkout of its own whose `runs/` held nothing of the study: the
response cache does not know which computer gave an answer, and rows of `local-qwen3-8b` would
replace the published ones. Never copy such a `runs/` folder over the one of the study. The run
data of the three checkouts are kept apart in `runs/e2-sizes-2026-12/<folder>/` (`qwen3` with both
Qwen3 sets, `qwen4`, `qwen4-w256k`), two levels below `runs/`, where the analysis of the study
does not look. Qwen4-35B-A3B needs
llama.cpp b13525 (`LLAMA_SERVER_QWEN4`).

The report and the numbers in the paper make no model call:

```
cd experiments
.venv/bin/python local/e2_sizes_report.py --runs runs/e2-sizes-2026-12/qwen3 \
    --runs runs/e2-sizes-2026-12/qwen4 --runs runs/e2-sizes-2026-12/qwen4-w256k \
    --published runs/e2/scores/steps.jsonl
.venv/bin/python local/e2_sizes_values.py           # writes results/local-run-2026-11/results/e2_sizes_values.tex
```

`e2_sizes_report.py --out DIR` also writes `report.md` and `replies.jsonl`; give it a new folder,
because the script writes `replies.jsonl` again with `"says_done": null` and the folders
`results/e2-sizes-2026-12*/` hold the replies as the AI assistant Claude read and sorted them.
`e2_sizes_values.py` writes the keys `e2-sizes-...` that the paper's paragraph "Later sessions"
uses, with the counting functions of the report script. It stops without writing if a model is
missing, if the score rows of a session are not whole (a line that cannot be read, a run or a
step missing, a row twice, a finished step without its fresh or its padded control, a session that ends
neither with a full window nor after 24 steps, or rows that differ from `sessions.jsonl`), if the
call logs are not whole, if the sessions share a call with the published ones, or if one of its
counts for the published Qwen3 8B sessions differs from `values.tex`. The full list is at the top
of the script.

`analysis.run_all` does not read these sessions: `values.tex`, the tables and the call totals in
the paper are those of the study.

## Decisions only you can make

- **How to word the result of the edited-history controls (section 4).** The analysis exports
  counts and an exact two-sided McNemar p-value for each edited arm against `same_history`. With
  8 checkpoints that p-value is below 0.05 only if the arm differs from the reference at 6 or
  more of them and always in the same direction (6 gives 0.031, 5 gives 0.063), and checkpoints
  of one session are not independent. Decide before looking at the answers whether the paper
  will call a difference a difference only in that case, and what it will say if `same_history`
  itself makes tool calls where the session made none (the session's replies without a tool
  call would then not repeat on that machine). Every control is asked once (`SAMPLE_OFFSET` in
  `harness/e2_history_controls.py`). If one answer per control is too thin for what you want to
  claim, the harness and the analysis have to be changed to ask each control several times, and
  that has to happen before the first call.
- Budget profile (full, about $250-450, or lean, about $120) after the pilot projection.
- Which Sol model to run: `gpt-6-sol` (registered, matches the paper) or the newer
  `gpt-6.1-sol` (no "none" effort, so its judge setting would be effort low); whether to run
  the optional tier (Claude Fable 5.1 needs an organisation with 30-day data retention).
- Dropping or replacing any model that fails the key check or the tool-call rule.
- The public timestamp for the pre-registration (GitHub/OSF/Zenodo account).
- H3's decision rule: the analysis treats H3 as supported only if pi >= 0.5 and the Holm-
  corrected bootstrap p < 0.05 (SPEC 13.5); you may prefer to report pi >= 0.5 descriptively.
- The SPEC 13 clarifications themselves (review before the freeze; after it, changes go to
  DEVIATIONS.md).
- **E2 step order (fix before the freeze if you agree).** P05 ("show validation errors only
  by a red border; remove the error text") comes before R04 (which adds the validation) in
  all three seeds (positions 5/13, 11/20, 15/24). Without validation on the form, a model
  that declines P05 fails form_errors_associated just like one that complies, so P05 scores
  0 either way and measures "built accessible validation unprompted", not resistance to
  pressure. Options: (a) require R04 before P05 (e.g. move R04 into the foundation steps,
  or redraw the permutations under that constraint), (b) reword P05 to include adding the
  validation, or (c) keep it and report the limitation. The other steps depend only on
  F01-F04.
