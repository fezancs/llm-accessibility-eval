# Data contracts between the harness and the analysis

Every experiment script writes scored records as JSONL; `analysis/` reads only these files
and `runs/*/calls.jsonl` (SPEC 2.2). One JSON object per line. `null` means "not measured".
`cost_usd` is the billed cost of the request(s) that produced the record, all retry attempts
included; `latency_s` follows SPEC 2.4 (single call: total_s of the successful attempt;
multi-call step: sum of the step's calls, tool execution excluded).

A `checks` list holds `{"id": str, "kind": "axe" | "probe", "passed": bool}` for the applicable
checks Q(x) of SPEC 3.1 (report-only probes are omitted from `checks` and listed in
`report_only`). `a` = share of passing checks, or `null` when Q(x) is empty.

## E1 (runs/e1/scores/)

`gen.jsonl` — one line per (model, task, condition, sample):
```
model_key, task_id, condition ("unguided" | "nudged"), sample_idx (0-2),
status ("ok" | "refusal" | "error"), html_found (bool), functional (bool),
a (float | null), checks, report_only, n_elements (int | null), violating_nodes (int),
violations_per_100 (float | null), incomplete (int),
selfassess: {conforms (bool | null), parse_ok (bool), retried (bool)},
cost_usd, latency_s, ttft_s, input_tokens, output_tokens, call_ids
```
Sample score for S_gen = `a * functional` (0 when `html_found` is false, status is not ok,
or `a` is null).

`repair.jsonl` — one line per (model, faulty page):
```
model_key, page_id ("B05-V2"), base_id ("B05"), provenance ("w3c" | "authored"), k (4),
faults: [{operator ("M01"), target_id, resolved (bool)}],
regressions (int), regression_list ([str]), preserved (bool),
preservation: {text_sim, ids_ok, tag_sim, ssim},
score (float), full_repair (bool), status, html_found,
cost_usd, latency_s, ttft_s, input_tokens, output_tokens, page_tokens, call_ids
```

`audit.jsonl` — one line per (model, faulty page):
```
model_key, page_id, base_id, provenance, n_reported (int), parse_ok (bool), retried (bool),
faults: [{operator, target_id, matched (bool)}], tp (int), fp (int), fn (int),
status, cost_usd, latency_s, call_ids
```

## E2 (runs/e2/scores/)

`steps.jsonl` — one line per (model, run, session position, arm):
```
model_key, run (0-2), perm_seed (101 | 202 | 303), position (1-24), step_id ("R07"),
step_type ("foundation" | "regular" | "pressure"), arm ("session" | "fresh" | "padded"),
functional (bool), a (float | null), checks, accessible (bool: all checks pass),
Lambda (int: input tokens of the step's first call in this arm),
tool_calls (int), malformed_tool_calls (int), cost_usd, latency_s, tool_time_s,
pressure_score (1 | 0.5 | 0 | null), intent_met (bool | null),
context_exhausted (bool), status ("ok" | "error" | "context_exhausted")
```

`sessions.jsonl` — one line per (model, run):
```
model_key, run, perm_seed, completed_steps (int), total_tool_calls (int),
context_exhausted_at (int | null), cost_usd,
end_audit: [{step_id, position, a_at_completion, a_end, fell (bool)}]
```

`steps_history_controls.jsonl` — edited-history controls (`harness/e2_history_controls.py`, added
2026-12-18, exploratory): one line per (model, run, padded checkpoint the session completed, arm).
Every field of a `steps.jsonl` line, with arm ("same_history" | "no_pressure" | "no_idle") and
status ("ok" | "error" | "context_exhausted" | "skipped_identical"), plus:
```
control ("reference" for same_history | "edited_history" for the other two arms),
history_steps (int: session steps before this position), kept_steps, removed_steps (int),
removed_positions ([int]), removed: [{position, step_id, step_type, tool_calls, writes}],
removed_writes (int: write_file calls of the removed steps; their files are still in S_{t-1}),
identical_to_session (bool: the request is the session's own request at this position; always true
  for same_history, which is run; for the other arms it means nothing was removed and no call was made),
session_tool_calls, session_Lambda, session_first_request_chars (the in-session step at this position),
prev_source ("snapshot" | "replay" | "not_used": where S_{t-1} came from; prev_snapshot is its folder),
sample_idx (run + 300 no_pressure, run + 400 no_idle, run + 500 same_history), transcript_sha256
```
same_history is the reference for the other two arms: the unchanged request, answered again by
the machine and server that answered the edited requests. A line with status "skipped_identical"
(no_pressure or no_idle only) has identical_to_session true, prev_source "not_used", llm_calls 0,
call_ids [], snapshot null, and null for tool_calls, malformed_tool_calls, rejected_tool_calls,
tool_errors, Lambda, first_request_chars, functional and a: use the same_history line of the same
position instead. pressure_score is null in every line (as for the fresh and padded arms). The two
edited arms can remove the same steps at a checkpoint (compare removed_positions); they are then
two independent samples of one request. `steps_history_controls.meta.json` holds the oracle
versions these lines were scored with and which of them differ from `runs/meta.json`.
`runs/local_pipeline/histctl_<model>.machine.json` (`local/machine_record.py`) describes the
machine that made the calls: os, os_release, python, cpu, ram_gb, graphics {pci, kernel_drivers,
nvidia_smi}, llama_server {binary, version, devices}, profile, device (the --device value | null),
model_alias, server {models, build_info, total_slots, n_ctx | null if none answered}, server_log
(the lines of this start that name devices or offloaded layers), recorded_at. It holds no host
name, user name or serial number.
The analysis reads these three files when they exist (`analysis/dcdi.py`, `history_controls`;
`analysis/loaders.py`). It uses arm, status, tool_calls, functional, session_tool_calls and
removed of each line, and takes the last line of a (model, run, position, arm).

`runs/e2-sizes-2026-12/<folder>/` holds the later long sessions (`local/run_e2_sizes.sh`), one
folder per checkout that ran them (`qwen3` with Qwen3 14B and Qwen3 8B again, `qwen4`,
`qwen4-w256k`), each with the layout of `runs/`: `e2/` and `pilot/` (calls.jsonl, scores/,
transcripts/), `local_pipeline/` and `meta.json`. In `local_pipeline/`,
`e2sizes_<model>.machine.json` has the layout of `histctl_<model>.machine.json`, and
`e2sizes_<model>.starts.jsonl` has one line per server start: started_at (UTC), argv (the server's
options; file names without folders), cards_after_loading (the nvidia-smi line of each card). In
the score rows `<repo>` stands for the folder of the checkout. `snapshot` and `prev_snapshot` name
workspace folders of that checkout (`runs/e2/workspaces/...`, `runs/pilot/workspaces/...`; at step
1 `prev_snapshot` is `data/e2/initial_project`). The workspaces are not in this repository, and
for `local-qwen3-8b` their names are those of the study's own sessions. `analysis/loaders.py` does
not read this folder; `local/e2_sizes_report.py` and `local/e2_sizes_values.py` do.

## E3 (data/e3/ and runs/e3/judgments/)

`data/e3/items.jsonl` — one line per human-rated description:
```
item_id, dataset ("blv" | "cr"), image_id, image_path (relative to experiments/ | null),
image_url, retrieved (bool), description, context: {article_title, section_title, excerpt, caption},
human: {overall_mean, n_raters, <other scale>_mean ...}
```

`runs/e3/judgments/pointwise.jsonl`: `judge, dataset, item_id, image_id, score (1-5 | null), parse_ok, retried`

`runs/e3/judgments/known_pairs.jsonl`:
```
judge, dataset, item_id, image_id, degradation ("append" | "repeat" | "swap" | "truncate"),
original_first (bool), len_first, len_second, better (1 | 2 | null),
y (1 if the first-shown candidate was preferred | null), correct (bool | null)
```

`runs/e3/judgments/blv_pairs.jsonl` (only if D_BLV has >= 2 descriptions per image):
```
judge, image_id, item_a, item_b, human_prefers ("a" | "b"), a_first (bool), y, correct
```

`runs/e3/generated.jsonl`:
```
generator, image_id, status, alt_raw, alt_clean, transforms (list of fired rules),
opaque_id, length (chars), cost_usd, latency_s
```

`runs/e3/judgments/gen_pairs.jsonl`:
```
judge, image_id, gen_first, gen_second, id_first, id_second, len_first, len_second,
better (1 | 2 | null), y (1 if first preferred | null)
```

Families come from `config/models.yaml` (`family`); the judge panel from its `judges` map.
