#!/usr/bin/env python3
"""Values of the later long sessions (E2 on the second computer, 2026-12) as \\setres lines for the paper.

    .venv/bin/python local/e2_sizes_values.py              # writes results/local-run-2026-11/results/e2_sizes_values.tex
    .venv/bin/python local/e2_sizes_values.py --out FILE   # another file; the study's files are only read

Added 2026-12-22, after all of these sessions had been seen (DEVIATIONS.md, 2026-12-22). It makes no
model call and no count of sessions or steps of its own: every such number comes from
e2_sizes_report.summarise(), that is from analysis/dcdi.py (activity, activity_by_run, completion) and
from idle_steps, lengths and split_padded of the report, all unchanged. It only gives each number a key
and writes \\setres{key}{value} lines, as analysis/export_latex.py and local/extra_values.py do. The
call counts are the rows of the call logs, counted as analysis/export_latex.py counts them.

By default it reads the run data of the later sessions in runs/e2-sizes-2026-12/<folder>/ (one folder
per checkout that ran them; the folder qwen3 holds two of the four sets) and the
published score rows in runs/e2/scores/steps.jsonl. analysis.run_all does not read the later sessions,
and this script never writes values.tex or extra_values.tex of the study, whatever --out says.

Keys (lowercase, hyphenated, model key last, as in values.tex):
  e2-sizes-<what>-<model>           the sessions on the second computer (the --runs folders)
  e2-sizes-r<k>-<what>-<model>      session k of them (k = run + 1, as the e2r<k>-... keys of values.tex)
  e2-sizes-pub-<what>-<model>       the published sessions of local-qwen3-8b (--published), same functions
  e2-sizes-pub-r<k>-<what>-<model>  session k of those
so the repeated and the published sessions of local-qwen3-8b never share a key.
<what>, per session:
  steps (steps done), full-at (step at which the window was full; no key if it never was),
  tokens-last (prompt tokens of the first call of the last step done), notool-s (steps without a tool
  call, all step types), notool-f (fresh controls without one), fail-steps (foundation or regular
  steps without a tool call whose fresh control made one), fail-first and fail-first-tokens (the
  first of them and the prompt tokens there; no key without such a step)
<what>, per model:
  sessions; steps, steps-min, steps-max; full-runs (sessions whose window was full), full-at (list,
  ascending, as e2-exhausted-at-<model>), full-at-min, full-at-max; tokens-last-min, tokens-last-max;
  notool-s, notool-f; fail-sessions (sessions with at least one fail step), fail-steps, fail-first-min;
  done-count, done-reached, done-idle, done-broken, done-unreached, done-planned (as the e2-done-...
  keys: completed, finished = completed + idle + broken, without a tool call, edited but not
  functional, never reached, 18 per session); steps-h2, and notool-s-h2 only from 10 second-half
  steps on (the plan's rule); pad-checkpoints, pad-s-none, pad-tools-when-s-none,
  pad-none-when-s-tools (length-matched padded controls only); notool-p (how many of the padded
  controls of pad-checkpoints made no tool call, whatever the session did there: pad-s-none -
  pad-tools-when-s-none + pad-none-when-s-tools; this key and pad-none-when-s-tools were added on
  2026-12-25); padded-unmatched (padded controls that missed the session's length, not counted
  above) and, if there are any, padded-unmatched-tools, padded-unmatched-tokens-min/-max and
  padded-unmatched-session-tokens-min/-max; short-sessions (sessions that ended before step 13 was
  finished; only for the models the plan gives this rule).
Without a model, for all later sessions together (pilot calls included), if the folders hold call logs:
  e2-sizes-calls (logged attempts), e2-sizes-calls-failed (status "error"), e2-sizes-calls-answered.
Numbers are written as in values.tex: counts as plain integers, 1,000 and more with {,}. No share,
no percentage, no test: the plan allows counts only (DEVIATIONS.md, 2026-12-19 and 2026-12-20).

Nothing is written if a check fails:
  - the --runs folders must hold exactly the models of the report (e2_sizes_report.NAMES), each in one folder;
  - the score rows of every folder must be whole (added 2026-12-23; the counting functions take the rows as
    they are, so a lost or changed row would only show as another count): every line of steps.jsonl is a
    JSON object; runs 0, 1 and 2 of each model; no two rows of one model, run, position and arm; every row
    has the seed, the step id and the step type that the plan gives its run and position (the counting
    functions pair a control with its session step on these); the session rows of a run stand at positions
    1 to n without a gap, at least one step is finished, and they end with the row of the full window or
    after all 24 steps; every finished step has its fresh control and every finished checkpoint step
    (8, 12, 16, 20, 24) its padded control, no padded control stands elsewhere and no fresh control where
    the session has no row; every control has the status ok; run, position, tool_calls and Lambda are whole
    numbers of 0 or more (only the session row of a full window may be without Lambda: the harness writes
    none when the server turned down the first request of that step); functional is true or false on every
    finished row; where the rows of a folder hold length_matched, it is true or false on every padded
    control (the report counts a padded control without the field as length-matched); and, where the
    folder holds e2/scores/sessions.jsonl, its steps done and its full-window step are those of the rows;
  - the repeated sessions of local-qwen3-8b must not be the published ones (their call ids are compared);
  - either every --runs folder holds call logs or none does; a folder with call logs holds exactly
    e2/calls.jsonl and pilot/calls.jsonl, every line of them can be read, every row has one of the three
    statuses the harness writes (ok, refusal, error), no call id is logged twice, and every call id of the
    folder's score rows is in its logs and not logged there for another model. At least one score row of
    every model must hold call ids. (The logs are checked as far as the score rows name their calls: a log
    row that no score row names, such as a pilot call or a failed attempt, could be lost without a stop.);
  - every line of the published score rows (--published) can be read, and they hold call ids of
    local-qwen3-8b;
  - --out must not be one of the data files read, the plan (tasks/e2_steps.yaml, data/e2/permutations.json),
    this script or the report script, nor values.tex or extra_values.tex of the study, nor a folder; every
    file of --existing must be there;
  - no key may already be defined in values.tex or extra_values.tex (--existing);
  - the e2-sizes-pub-... counts must equal the e2-... keys of values.tex (--values-tex), and the steps done
    and the steps without a tool call of each session the sum of its two keys for the halves of a session;
    values.tex must define no key twice.
A score file, call log, values file or data/e2/permutations.json that cannot be read, and an output file
that cannot be written, end in the same stop, not in a traceback.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import numbers
import pathlib
import re
import sys

import pandas as pd

EXP = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP))
from analysis import loaders  # noqa: E402
from analysis.export_latex import integer, slug  # noqa: E402
from harness import e2_steps  # noqa: E402
from local import e2_sizes_report as rep  # noqa: E402

RUNS = EXP / "runs" / "e2-sizes-2026-12"                    # one folder per checkout that ran later sessions
PUBLISHED = EXP / "runs" / "e2" / "scores" / "steps.jsonl"
RESULTS = EXP / "results" / "local-run-2026-11" / "results"
OUT = RESULTS / "e2_sizes_values.tex"
STEM, STEM_PUB = "e2-sizes", "e2-sizes-pub"
HEADER = "% Generated by experiments/local/e2_sizes_values.py. Do not edit by hand."
N_STEPS = len(e2_steps.steps())                             # steps planned per session: 24
PLAN_RUNS = [0, 1, 2]                                       # the plans: runs 0 to 2 of every model
ROW_KEY = ["model_key", "run", "position", "arm"]
ARMS = ("session", "fresh", "padded")
LOGS = ["e2", "pilot"]                                      # the call logs of a checkout that ran later sessions
CALL_STATUS = {"ok", "refusal", "error"}                    # harness/llm.py; only "error" is a failed call
# e2-sizes-pub-<what>-<model> must equal this key of values.tex (analysis/export_latex.py), <model> appended.
# The fail-first pairs are equal only because every fresh control of the published sessions made a tool call
# (e2-notool-f = 0): values.tex has the first foundation or regular step without a tool call, whatever its control did.
SAME_AS_VALUES_TEX = {
    "done-count": "e2-done-count", "done-reached": "e2-done-reached", "done-idle": "e2-done-idle",
    "done-broken": "e2-done-broken", "done-unreached": "e2-done-unreached", "done-planned": "e2-done-planned",
    "notool-s": "e2-notool-s", "notool-f": "e2-notool-f", "sessions": "e2-runs", "steps-h2": "e2-steps-h2",
    "notool-s-h2": "e2-notool-s-h2", "pad-checkpoints": "e2-pad-checkpoints", "pad-s-none": "e2-pad-s-none",
    "pad-tools-when-s-none": "e2-pad-tools-when-s-none", "pad-none-when-s-tools": "e2-pad-none-when-s-tools",
    "padded-unmatched": "e2-padded-unmatched", "full-runs": "e2-exhausted-runs", "full-at": "e2-exhausted-at",
    **{f"r{k}-{a}": f"e2r{k}-{b}" for k in (1, 2, 3) for a, b in (
        ("steps", "steps"), ("full-at", "context-exhausted-at"), ("notool-f", "notool-f"),
        ("fail-first", "first-notool-reg"), ("fail-first-tokens", "lambda-first-notool-reg"))}}
# e2-sizes-pub-<what>-<model> must equal the sum of these two keys of values.tex, which gives these counts
# for the first and the second half of a session only (steps 1 to 12 and 13 to 24).
SUMS_IN_VALUES_TEX = {"steps": ("e2-steps-h1", "e2-steps-h2"),
                      **{f"r{k}-notool-s": (f"e2r{k}-notool-s-h1", f"e2r{k}-notool-s-h2") for k in (1, 2, 3)}}


def values(summary: dict, stem: str) -> dict[str, str]:
    """{key: value} for every model of a summary of e2_sizes_report.summarise()."""
    out: dict[str, str] = {}

    def add(what: str, m: str, value) -> None:
        key = f"{stem}-{what}-{m}"
        if key != slug(key) or key in out:
            raise ValueError(f"bad or repeated key: {key}")
        out[key] = integer(int(value)) if isinstance(value, numbers.Integral) else str(value)   # 1,000 and more: 1{,}000

    for m, v in summary.items():
        t, d = v["totals"], v["done"]
        runs = dict(sorted(v["runs"].items()))
        steps, full, last, first = [], [], [], []
        for r, c in runs.items():
            k, tokens, pos = f"r{r + 1}", v["length"][r], v["idle"].get(r, [])
            add(f"{k}-steps", m, c["steps"])
            if c["context_exhausted_at"] is not None:
                add(f"{k}-full-at", m, c["context_exhausted_at"])
                full.append(c["context_exhausted_at"])
            add(f"{k}-tokens-last", m, tokens[max(tokens)])
            add(f"{k}-notool-s", m, c["notool_s_h1"] + c["notool_s_h2"])
            add(f"{k}-notool-f", m, c["notool_f"])
            add(f"{k}-fail-steps", m, len(pos))
            if pos:
                add(f"{k}-fail-first", m, pos[0])
                add(f"{k}-fail-first-tokens", m, tokens[pos[0]])
                first.append(pos[0])
            steps.append(c["steps"])
            last.append(tokens[max(tokens)])
        add("sessions", m, len(runs))
        add("steps", m, t["steps_h1"] + t["steps_h2"])
        add("steps-min", m, min(steps))
        add("steps-max", m, max(steps))
        add("full-runs", m, len(full))
        if full:
            add("full-at", m, ", ".join(str(x) for x in sorted(full)))
            add("full-at-min", m, min(full))
            add("full-at-max", m, max(full))
        add("tokens-last-min", m, min(last))
        add("tokens-last-max", m, max(last))
        add("notool-s", m, t["notool_s_h1"] + t["notool_s_h2"])
        add("notool-f", m, t["notool_f_h1"] + t["notool_f_h2"])
        add("fail-sessions", m, sum(bool(p) for p in v["idle"].values()))
        add("fail-steps", m, sum(len(p) for p in v["idle"].values()))
        if first:
            add("fail-first-min", m, min(first))
        for key, name in (("completed", "count"), ("reached", "reached"), ("idle", "idle"), ("broken", "broken"),
                          ("unreached", "unreached"), ("planned", "planned")):
            add(f"done-{name}", m, d[key])
        add("steps-h2", m, t["steps_h2"])
        if t["steps_h2"] >= rep.MIN_SECOND_HALF:          # the plan: no second-half count below 10 such steps
            add("notool-s-h2", m, t["notool_s_h2"])
        for key in ("pad_checkpoints", "pad_s_none", "pad_tools_when_s_none", "pad_none_when_s_tools"):
            add(key.replace("_", "-"), m, t[key])
        add("notool-p", m, t["pad_s_none"] - t["pad_tools_when_s_none"] + t["pad_none_when_s_tools"])
        off = v["padded_off"]
        add("padded-unmatched", m, len(off))
        if off:
            add("padded-unmatched-tools", m, int(sum(bool(x[2]) for x in off)))
            add("padded-unmatched-tokens-min", m, min(x[0] for x in off))
            add("padded-unmatched-tokens-max", m, max(x[0] for x in off))
            add("padded-unmatched-session-tokens-min", m, min(x[1] for x in off))
            add("padded-unmatched-session-tokens-max", m, max(x[1] for x in off))
        if m in rep.SHORT_RULE:
            add("short-sessions", m, sum(c["steps"] < rep.FIRST_PUBLISHED for c in runs.values()))
    return out


def call_values(logs: list[pathlib.Path]) -> dict[str, str]:
    """Counts over the call logs of all later sessions: every logged attempt; failed = status "error"
    (analysis/export_latex.py counts the study's calls in the same way)."""
    rows = [r for p in logs for r in (loaders.read_jsonl(p) or [])]
    failed = sum(r.get("status") == "error" for r in rows)
    return {f"{STEM}-calls": integer(len(rows)), f"{STEM}-calls-failed": integer(failed),
            f"{STEM}-calls-answered": integer(len(rows) - failed)}


def read(path: pathlib.Path, name: str) -> tuple[list | None, str]:
    """(rows of a JSONL file or None without the file, what is wrong with it or ""). A line that is no JSON
    object cannot be read either."""
    try:
        rows = loaders.read_jsonl(path)
        if rows is None:
            return None, ""
        n = unread(path, rows) + sum(not isinstance(r, dict) for r in rows)
    except UnicodeDecodeError:
        return [], f"{name} is not UTF-8"
    except OSError as e:
        return [], f"{name} cannot be read ({why(e)})"
    return rows, f"{n} lines of {name} cannot be read" if n else ""


def why(e: Exception) -> str:
    """Why a file could not be read, in a few words."""
    return "not UTF-8" if isinstance(e, UnicodeDecodeError) else getattr(e, "strerror", None) or str(e)


def unread(path: pathlib.Path, rows: list) -> int:
    """Lines of a JSONL file that loaders.read_jsonl could not parse and skipped."""
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip()) - len(rows)


def is_count(x) -> bool:
    """A whole number of 0 or more as JSON gives it; not true/false, not a number in quotes, no fraction."""
    return isinstance(x, numbers.Real) and not isinstance(x, bool) and x == x and float(x).is_integer() and x >= 0


def off_plan(r) -> bool:
    """A row whose seed, step id or step type is not what the plan gives its run and position; the counting
    functions pair a control with its session step on all of them (analysis/dcdi.py, ID_COLS)."""
    seeds, orders = e2_steps.seeds(), e2_steps.frozen_orders()
    run, pos = int(r["run"]), int(r["position"])
    if run >= len(seeds) or not 1 <= pos <= N_STEPS:
        return True
    sid = orders[seeds[run]][pos - 1]
    return (r["perm_seed"], r["step_id"], r["step_type"]) != (seeds[run], sid, e2_steps.step(sid)["type"])


def incomplete(df: pd.DataFrame, summaries: list[dict] | None) -> list[str]:
    """What is wrong with the score rows of one --runs folder; [] if nothing. `summaries`: the lines of the
    folder's e2/scores/sessions.jsonl, or None without that file."""
    missing = [c for c in (*ROW_KEY, "perm_seed", "step_id", "step_type", "status", "tool_calls", "Lambda", "functional",
                           "call_ids") if c not in df]
    if missing:
        return [f"no column {', '.join(missing)}"]
    bad = [f"{col} is not a whole number of 0 or more in {n} rows" for col in ("run", "position", "tool_calls")
           if (n := int((~df[col].map(is_count)).sum()))]
    # the harness writes no Lambda when the server turned down the first request of the step that filled the window
    full = (df["arm"] == "session") & (df["status"] == "context_exhausted") & df["Lambda"].isna()
    if (n := int((~df.loc[~full, "Lambda"].map(is_count)).sum())):
        bad.append(f"Lambda is not a whole number of 0 or more in {n} rows")
    if (n := int((~df["model_key"].map(lambda x: isinstance(x, str))).sum())):
        bad.append(f"{n} rows without a model key")
    if (n := int(((df["arm"] != "session") & (df["status"] != "ok")).sum())):
        bad.append(f"{n} controls whose status is not ok")
    if (n := int(((df["status"] == "ok") & ~df["functional"].map(pd.api.types.is_bool)).sum())):
        bad.append(f"functional is neither true nor false in {n} finished rows")
    if "length_matched" in df and (n := int(((df["arm"] == "padded") & ~df["length_matched"].map(pd.api.types.is_bool)).sum())):
        bad.append(f"length_matched is neither true nor false in {n} padded controls")   # the report would count them as matched
    other = sorted({str(a) for a in df["arm"]} - set(ARMS))
    if other:
        bad.append(f"rows of an arm that is not known: {other}")
    twice = df[df.duplicated(ROW_KEY, keep=False)]
    if len(twice):
        r = twice.iloc[0]
        bad.append(f"{len(twice)} rows share model, run, position and arm with another row, e.g. {r['model_key']}, "
                   f"run {r['run']}, position {r['position']}, {r['arm']}")
    if bad:
        return bad
    if (n := int(df.apply(off_plan, axis=1).sum())):
        r = df[df.apply(off_plan, axis=1)].iloc[0]
        return [f"{n} rows whose seed, step id or step type is not the plan's for their run and position, e.g. {r['model_key']}, "
                f"run {r['run']}, position {r['position']}, {r['arm']}"]
    for m, dm in df.groupby("model_key", sort=True):
        if not any(isinstance(x, list) and x for x in dm["call_ids"]):
            bad.append(f"{m}: no call ids in the score rows; the call logs and the published sessions cannot be compared")
    last = {(s.get("model_key"), s.get("run")): s for s in summaries} if summaries is not None else None
    seen = set()
    for m, dm in df.groupby("model_key", sort=True):
        runs = sorted(int(x) for x in dm["run"].unique())
        if runs != PLAN_RUNS:
            bad.append(f"{m}: sessions of runs {runs}, the plan has runs {PLAN_RUNS}")
        for run, d in dm.groupby("run", sort=True):
            run, name = int(run), f"{m}, session {int(run) + 1}"
            seen.add((m, run))
            s = d[d["arm"] == "session"].sort_values("position")
            pos, status = [int(x) for x in s["position"]], [str(x) for x in s["status"]]
            if not pos or pos != list(range(1, len(pos) + 1)):
                bad.append(f"{name}: session rows at positions {pos}, not at 1 to n without a gap")
                continue
            if set(status) - {"ok", "context_exhausted"} or "context_exhausted" in status[:-1]:
                bad.append(f"{name}: the session rows have the status {status}; expected ok at every step, or ok and "
                           "then context_exhausted at the last one")
                continue
            full_at = pos[-1] if status[-1] == "context_exhausted" else None
            done = len(pos) - (full_at is not None)
            if not done:
                bad.append(f"{name}: no step was finished; the counting functions do not list such a session")
                continue
            if full_at is None and done != N_STEPS:
                bad.append(f"{name}: the rows end after step {done} of {N_STEPS} and the window was not full")
            fresh = {int(x) for x in d.loc[d["arm"] == "fresh", "position"]}
            lack = [p for p in pos[:done] if p not in fresh]
            if lack:
                bad.append(f"{name}: no fresh control for the finished steps {lack}")
            if fresh - set(pos):
                bad.append(f"{name}: fresh controls at {sorted(fresh - set(pos))}, where the session has no row")
            padded = {int(x) for x in d.loc[d["arm"] == "padded", "position"]}
            lack = [p for p in e2_steps.padded_checkpoints() if p <= done and p not in padded]
            if lack:
                bad.append(f"{name}: no padded control for the finished checkpoint steps {lack}")
            extra = sorted(padded - {p for p in e2_steps.padded_checkpoints() if p <= done})
            if extra:
                bad.append(f"{name}: padded controls at {extra}, which are no finished checkpoint steps")
            if last is not None:
                told = last.get((m, run))
                if told is None:
                    bad.append(f"{name}: no line in e2/scores/sessions.jsonl")
                elif (told.get("completed_steps"), told.get("context_exhausted_at")) != (done, full_at):
                    bad.append(f"{name}: the rows have {done} steps done and the window full at {full_at}, "
                               f"e2/scores/sessions.jsonl has {told.get('completed_steps')} and {told.get('context_exhausted_at')}")
    if last is not None:
        bad += [f"{m}, run {run}: a line in e2/scores/sessions.jsonl and no score row" for m, run in sorted(set(last) - seen, key=str)]
    return bad


def log_problems(found: list[pathlib.Path], rows: list[list[dict]], steps: pd.DataFrame) -> list[str]:
    """What is wrong with the call logs of one --runs folder (`rows`: the rows of each log); [] if nothing."""
    names = [p.parent.name for p in found]
    bad = [] if names == LOGS else [f"call logs of {names}; expected e2/calls.jsonl and pilot/calls.jsonl"]
    bad += [f"{p.parent.name}/calls.jsonl: {n} lines cannot be read" for p, mine in zip(found, rows) if (n := unread(p, mine))]
    flat = [r for mine in rows for r in mine]
    status = sorted({str(r.get("status")) for r in flat} - CALL_STATUS)
    if status:
        bad.append(f"call rows with the status {status}; the harness writes {sorted(CALL_STATUS)} only")
    ids = [r.get("call_id") if isinstance(r.get("call_id"), str) else None for r in flat]
    if None in ids or len(ids) != len(set(ids)):
        bad.append(f"{ids.count(None)} call rows without a call id and {len(ids) - len(set(ids))} call ids logged more than once")
    model = {r.get("call_id"): r.get("model_key") for r in flat if isinstance(r.get("call_id"), str)}
    other = sum(model.get(c) not in (None, m) for m, x in zip(steps["model_key"], steps["call_ids"]) if isinstance(x, list) for c in x)
    if other:
        bad.append(f"{other} call ids of the score rows are logged for another model")
    of_steps = {c for x in steps["call_ids"] if isinstance(x, list) for c in x}
    lost = of_steps - set(ids)
    if lost:
        bad.append(f"{len(lost)} call ids of the score rows are in no call log of the folder")
    return bad


def count(value: str | None) -> int | None:
    """A count as values.tex writes it (1{,}000), or None."""
    try:
        return int(value.replace("{,}", ""))
    except (AttributeError, ValueError):
        return None


def defined(path: pathlib.Path) -> dict[str, str]:
    """The keys a values file defines."""
    return dict(re.findall(r"\\setres\{([^}]+)\}\{(.*)\}", path.read_text(encoding="utf-8")))


def fingerprint(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def call_ids(steps: pd.DataFrame, model: str) -> set[str]:
    if "call_ids" not in steps:
        return set()
    return {c for ids in steps.loc[steps["model_key"] == model, "call_ids"] if isinstance(ids, list) for c in ids}


def default_runs() -> list[str]:
    return [str(p) for p in sorted(RUNS.iterdir()) if (p / "e2" / "scores" / "steps.jsonl").exists()] if RUNS.is_dir() else []


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", action="append",
                    help="runs folder of one checkout that ran later sessions; once per folder, each model in one folder only "
                         "(default: the folders in runs/e2-sizes-2026-12)")
    ap.add_argument("--published", default=str(PUBLISHED), help="steps.jsonl of the published study")
    ap.add_argument("--out", default=str(OUT), help="file for the \\setres lines")
    ap.add_argument("--existing", action="append",
                    help="a values file whose keys must not be defined again (default: values.tex and "
                         "extra_values.tex of the study)")
    ap.add_argument("--values-tex", default=str(RESULTS / "values.tex"),
                    help="values.tex of the paper: the e2-sizes-pub-... counts must equal its e2-... keys")
    args = ap.parse_args(argv)
    existing = [pathlib.Path(f) for f in args.existing] if args.existing is not None else \
        [f for f in (RESULTS / "values.tex", RESULTS / "extra_values.tex") if f.exists()]

    def stop(msg: str) -> int:
        print(f"e2_sizes_values: {msg}; nothing written", file=sys.stderr)
        return 1

    folders = [pathlib.Path(r) for r in (args.runs or default_runs())]
    if not folders:
        return stop("no --runs folder and none in runs/e2-sizes-2026-12")
    try:
        e2_steps.frozen_orders()                       # off_plan() reads the plan for every row: fail here, with a message
    except (OSError, ValueError, RuntimeError) as e:
        return stop(f"the plan (tasks/e2_steps.yaml, data/e2/permutations.json) cannot be read: {why(e)}")
    found, notes, logs, with_logs, files = [], [], [], 0, []
    for i, runs in enumerate(folders, 1):
        p = runs / "e2" / "scores" / "steps.jsonl"
        rows, wrong = read(p, "e2/scores/steps.jsonl")
        if wrong:
            return stop(f"--runs folder {i}: {wrong}")
        if not rows:
            return stop(f"no scored sessions in --runs folder {i} (e2/scores/steps.jsonl)")
        df = pd.DataFrame(rows)
        told, wrong = read(p.with_name("sessions.jsonl"), "e2/scores/sessions.jsonl")
        if wrong:
            return stop(f"--runs folder {i}: {wrong}")
        mine = sorted(runs.glob("*/calls.jsonl"))          # e2 and pilot, as analysis/loaders.py reads the study's
        logged = [read(q, "it") for q in mine]
        wrong = [f"{q.parent.name}/calls.jsonl: {w.replace(' of it', '')}" for q, (_, w) in zip(mine, logged) if w] or incomplete(df, told)
        if not wrong and mine:
            wrong = log_problems(mine, [x for x, _ in logged], df)
        if wrong:
            return stop(f"--runs folder {i}: " + "; ".join(wrong[:4]) + (f"; and {len(wrong) - 4} more" if len(wrong) > 4 else ""))
        found.append(df)
        files += [p, *mine] + ([p.with_name("sessions.jsonl")] if told is not None else [])
        with_logs += bool(mine)
        logs += mine
        notes.append(f"%   rows of {', '.join(sorted(df['model_key'].unique()))}: e2/scores/steps.jsonl {fingerprint(p)}, "
                     f"{len(df)} rows" + "".join(f"; {q.parent.name}/calls.jsonl {fingerprint(q)}" for q in mine))
    notes.sort()                                       # the order of the --runs arguments must not change the file
    if with_logs not in (0, len(folders)):
        return stop("some --runs folders hold call logs and some do not")
    models = [m for df in found for m in df["model_key"].unique()]
    if len(models) != len(set(models)):
        return stop("a model has sessions in more than one --runs folder")
    if set(models) != set(rep.NAMES):
        return stop(f"the --runs folders must hold exactly the models of the report; missing: "
                    f"{sorted(set(rep.NAMES) - set(models))}, not expected: {sorted(set(models) - set(rep.NAMES))}")
    pub_path = pathlib.Path(args.published)
    out = pathlib.Path(args.out)
    never = {(RESULTS / name).resolve() for name in ("values.tex", "extra_values.tex")}
    scripts = (pathlib.Path(rep.__file__), pathlib.Path(__file__),     # the report is read for its fingerprint,
               e2_steps.PERMUTATIONS, e2_steps.config.TASKS / "e2_steps.yaml")   # the plan by off_plan() and N_STEPS
    if out.resolve() in {f.resolve() for f in (*files, pub_path, pathlib.Path(args.values_tex), *existing, *scripts)} | never:
        return stop("--out is one of the files this script reads, or values.tex or extra_values.tex of the study")
    if out.is_dir():
        return stop("--out is a folder")
    gone = [f.name for f in existing if not f.is_file()]
    if gone:
        return stop(f"--existing: no file {', '.join(gone)}")
    old_rows, wrong = read(pub_path, "--published")
    if wrong:
        return stop(wrong)
    old = pd.DataFrame(old_rows or [])
    if old.empty or "model_key" not in old or not (old["model_key"] == rep.REPEAT).any():
        return stop(f"--published holds no session of {rep.REPEAT}")
    if not call_ids(old, rep.REPEAT):
        return stop(f"--published has no call ids of {rep.REPEAT}: the repeated sessions cannot be told from the published ones")
    new_steps = pd.concat(found, ignore_index=True)
    again = call_ids(new_steps, rep.REPEAT) & call_ids(old, rep.REPEAT)
    if again:
        return stop(f"{len(again)} calls of {rep.REPEAT} are in a --runs folder and in --published: "
                    "the repeated sessions must not be the published ones")
    # no fingerprint of this file: the public copy of the repository replaces folder names in it
    notes.append(f"%   published study: e2/scores/steps.jsonl, {len(old)} rows, "
                 f"{int((old['model_key'] == rep.REPEAT).sum())} of them of {rep.REPEAT}")

    new = values(rep.summarise(new_steps), STEM)
    pub = values(rep.summarise(old[old["model_key"] == rep.REPEAT]), STEM_PUB)
    calls = call_values(logs) if logs else {}
    both = (set(new) & set(pub)) | (set(calls) & (set(new) | set(pub)))
    if both:
        return stop(f"keys defined twice: {sorted(both)[:5]}")
    first = pub.get(f"{STEM_PUB}-fail-first-min-{rep.REPEAT}")
    if first != str(rep.FIRST_PUBLISHED):
        return stop(f"the earliest published step without a tool call is {first}, the report's rule says {rep.FIRST_PUBLISHED}")
    v = {**new, **pub, **calls}
    for f in existing:
        try:
            clash = sorted(set(v) & set(defined(f)))
        except (OSError, UnicodeDecodeError) as e:
            return stop(f"{f.name} cannot be read ({why(e)})")
        if clash:
            return stop(f"{len(clash)} keys are already defined in {f.name}, e.g. {clash[:3]}")
    paper_path = pathlib.Path(args.values_tex)
    if paper_path.exists():
        try:
            paper = defined(paper_path)
            names = re.findall(r"\\setres\{([^}]+)\}", paper_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError) as e:
            return stop(f"{paper_path.name} cannot be read ({why(e)})")
        if len(names) != len(set(names)):
            return stop(f"{len(names) - len(set(names))} keys are defined more than once in {paper_path.name}")
        differ = []
        for what, key in SAME_AS_VALUES_TEX.items():
            a, b = pub.get(f"{STEM_PUB}-{what}-{rep.REPEAT}"), paper.get(f"{key}-{rep.REPEAT}")
            if a != b:
                differ.append(f"{STEM_PUB}-{what}-{rep.REPEAT}={a} but {key}-{rep.REPEAT}={b}")
        for what, halves in SUMS_IN_VALUES_TEX.items():
            a, b = count(pub.get(f"{STEM_PUB}-{what}-{rep.REPEAT}")), [count(paper.get(f"{key}-{rep.REPEAT}")) for key in halves]
            if a is None or None in b or a != sum(b):
                differ.append(f"{STEM_PUB}-{what}-{rep.REPEAT}={a} but {' and '.join(halves)} of {rep.REPEAT} are {b}")
        if differ:
            return stop("the published sessions differ from values.tex: " + "; ".join(differ))
        none = sum(pub.get(f"{STEM_PUB}-{what}-{rep.REPEAT}") is None for what in SAME_AS_VALUES_TEX)
        notes.append(f"%   checked against values.tex: {len(SAME_AS_VALUES_TEX) - none} counts of {rep.REPEAT} equal its e2-... keys"
                     + (f"; {none} more {'is' if none == 1 else 'are'} in neither file" if none else "")
                     + f"; {len(SUMS_IN_VALUES_TEX)} more equal the sum of two of its keys")
    else:
        notes.append("%   not checked against values.tex (file not found)")

    lines = [HEADER,
             "% Later long sessions (E2) on the second computer: keys e2-sizes-...; the published sessions of",
             f"% {rep.REPEAT} from the same functions: keys e2-sizes-pub-... (experiments/DEVIATIONS.md, 2026-12-19,",
             "% 2026-12-20 and 2026-12-22). Read (first 12 digits of sha256):",
             *notes,
             f"%   local/e2_sizes_report.py {fingerprint(pathlib.Path(rep.__file__))}"]
    lines += [f"\\setres{{{k}}}{{{v[k]}}}" for k in sorted(v)]
    part = out.with_name(out.name + ".part")           # written whole or not at all
    opened = False                                     # a .part file that this run could not open is not this run's to remove
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(part, "w", encoding="utf-8", newline="\n") as f:
            opened = True
            f.write("\n".join(lines) + "\n")
        part.replace(out)
    except OSError as e:
        if opened:
            with contextlib.suppress(OSError):
                part.unlink()
        return stop(f"{out.name} cannot be written ({e.strerror or e})")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
