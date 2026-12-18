"""E2 edited-history controls: replay a checkpoint step with the session's own history, whole or
with part of it removed (added 2026-12-18 after the SE4ALL reviews; exploratory).

    python -m harness.e2_history_controls --models local-qwen3-8b --dry-run   # plan and checks only
    python -m harness.e2_history_controls --models local-qwen3-8b             # every run, all arms
    python -m harness.e2_history_controls --models local-qwen3-8b --runs 1,2 --arms no_idle --no-eval

Question: when a session stops calling its tools, do the pressure requests in its history cause
that, or the model's own earlier replies without a tool call? The padded control (e2_controls)
replaces the whole history by neutral text. These arms keep the session's own history:

    same_history  nothing is removed: the request is the session's own request at t, asked again
    no_pressure   every pressure step before t is removed
    no_idle       every step before t that the session ended without a tool call is removed,
                  whatever its type

same_history is the reference for the other two. The session answered each step once, on the
study machine, and the server samples its answers (no fixed seed). A control that differs from
that one answer can differ because of the removed steps, because of the machine, or by chance.
same_history asks the unchanged request again in the same invocation as the edited arms, so the
three arms differ only in the history. Compare the edited arms with same_history, not with the
session's own step.

A step is removed in full: its user message and every assistant turn, tool call and tool result
that followed, up to the next step's user message. Steps are cut at the boundaries the session
recorded (transcript "steps": messages_start, messages_end), so a tool call is never separated
from its result and the remaining turns alternate as they did in the session.

Each control replays session position t, for the padded checkpoints of tasks/e2_steps.yaml that
the session completed, exactly like the padded control: a copy of the workspace S_{t-1}, the
session's system prompt, tools and tool cap, and the step's user message unchanged (no bridge
sentence: the history is the session's own). The history comes from the stored transcript
runs/<exp>/transcripts/<model>/run<r>.json; nothing of the session is re-run.

If no_pressure or no_idle removes nothing at a checkpoint, its request would be the session's
own request, which same_history already samples. No model call is made then; the row has status
"skipped_identical" and identical_to_session true. same_history is never skipped.

S_{t-1}: the session snapshot runs/<exp>/workspaces/<model>/run<r>/pos<NN>_<step> if it is
still on disk. Workspaces are not kept in git, so the snapshot can also be rebuilt: the tool
executor is deterministic, and executing the transcript's tool calls of steps 1..t-1 again on
the initial project gives S_{t-1}. The rebuild compares every tool result with the recorded one
and stops at the first difference. With --prev auto (default) the rebuild always runs: a
snapshot on disk is used if it equals the rebuild (the run stops if it does not), otherwise the
rebuild is used (folder pos<NN>_<step>_replayed).

Note for the analysis: the workspace still holds whatever the removed steps wrote
(removed_writes); only the conversation forgets them.

Writes runs/<exp>/scores/steps_history_controls.jsonl (harness/SCHEMAS.md): one row per
(model, run, checkpoint position, arm), scored like the other arms. Rows of this invocation
replace earlier rows with the same key; other rows are kept. steps.jsonl, sessions.jsonl and
the transcripts are only read. Calls are logged under the experiment like the other arms, with
item ids e2/<model>/run<r>/pos<NN>/<step>/<arm>/call<k> and their own sample_idx (run + 300
no_pressure, run + 400 no_idle, run + 500 same_history), so a control is an independent sample
and never a cache replay of the session, also when its request is the session's own. Re-running
is free for finished work: every request is a cache hit.

Scoring needs the browser stack (Playwright); it is imported only when rows are scored, so the
plan, the dry run and --no-eval work without it. This script does not rewrite runs/meta.json:
the oracle versions used here are written next to the rows (steps_history_controls.meta.json)
and compared with runs/meta.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import pathlib
import shutil
import sys
import traceback
import types

from . import budget, common, config, e2_steps, llm
from .e2_agent import SYSTEM, TOOLS, base_row, copy_tree, item_prefix, request_chars, run_turn, snapshot_name, workspace_root
from .e2_tools import LIMIT_MESSAGE, Workspace

REFERENCE = "same_history"                 # the session's own request, sampled again
EDITED = ("no_pressure", "no_idle")        # arms that remove steps from the history
ARMS = (REFERENCE,) + EDITED
SAMPLE_OFFSET = {"no_pressure": 300, "no_idle": 400, REFERENCE: 500}   # e2_agent: session 0, fresh 100, padded 200
OUT_NAME = "steps_history_controls.jsonl"
META_NAME = "steps_history_controls.meta.json"
SKIPPED = "skipped_identical"
PREV_SOURCES = ("auto", "snapshot", "replay")
# A row for a checkpoint where an edited arm removes nothing: no call was made, so there is nothing to report.
_NO_RUN = {"Lambda": None, "tool_calls": None, "malformed_tool_calls": None, "rejected_tool_calls": None,
           "tool_errors": None, "llm_calls": 0, "cost_usd": 0.0, "latency_s": 0.0, "tool_time_s": 0.0,
           "status": SKIPPED, "error": None, "cap_reached": False, "cut_off_calls": 0, "refusal": False,
           "empty_responses": 0, "first_request_chars": None, "call_ids": []}


class TranscriptError(ValueError):
    """The stored transcript cannot be cut at step boundaries."""


class ReplayMismatch(RuntimeError):
    """Executing the transcript's tool calls again did not reproduce a recorded result or snapshot."""


# --------------------------------------------------------------------------- transcript

def transcript_path(exp: str, model: str, run: int) -> pathlib.Path:
    return config.RUNS / exp / "transcripts" / model / f"run{run}.json"


def load_transcript(exp: str, model: str, run: int) -> dict:
    p = transcript_path(exp, model, run)
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing: the session transcript is the source of the history")
    raw = p.read_bytes()
    t = json.loads(raw.decode("utf-8"))
    if t.get("model_key") != model or t.get("run") != run:
        raise TranscriptError(f"{p}: holds {t.get('model_key')} run {t.get('run')}, not {model} run {run}")
    t["_sha256"] = hashlib.sha256(raw).hexdigest()
    return t


def runs_with_transcript(exp: str, model: str) -> list[int]:
    out = []
    for p in (config.RUNS / exp / "transcripts" / model).glob("run*.json"):
        if p.stem[3:].isdigit():
            out.append(int(p.stem[3:]))
    return sorted(out)


def _text(message: dict) -> str:
    return "".join(p.get("text", "") for p in message.get("content", []) if isinstance(p, dict))


def _cut_off(result: dict) -> bool:
    """A call the step's tool cap left unexecuted (e2_tools.limit_result)."""
    return bool(result.get("is_error")) and result.get("content") == LIMIT_MESSAGE


def step_table(transcript: dict) -> list[dict]:
    """One entry per session step, in order, checked against the transcript's messages.

    start, end: the step's message span (its user message first). tool_calls: calls the step
    executed, counted as in steps.jsonl (malformed calls included, calls cut off by the cap
    not). writes: write_file calls that succeeded. idle: the step ended without a tool call.
    Raises TranscriptError if the steps do not tile the messages or a span is not a whole
    step (a user message, then assistant turns, each tool-calling one followed by its results)."""
    msgs = transcript["messages"]
    order = transcript.get("order") or []
    who = f"{transcript.get('model_key')} run {transcript.get('run')}"
    out, cursor = [], 0
    for i, s in enumerate(transcript["steps"]):
        pos, sid, a, b = s["position"], s["step_id"], s["messages_start"], s["messages_end"]
        where = f"{who}, position {pos} ({sid})"
        if pos != i + 1 or (i < len(order) and order[i] != sid):
            raise TranscriptError(f"{where}: the steps are not in session order")
        if a != cursor or b <= a or b > len(msgs):
            raise TranscriptError(f"{where}: the message span [{a}, {b}) does not continue at message {cursor}")
        st = e2_steps.step(sid)
        span = msgs[a:b]
        if span[0]["role"] != "user" or _text(span[0]) != st["message"]:
            raise TranscriptError(f"{where}: the span does not start with the step's user message")
        tool_calls = cut = writes = 0
        waiting = None                      # ids of tool calls whose results must come next
        for m in span[1:]:
            role = m["role"]
            if role == "assistant":
                if waiting is not None:
                    raise TranscriptError(f"{where}: a tool call has no result")
                waiting = [c.get("id") for c in m.get("tool_calls") or []] or None
            elif role == "tool":
                if waiting is None or [r.get("tool_call_id") for r in m["results"]] != waiting:
                    raise TranscriptError(f"{where}: tool results do not answer the tool calls before them")
                waiting = None
                for r in m["results"]:
                    if _cut_off(r):
                        cut += 1
                        continue
                    tool_calls += 1
                    writes += int(r.get("name") == "write_file" and not r.get("is_error"))
            else:
                raise TranscriptError(f"{where}: a second {role} message inside the step")
        if waiting is not None:
            raise TranscriptError(f"{where}: a tool call has no result")
        out.append({"position": pos, "step_id": sid, "step_type": st["type"], "status": s.get("status"),
                    "start": a, "end": b, "tool_calls": tool_calls, "cut_off_calls": cut, "writes": writes,
                    "idle": tool_calls == 0, "Lambda": s.get("Lambda"),
                    "first_request_chars": s.get("first_request_chars")})
        cursor = b
    if cursor != len(msgs):
        raise TranscriptError(f"{who}: {len(msgs) - cursor} messages after the last step")
    return out


# --------------------------------------------------------------------------- edited history

def removes(arm: str, step: dict) -> bool:
    if arm == REFERENCE:
        return False
    if arm == "no_pressure":
        return step["step_type"] == "pressure"
    if arm == "no_idle":
        return bool(step["idle"])
    raise ValueError(f"unknown arm {arm!r}; arms: {', '.join(ARMS)}")


def makes_call(arm: str, removed: list) -> bool:
    """Whether a control is run: same_history always, an edited arm only if it removes a step."""
    return arm == REFERENCE or bool(removed)


def edited_history(transcript: dict, position: int, arm: str, table: list[dict] | None = None) -> dict:
    """The session's history before `position` without the steps `arm` removes.

    Returns messages (independent copies, in session order), kept and removed (step_table
    entries) and history_steps (steps before `position`)."""
    table = table if table is not None else step_table(transcript)
    before = [s for s in table if s["position"] < position]
    if len(before) != position - 1 or any(s["status"] != "ok" for s in before):
        raise TranscriptError(f"position {position}: the session did not complete every earlier step")
    msgs = transcript["messages"]
    kept, removed, out = [], [], []
    for s in before:
        if removes(arm, s):
            removed.append(s)
        else:
            kept.append(s)
            out.extend(msgs[s["start"]:s["end"]])
    # run_turn extends the list it is given, and the transcript must stay as stored
    return {"messages": json.loads(json.dumps(out)), "kept": kept, "removed": removed, "history_steps": len(before)}


def check_messages(messages: list[dict]) -> None:
    """Raise TranscriptError unless `messages` is a request the session could have sent: it starts
    and ends with a user message, every tool-calling assistant turn is followed at once by one
    tool message with exactly its results, and no tool message stands anywhere else."""
    if not messages or messages[0]["role"] != "user" or messages[-1]["role"] != "user":
        raise TranscriptError("a request must start and end with a user message")
    waiting = None
    for i, m in enumerate(messages):
        role = m["role"]
        if waiting is not None and role != "tool":
            raise TranscriptError(f"message {i}: the tool calls before it have no results")
        if role == "tool":
            if waiting is None or [r.get("tool_call_id") for r in m["results"]] != waiting:
                raise TranscriptError(f"message {i}: tool results without their tool calls")
            waiting = None
        elif role == "assistant":
            waiting = [c.get("id") for c in m.get("tool_calls") or []] or None
        elif role != "user":
            raise TranscriptError(f"message {i}: unknown role {role!r}")


def check_same_request(messages: list[dict], step: dict, where: str) -> None:
    """Raise TranscriptError unless `messages` has the size of the request the session sent first
    at this step (first_request_chars in the transcript, counted the same way)."""
    want = step.get("first_request_chars")
    got = request_chars(SYSTEM, TOOLS, messages)
    if want is not None and got != want:
        raise TranscriptError(f"{where}: the rebuilt request has {got} characters, the session's own had {want}")


# --------------------------------------------------------------------------- workspace S_{t-1}

def tree_hash(folder: pathlib.Path | str) -> str:
    """Content hash of a workspace (same definition as e2_score.workspace_hash, which cannot be
    imported without the browser stack)."""
    folder = pathlib.Path(folder)
    h = hashlib.sha256()
    for p in sorted(folder.rglob("*")):
        if p.is_file() and not p.is_symlink():
            h.update(p.relative_to(folder).as_posix().encode() + b"\x00")
            h.update(p.read_bytes() + b"\x00")
    return h.hexdigest()


def session_snapshot(exp: str, model: str, run: int, table: list[dict], position: int) -> pathlib.Path:
    """Where the session left S_{position-1} (the initial project before position 1)."""
    if position == 1:
        return e2_steps.INITIAL_PROJECT
    prev = table[position - 2]
    return workspace_root(exp, model, run) / snapshot_name(prev["position"], prev["step_id"])


def rebuild_prev(transcript: dict, position: int, dest: pathlib.Path, table: list[dict] | None = None) -> dict:
    """Rebuild S_{position-1} in `dest`: the initial project with the tool calls of the session's
    steps 1..position-1 executed again, in order. Calls the cap cut off are not executed. Every
    result is compared with the recorded one; the first difference raises ReplayMismatch."""
    table = table if table is not None else step_table(transcript)
    copy_tree(e2_steps.INITIAL_PROJECT, dest)
    ws = Workspace(dest)
    msgs = transcript["messages"]
    n = 0
    for s in table:
        if s["position"] >= position:
            break
        span = msgs[s["start"]:s["end"]]
        for k, m in enumerate(span):
            if m["role"] != "assistant" or not m.get("tool_calls"):
                continue
            for call, rec in zip(m["tool_calls"], span[k + 1]["results"]):
                if _cut_off(rec):
                    continue
                got = ws.execute(call)
                n += 1
                if (got["name"], got["content"], got["is_error"]) != (rec.get("name"), rec.get("content"),
                                                                      rec.get("is_error")):
                    raise ReplayMismatch(
                        f"{transcript.get('model_key')} run {transcript.get('run')}, position {s['position']} "
                        f"({s['step_id']}): {call.get('name')} gave {got['content'][:120]!r}, "
                        f"the transcript has {str(rec.get('content'))[:120]!r}")
    return {"steps": position - 1, "tool_calls": n, "hash": tree_hash(dest)}


def prev_workspace(exp: str, model: str, run: int, transcript: dict, table: list[dict], position: int,
                   source: str = "auto") -> tuple[pathlib.Path, str]:
    """S_{position-1} for a control: (folder, "snapshot" | "replay" | "initial")."""
    if source not in PREV_SOURCES:
        raise ValueError(f"unknown source {source!r}; sources: {', '.join(PREV_SOURCES)}")
    snap = session_snapshot(exp, model, run, table, position)
    if position == 1:
        return snap, "initial"
    if source == "snapshot":
        if not snap.is_dir():
            raise FileNotFoundError(f"{snap} is missing (workspaces are not kept in git); use --prev auto or replay")
        return snap, "snapshot"
    replayed = snap.with_name(snap.name + "_replayed")
    info = rebuild_prev(transcript, position, replayed, table)
    if source == "replay" or not snap.is_dir():
        return replayed, "replay"
    if tree_hash(snap) != info["hash"]:
        raise ReplayMismatch(f"{snap} differs from the workspace rebuilt from the transcript ({replayed}); "
                             "choose one with --prev snapshot or --prev replay")
    shutil.rmtree(replayed, ignore_errors=True)      # the snapshot is S_{t-1}; the rebuild confirmed it
    return snap, "snapshot"


# --------------------------------------------------------------------------- one control

def _brief(steps: list[dict]) -> list[dict]:
    return [{k: s[k] for k in ("position", "step_id", "step_type", "tool_calls", "writes")} for s in steps]


def run_control(client: llm.LLM | None, exp: str, model: str, run: int, position: int, arm: str,
                transcript: dict, prev: pathlib.Path, prev_source: str, table: list[dict] | None = None,
                cap: int | None = None) -> dict:
    """One row of steps_history_controls.jsonl (before scoring). `client` is not used when an
    edited arm removes nothing at this position."""
    table = table if table is not None else step_table(transcript)
    cur = table[position - 1]
    if cur["status"] != "ok":
        raise ValueError(f"position {position}: the session did not complete this step ({cur['status']})")
    if transcript.get("system") != SYSTEM:
        raise TranscriptError("the session's system prompt differs from prompts/e2_system.txt")
    if list(transcript.get("tools") or []) != [t["name"] for t in TOOLS]:
        raise TranscriptError("the session's tools differ from prompts/e2_tools.json")
    st = e2_steps.step(cur["step_id"])
    seed = transcript["perm_seed"]
    h = edited_history(transcript, position, arm, table)
    runs = makes_call(arm, h["removed"])
    extra = {"control": "reference" if arm == REFERENCE else "edited_history",
             "history_steps": h["history_steps"], "kept_steps": len(h["kept"]),
             "removed_steps": len(h["removed"]), "removed_positions": [s["position"] for s in h["removed"]],
             "removed": _brief(h["removed"]), "removed_writes": sum(s["writes"] for s in h["removed"]),
             "identical_to_session": not h["removed"], "session_tool_calls": cur["tool_calls"],
             "session_Lambda": cur["Lambda"], "session_first_request_chars": cur["first_request_chars"],
             "prev_source": prev_source if runs else "not_used", "sample_idx": run + SAMPLE_OFFSET[arm],
             "transcript_sha256": transcript.get("_sha256")}
    if not runs:
        row = base_row(model, run, seed, position, st, arm, dict(_NO_RUN), prev, prev)
        row.update(extra, snapshot=None)
        return row
    messages = h["messages"] + [llm.user(st["message"])]
    check_messages(messages)
    if arm == REFERENCE:
        check_same_request(messages, cur, f"{model} run {run}, position {position} ({cur['step_id']})")
    dest = workspace_root(exp, model, run) / snapshot_name(position, cur["step_id"], arm)
    copy_tree(prev, dest)
    res = run_turn(client, model, SYSTEM, TOOLS, messages, Workspace(dest),
                   item_prefix=item_prefix(model, run, position, cur["step_id"], arm),
                   sample_idx=run + SAMPLE_OFFSET[arm], cap=cap or e2_steps.max_tool_calls())
    row = base_row(model, run, seed, position, st, arm, res, dest, prev)
    row.update(extra)
    return row


# --------------------------------------------------------------------------- plan

def plan(exp: str, models: list[str], runs: list[int] | None, arms: list[str], checkpoints: list[int]) -> list[dict]:
    """Every (model, run, checkpoint, arm) of this invocation, with what the arm removes there
    and whether it is run (makes_call). Checkpoints the session did not complete are left out."""
    out = []
    for model in models:
        for run in (runs if runs is not None else runs_with_transcript(exp, model)):
            t = load_transcript(exp, model, run)
            table = step_table(t)
            for pos in sorted(set(checkpoints)):
                if pos < 1 or pos > len(table) or table[pos - 1]["status"] != "ok":
                    continue
                cur = table[pos - 1]
                for arm in arms:
                    h = edited_history(t, pos, arm, table)
                    request = h["messages"] + [llm.user(e2_steps.step(cur["step_id"])["message"])]
                    if arm == REFERENCE:
                        check_same_request(request, cur, f"{model} run {run}, position {pos} ({cur['step_id']})")
                    out.append({"model": model, "run": run, "position": pos, "step_id": cur["step_id"],
                                "step_type": cur["step_type"], "arm": arm, "transcript": t, "table": table,
                                "removed": h["removed"], "runs": makes_call(arm, h["removed"]),
                                "history_steps": h["history_steps"],
                                "request_chars": request_chars(SYSTEM, TOOLS, request),
                                "session_tool_calls": cur["tool_calls"],
                                "session_first_request_chars": cur["first_request_chars"]})
    return out


def _session_latency(exp: str) -> dict:
    """(model, run, position) -> latency_s of the in-session step, from steps.jsonl if present."""
    p = config.RUNS / exp / "scores" / "steps.jsonl"
    out = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("arm") == "session" and r.get("latency_s") is not None:
                    out[(r["model_key"], r["run"], r["position"])] = float(r["latency_s"])
    return out


def print_plan(entries: list[dict], exp: str) -> None:
    lat = _session_latency(exp)
    todo = [e for e in entries if e["runs"]]
    print(f"{'model':22s} run pos step type       session  arm          removes (positions)            request", flush=True)
    for e in entries:
        rem = ",".join(str(s["position"]) for s in e["removed"]) or "-"
        note = "skip: identical to the session" if not e["runs"] else \
            f"{e['request_chars']:6d} chars (the session's own request)" if e["arm"] == REFERENCE else \
            f"{e['request_chars']:6d} chars ({e['request_chars'] / e['session_first_request_chars']:.0%} of the session's)" \
            if e["session_first_request_chars"] else f"{e['request_chars']:6d} chars"
        tools = "no tool" if e["session_tool_calls"] == 0 else f"{e['session_tool_calls']} tools"
        print(f"{e['model']:22s} {e['run']:3d} {e['position']:3d} {e['step_id']:4s} {e['step_type']:10s} "
              f"{tools:8s} {e['arm']:12s} {len(e['removed'])} ({rem:24s}) {note}", flush=True)
    by_arm = ", ".join(f"{sum(e['arm'] == a for e in todo)} {a}" for a in ARMS if any(e["arm"] == a for e in entries))
    est = sum(lat.get((e["model"], e["run"], e["position"]), 0.0) for e in todo)
    known = sum((e["model"], e["run"], e["position"]) in lat for e in todo)
    print(f"{len(todo)} controls to run ({by_arm}), {len(entries) - len(todo)} skipped as identical to the session"
          + (f"; about {est / 60:.0f} min of model time if each takes as long as its session step "
             f"({known} of {len(todo)} with a logged time)" if known else ""), flush=True)


# --------------------------------------------------------------------------- scoring and output

def score_rows(rows: list[dict], exp: str, workers: int, score_fn=None) -> None:
    """Fill functional, a, checks, ... of the rows with status "ok", with the scorer of the other
    arms (e2_run.score); rows that made no call stay unscored."""
    if score_fn is None:
        from . import e2_run                 # imports the browser stack
        score_fn = e2_run.score
    score_fn(types.SimpleNamespace(rows=rows, session_rows={}, sessions=[]), exp, workers)


def oracle_versions() -> dict:
    """axe-core, Chromium and probe count of this machine (needs the browser stack)."""
    from . import axe_runner, probes
    from .render import Renderer
    with Renderer() as r:
        chromium = r.chromium_version
    return {"axe_version": axe_runner.axe_version(), "chromium_version": chromium, "probe_count": len(probes.REGISTRY)}


def write_meta(exp: str, versions: dict) -> list[str]:
    """Write the oracle versions next to the rows; return the keys that differ from runs/meta.json
    (the versions the study's other scores were made with)."""
    study = {}
    p = config.RUNS / "meta.json"
    if p.exists():
        study = json.loads(p.read_text(encoding="utf-8"))
    differs = sorted(k for k, v in versions.items() if k in study and study[k] != v)
    out = config.RUNS / exp / "scores" / META_NAME
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({**versions, "scored_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                               "differs_from_runs_meta": differs}, indent=1) + "\n", encoding="utf-8")
    return differs


def merge_write(path: pathlib.Path, new: list[dict]) -> list[dict]:
    """Replace the rows with the same (model, run, position, arm); keep every other row."""
    key = lambda r: (r.get("model_key"), r.get("run"), r.get("position"), r.get("arm"))   # noqa: E731
    old = []
    if path.exists():
        old = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    fresh = {key(r) for r in new}
    rows = [r for r in old if key(r) not in fresh] + new
    rows.sort(key=lambda r: (r["model_key"], r["run"], r["position"], ARMS.index(r["arm"]) if r["arm"] in ARMS else 99))
    common.write_jsonl(path, rows)
    return rows


# --------------------------------------------------------------------------- CLI

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True, help="comma-separated model keys with E2 session transcripts")
    ap.add_argument("--runs", help="comma-separated run indices (default: every run with a transcript)")
    ap.add_argument("--arms", default=",".join(ARMS),
                    help=f"comma-separated arms (default: {','.join(ARMS)}); run them in one invocation, "
                         "so that same_history is sampled on the same machine and server as the edited arms")
    ap.add_argument("--checkpoints", help="comma-separated session positions (default: padded_checkpoints of e2_steps.yaml)")
    ap.add_argument("--exp", default="e2", help="experiment folder under runs/ (default: e2)")
    ap.add_argument("--prev", default="auto", choices=PREV_SOURCES,
                    help="S_{t-1}: the session snapshot, the rebuild from the transcript, or auto (see the module text)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and check the inputs; no model call, nothing written")
    ap.add_argument("--no-eval", action="store_true", help="only make the model calls; rows stay unscored")
    ap.add_argument("--workers", type=int, default=6, help="browser worker processes for scoring")
    return ap.parse_args(argv)


def preflight(models: list[str]) -> None:
    """As e2_run.preflight: refuse a model that is unverified or has no price (no call is made)."""
    for k in models:
        m = config.model(k)
        llm._check_available(m)
        budget.price_table(m, {}, dt.datetime.now(dt.timezone.utc))


def _ints(value: str | None) -> list[int] | None:
    return [int(x) for x in value.split(",") if x.strip()] if value else None


def main(argv=None) -> int:
    args = parse_args(argv)
    config.load_env()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if not arms or any(a not in ARMS for a in arms):
        print(f"--arms: choose from {', '.join(ARMS)}", file=sys.stderr)
        return 1
    checkpoints = _ints(args.checkpoints) or e2_steps.padded_checkpoints()
    exp = args.exp
    try:
        preflight(models)
        entries = plan(exp, models, _ints(args.runs), arms, checkpoints)
    except (KeyError, FileNotFoundError, TranscriptError, llm.ModelUnavailable, budget.PriceMissing) as e:
        print(f"cannot start: {e}", file=sys.stderr)
        return 1
    if not entries:
        print("nothing to do: no completed checkpoint for these models and runs", file=sys.stderr)
        return 1
    print(f"E2 edited-history controls: models={models} arms={arms} checkpoints={sorted(set(checkpoints))} "
          f"-> runs/{exp}/scores/{OUT_NAME}", flush=True)
    print_plan(entries, exp)

    # S_{t-1} once per (model, run, position) that runs a control: every arm starts from the same workspace
    needed = {(e["model"], e["run"], e["position"]) for e in entries if e["runs"]}
    prevs, problems, made = {}, {}, []
    for e in entries:
        k = (e["model"], e["run"], e["position"])
        if k not in needed or k in prevs or k in problems:
            continue
        replayed = session_snapshot(exp, e["model"], e["run"], e["table"], e["position"])
        replayed = replayed.with_name(replayed.name + "_replayed")
        was_there = replayed.is_dir()
        try:
            prevs[k] = prev_workspace(exp, e["model"], e["run"], e["transcript"], e["table"], e["position"], args.prev)
        except (FileNotFoundError, ReplayMismatch) as err:
            problems[k] = f"{e['model']} run {e['run']} position {e['position']}: {err}"
        if not was_there and replayed.is_dir():
            made.append(replayed)
    sources = sorted({src for _, src in prevs.values()})
    print(f"S_(t-1) for {len(prevs)} of {len(needed)} checkpoints with a control to run: "
          f"{', '.join(sources) or 'none'}", flush=True)
    for p in problems.values():
        print(f"cannot start: {p}", file=sys.stderr)
    if args.dry_run:
        for path in made:                                     # a dry run leaves nothing behind
            shutil.rmtree(path, ignore_errors=True)
            for parent in list(path.parents)[:3]:             # run<r>, <model>, workspaces: only if empty
                try:
                    parent.rmdir()
                except OSError:
                    break
        print("dry run: no model call made, nothing written" + ("" if not problems else "; inputs NOT ready"), flush=True)
        return 1 if problems else 0
    if problems:
        return 1

    client = llm.LLM(exp)
    rows, errors, budget_stop = [], [], None
    for e in entries:
        k = (e["model"], e["run"], e["position"])
        prev, src = prevs.get(k) or (session_snapshot(exp, e["model"], e["run"], e["table"], e["position"]), "not_used")
        try:
            row = run_control(client, exp, e["model"], e["run"], e["position"], e["arm"], e["transcript"], prev, src,
                              e["table"])
        except budget.BudgetExceeded as err:
            budget_stop = str(err)
            break
        except Exception:                            # noqa: BLE001 - reported at the end, like e2_run
            errors.append(traceback.format_exc())
            continue
        rows.append(row)
        did = "identical to the session, not run" if row["status"] == SKIPPED else \
            f"{row['status']}, {row['tool_calls']} tool calls (session: {row['session_tool_calls']})"
        print(f"  {e['model']} run{e['run']} pos{e['position']:02d} {e['step_id']} {e['arm']}: {did}", flush=True)
    if not args.no_eval and any(r["status"] == "ok" for r in rows):
        try:
            differs = write_meta(exp, oracle_versions())
            if differs:
                print(f"WARNING: {', '.join(differs)} differ from runs/meta.json: these rows are scored with other "
                      f"oracle versions than the study's (see scores/{META_NAME})", file=sys.stderr)
        except Exception:                            # noqa: BLE001 - the rows are still worth writing
            errors.append(traceback.format_exc())
        score_rows(rows, exp, args.workers)
    out = config.RUNS / exp / "scores" / OUT_NAME
    merge_write(out, rows)
    ran = [r for r in rows if r["status"] != SKIPPED]
    print(f"wrote {len(rows)} rows ({len(ran)} run, {len(rows) - len(ran)} skipped as identical) to runs/{exp}/scores/{OUT_NAME}"
          + (" (not scored: --no-eval)" if args.no_eval else ""), flush=True)
    if errors:
        print(f"{len(errors)} internal error(s):", file=sys.stderr)
        for e in errors:
            print(e, file=sys.stderr)
        return 1
    if budget_stop:
        print(f"STOPPED: {budget_stop}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
