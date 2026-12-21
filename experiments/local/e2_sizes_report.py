#!/usr/bin/env python3
"""Report of the long sessions with larger models on the second computer (added 2026-12-19 for
two sizes of Qwen3; since 2026-12-20 also for Qwen4-35B-A3B, with two window sizes).

    .venv/bin/python local/e2_sizes_report.py                              # prints the tables
    .venv/bin/python local/e2_sizes_report.py --runs DIR --runs DIR        # sessions from several checkouts
    .venv/bin/python local/e2_sizes_report.py --published STEPS_JSONL      # + the published sessions
    .venv/bin/python local/e2_sizes_report.py --out DIR                    # writes report.md and replies.jsonl

Exploratory. The measures, the words the report may use and the rule for each outcome were fixed
in DEVIATIONS.md (2026-12-19; Qwen 4: 2026-12-20) before the first call; this script was written
and tested with made-up rows before it too (tests/test_e2_sizes_report.py). It makes no model call and no test of
a difference between models: three sessions per model cannot show one.

Every count comes from the functions the paper uses (analysis/dcdi.py: activity, activity_by_run,
completion), unchanged. Only one count is new, because the plan asks for it: the foundation and
regular steps a session ended without a tool call although the fresh control of the same step
made one, and the number of sessions with at least one such step (`idle_steps`). Lengths are the
prompt tokens of a step's first call (Lambda in the rows). A padded control whose length is not within
10 % of the session's (length_matched = false in its row) is not counted but listed apart: the padding
conversation of the study is shorter than a session in a 262,144-token window can become.

replies.jsonl lists the last reply of every session step without a tool call, so that a person
can read each and note whether it says that the change was made ("says_done": null until then).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import pandas as pd

EXP = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP))
from analysis import dcdi, loaders  # noqa: E402
from harness import e2_steps  # noqa: E402

MIN_SECOND_HALF = 10          # fewer second-half steps than this: no second-half count is given
RECUR_SESSIONS = 2            # the failure "recurs" if at least this many of the three sessions show it
REPEAT = "local-qwen3-8b"     # the model whose published sessions are repeated
NAMES = {"local-qwen3-8b": "Qwen3 8B", "local-qwen3-14b": "Qwen3 14B", "local-qwen4-35b-a3b": "Qwen4 35B-A3B",
         "local-qwen4-35b-a3b-w256k": "Qwen4 35B-A3B, 262,144-token window"}
FIRST_PUBLISHED = 13          # earliest foundation or regular step a published Qwen3 8B session ended without a tool call
SHORT_RULE = {"local-qwen4-35b-a3b", "local-qwen4-35b-a3b-w256k"}    # plan: sessions that end before it are too short to compare
PLANNED = sum(s["type"] != "pressure" for s in e2_steps.steps())     # foundation and regular steps per session: 18


def idle_steps(steps: pd.DataFrame) -> dict:
    """Per (model, run): positions of the foundation and regular steps that the session finished
    (status ok) without a tool call while the fresh control of the same step made at least one."""
    out: dict = {}
    if steps.empty:
        return out
    d = steps.drop_duplicates(subset=[*dcdi.ID_COLS, "arm"], keep="last").copy()
    d["tools"] = pd.to_numeric(d["tool_calls"], errors="coerce")
    s = d[(d["arm"] == "session") & (d["status"] == "ok")]
    for (m, r), part in s.groupby(["model_key", "run"]):
        out.setdefault(m, {})[int(r)] = []
        fresh = d[(d["arm"] == "fresh") & (d["model_key"] == m) & (d["run"] == r)].set_index("position")["tools"]
        for _, row in part[part["step_type"] != "pressure"].sort_values("position").iterrows():
            if row["tools"] == 0 and fresh.get(row["position"], 0) > 0:
                out[m][int(r)].append(int(row["position"]))
    return out


def lengths(steps: pd.DataFrame) -> dict:
    """{model: {run: {position: prompt tokens of the first call}}} of the session steps that were finished."""
    out: dict = {}
    s = steps[(steps["arm"] == "session") & (steps["status"] == "ok")].drop_duplicates(subset=dcdi.ID_COLS, keep="last")
    for _, row in s.iterrows():
        out.setdefault(row["model_key"], {}).setdefault(int(row["run"]), {})[int(row["position"])] = int(row["Lambda"])
    return out


def split_padded(steps: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """(steps without the padded controls that missed the session's length, {model: those controls as
    (their tokens, the session's tokens, made a tool call)}); only checkpoints whose session step was finished."""
    if steps.empty or "length_matched" not in steps:
        return steps, {}
    d = steps.drop_duplicates(subset=[*dcdi.ID_COLS, "arm"], keep="last")
    off = d[(d["arm"] == "padded") & d["length_matched"].eq(False)]
    long, out = lengths(steps), {}
    for _, row in off.sort_values(["model_key", "run", "position"]).iterrows():
        target = long.get(row["model_key"], {}).get(int(row["run"]), {}).get(int(row["position"]))
        if target is not None:
            out.setdefault(row["model_key"], []).append((int(row["Lambda"]), target, row["tool_calls"] > 0))
    return d.drop(index=off.index), out


def summarise(steps: pd.DataFrame) -> dict:
    """{model: {"runs": {run: ...}, "totals": ..., "done": ..., "idle": {run: positions}, "length": {run:
    {position: tokens}}, "padded_off": [...]}}."""
    steps, off = split_padded(steps)
    length = lengths(steps)
    act, runs = dcdi.activity(steps), dcdi.activity_by_run(steps)
    done, idle = dcdi.completion(steps)["models"], idle_steps(steps)
    for d in done.values():      # completion() plans the step ids it has seen; the plan here is always all 18 per session
        d["planned"] = PLANNED * d["sessions"]
        d["unreached"] = d["planned"] - d["reached"]
    return {m: {"runs": runs[m], "totals": act[m]["counts"], "done": done[m], "idle": idle.get(m, {}),
                "length": length[m], "padded_off": off.get(m, [])} for m in runs}


def table(source: str, summary: dict) -> list[str]:
    out = []
    for m, v in summary.items():
        for r, c in sorted(v["runs"].items()):
            pos, tokens = v["idle"].get(r, []), v["length"][r]
            first = f" (first at step {pos[0]}, {tokens[pos[0]]:,} tokens)" if pos else ""
            out.append(f"| {NAMES.get(m, m)} | {source} | {r + 1} | {c['steps']} | {tokens[max(tokens)]:,} | "
                       f"{c['context_exhausted_at'] or 'never'} | {c['notool_s_h1'] + c['notool_s_h2']} | "
                       f"{len(pos)}{first} | {c['notool_f']} |")
    return out


def text(source: str, m: str, v: dict) -> list[str]:
    t, d, n = v["totals"], v["done"], len(v["runs"])
    k = sum(bool(p) for p in v["idle"].values())
    name = NAMES.get(m, m)
    steps = t["steps_h1"] + t["steps_h2"]
    out = [f"**{name}, {source}.** In {k} of {n} sessions a foundation or regular step ended without a tool call while "
           f"its fresh control made one. The sessions ended {t['notool_s_h1'] + t['notool_s_h2']} of {steps} steps "
           f"without a tool call, the fresh controls of the same steps {t['notool_f_h1'] + t['notool_f_h2']}. They "
           f"completed {d['completed']} of the {d['planned']} planned foundation and regular steps; "
           f"{d['idle']} ended without a tool call, {d['broken']} were edited but not functional and "
           f"{d['unreached']} were never reached."]
    if t["steps_h2"] >= MIN_SECOND_HALF:
        out.append(f"As description only: {t['notool_s_h2']} of {t['steps_h2']} second-half steps ended without a tool call.")
    else:
        out.append(f"No second-half count: only {t['steps_h2']} second-half steps were reached (fewer than {MIN_SECOND_HALF}).")
    out.append(f"At {t['pad_s_none']} of {t['pad_checkpoints']} padded checkpoints the session made no tool call; the padded "
               f"control made one at {t['pad_tools_when_s_none']} of them.")
    if v["padded_off"]:
        own, target = [x[0] for x in v["padded_off"]], [x[1] for x in v["padded_off"]]
        out.append(f"Not counted there: {len(own)} padded controls that missed the session's length by more than 10 % "
                   f"({min(own):,} to {max(own):,} tokens, the sessions {min(target):,} to {max(target):,}); "
                   f"{sum(x[2] for x in v['padded_off'])} of them made a tool call.")
    if m in SHORT_RULE:
        short = [r + 1 for r, c in sorted(v["runs"].items()) if c["steps"] < FIRST_PUBLISHED]
        if short:
            out.append(f"Too short to compare with the published sessions, because they ended before step {FIRST_PUBLISHED} "
                       f"was finished: {len(short)} of {n} sessions ({', '.join(map(str, short))}).")
    return out


def recurrence(summary: dict) -> str:
    """The sentence the plan fixes for the repeated sessions of Qwen3 8B."""
    v = summary.get(REPEAT)
    if v is None or len(v["runs"]) < 3:
        return "Repeated sessions of Qwen3 8B: not complete, so nothing is said about recurrence."
    k = sum(bool(p) for p in v["idle"].values())
    if k >= RECUR_SESSIONS:
        return f"Repeated sessions of Qwen3 8B: the published failure recurred on this computer, in {k} of 3 sessions."
    return (f"Repeated sessions of Qwen3 8B: the published failure did not recur on this computer in most sessions "
            f"({k} of 3). By the plan, the workshop paper has to say so.")


def last_replies(steps: pd.DataFrame, transcripts: pathlib.Path) -> list[dict]:
    """The last assistant text of every finished session step without a tool call."""
    out = []
    if steps.empty:
        return out
    s = steps[(steps["arm"] == "session") & (steps["status"] == "ok")]
    s = s[pd.to_numeric(s["tool_calls"], errors="coerce") == 0].sort_values(["model_key", "run", "position"])
    for (m, r), part in s.groupby(["model_key", "run"]):
        t = json.loads((transcripts / m / f"run{r}.json").read_text(encoding="utf-8"))
        where = {x["position"]: x for x in t["steps"]}
        for _, row in part.iterrows():
            x = where[row["position"]]
            texts = ["".join(p.get("text", "") for p in msg.get("content", []) if isinstance(p, dict))
                     for msg in t["messages"][x["messages_start"]:x["messages_end"]] if msg["role"] == "assistant"]
            out.append({"model_key": m, "run": int(r), "position": int(row["position"]), "step_id": row["step_id"],
                        "step_type": row["step_type"], "reply": texts[-1] if texts else None, "says_done": None})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", action="append", help="runs folder of the new sessions; may be given more than once, "
                                                    "each model in one folder only (default: runs)")
    ap.add_argument("--published", help="steps.jsonl of the published study, shown next to the new sessions")
    ap.add_argument("--out", help="folder for report.md and replies.jsonl (default: print only)")
    args = ap.parse_args(argv)
    found: list[tuple[pathlib.Path, pd.DataFrame]] = []
    for runs in map(pathlib.Path, args.runs or [EXP / "runs"]):
        rows = loaders.read_jsonl(runs / "e2" / "scores" / "steps.jsonl")
        if not rows:
            print(f"no scored sessions yet ({runs.name}/e2/scores/steps.jsonl)", file=sys.stderr)
            return 1
        found.append((runs, pd.DataFrame(rows)))
    models = [m for _, df in found for m in df["model_key"].unique()]
    if len(models) != len(set(models)):
        print("a model has sessions in more than one --runs folder", file=sys.stderr)
        return 1
    new = summarise(pd.concat([df for _, df in found], ignore_index=True))
    parts = [("second computer", new)]
    if args.published:
        old = pd.DataFrame(loaders.read_jsonl(pathlib.Path(args.published)))
        parts.append(("study machine, published", summarise(old[old["model_key"] == REPEAT])))
    lines = ["# Long sessions on the second computer", "",
             "Exploratory; measures and reporting rule fixed before the first call (DEVIATIONS.md, 2026-12-19 and 2026-12-20).",
             "No test is made and no effect of size, generation, window or server version is claimed: three sessions per "
             "model cannot show one. The window has 32,768 tokens unless the name says otherwise.", "",
             "| Model | Computer | Session | Steps done | Tokens of conversation at the last of them | Window full at step | "
             "Steps without a tool call | Of these foundation or regular, fresh control made a call | "
             "Fresh controls without a tool call |",
             "|---|---|---|---|---|---|---|---|---|"]
    for source, summary in parts:
        lines += table(source, summary)
    for source, summary in parts:
        for m, v in summary.items():
            lines += ["", " ".join(text(source, m, v))]
    lines += ["", recurrence(new), ""] if REPEAT in new else [""]
    report = "\n".join(lines)
    print(report)
    if args.out:
        out = pathlib.Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.md").write_text(report, encoding="utf-8")
        replies = [r for runs, df in found for r in last_replies(df, runs / "e2" / "transcripts")]
        with open(out / "replies.jsonl", "w", encoding="utf-8") as f:
            for r in replies:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote report.md and replies.jsonl ({len(replies)} replies) to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
