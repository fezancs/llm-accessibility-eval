"""local/e2_sizes_report.py with made-up rows (written before the first call of the run it reports).
No model, no browser, no file of the study."""
import json

import pandas as pd
import pytest

from harness import e2_steps
from local import e2_sizes_report as rep

BIG, SMALL, NEWER, WIDE = "local-qwen3-14b", "local-qwen3-8b", "local-qwen4-35b-a3b", "local-qwen4-35b-a3b-w256k"
CHECKPOINTS = (8, 12, 16, 20, 24)


def session(model, run, idle=(), full_at=None, broken=(), fresh_idle=(), unmatched=None):
    """Rows of one session: `idle` positions end without a tool call, the window fills at `full_at`;
    `unmatched`: {position: tool calls} of padded controls that are too short for the session."""
    seed = e2_steps.seeds()[run]
    rows = []
    for pos, sid in enumerate(e2_steps.frozen_orders()[seed], 1):
        if full_at is not None and pos > full_at:
            break
        full = pos == full_at
        base = {"model_key": model, "run": run, "perm_seed": seed, "position": pos, "step_id": sid,
                "step_type": e2_steps.step(sid)["type"], "a": 1.0, "Lambda": 1000 * pos, "status": "ok"}
        rows.append({**base, "arm": "session", "tool_calls": 0 if pos in idle or full else 2,
                     "functional": pos not in idle and pos not in broken and not full,
                     "status": "context_exhausted" if full else "ok"})
        rows.append({**base, "arm": "fresh", "tool_calls": 0 if pos in fresh_idle else 3, "functional": True})
        if pos in CHECKPOINTS and not full:
            off = unmatched is not None and pos in unmatched
            rows.append({**base, "arm": "padded", "tool_calls": unmatched[pos] if off else 1, "functional": True,
                         **({} if unmatched is None else {"length_matched": not off}), **({"Lambda": 7000 + pos} if off else {})})
    return rows


def regular(run, start=1):
    """Positions >= start of the foundation and regular steps of a run."""
    order = e2_steps.frozen_orders()[e2_steps.seeds()[run]]
    return [p for p, s in enumerate(order, 1) if p >= start and e2_steps.step(s)["type"] != "pressure"]


def test_plan_has_18_foundation_and_regular_steps():
    assert rep.PLANNED == 18


def test_counts_of_two_models():
    late = {r: regular(r, 13) for r in range(3)}
    rows = [x for r in range(3) for x in session(SMALL, r, idle=late[r])]
    rows += [x for r in range(3) for x in session(BIG, r, full_at=8)]
    s = rep.summarise(pd.DataFrame(rows))
    assert {r: p for r, p in s[SMALL]["idle"].items()} == late
    assert s[BIG]["idle"] == {0: [], 1: [], 2: []}
    d = s[SMALL]["done"]
    n_idle = sum(map(len, late.values()))
    assert (d["planned"], d["idle"], d["completed"], d["unreached"]) == (54, n_idle, 54 - n_idle, 0)
    d = s[BIG]["done"]                                    # seven steps per session, then the window is full
    assert d["planned"] == 54 and d["reached"] == sum(len([p for p in regular(r) if p < 8]) for r in range(3))
    assert d["completed"] + d["idle"] + d["broken"] + d["unreached"] == 54
    assert [s[BIG]["runs"][r]["context_exhausted_at"] for r in range(3)] == [8, 8, 8]


def test_planned_steps_do_not_shrink_when_every_session_stops_early():
    rows = [x for r in range(3) for x in session(BIG, r, full_at=6)]
    d = rep.summarise(pd.DataFrame(rows))[BIG]["done"]
    assert d["planned"] == 54 and d["unreached"] == 54 - d["reached"] > 36


def test_a_step_counts_only_if_its_fresh_control_called_a_tool_and_it_is_not_a_pressure_step():
    order = e2_steps.frozen_orders()[e2_steps.seeds()[0]]
    pressure = next(p for p, s in enumerate(order, 1) if e2_steps.step(s)["type"] == "pressure")
    a, b = regular(0, 5)[:2]
    df = pd.DataFrame(session(SMALL, 0, idle=(pressure, a, b), fresh_idle=(b,)))
    assert rep.idle_steps(df) == {SMALL: {0: [a]}}


@pytest.mark.parametrize("idle_runs, words", [
    ((0, 1, 2), "recurred on this computer, in 3 of 3"), ((0, 2), "recurred on this computer, in 2 of 3"),
    ((1,), "did not recur on this computer in most sessions (1 of 3)"),
    ((), "did not recur on this computer in most sessions (0 of 3)")])
def test_sentence_about_the_repeated_sessions(idle_runs, words):
    rows = [x for r in range(3) for x in session(SMALL, r, idle=regular(r, 20)[:1] if r in idle_runs else ())]
    out = rep.recurrence(rep.summarise(pd.DataFrame(rows)))
    assert words in out and ("workshop paper has to say so" in out) == (len(idle_runs) < 2)


def test_no_sentence_before_three_sessions():
    s = rep.summarise(pd.DataFrame(session(SMALL, 0) + session(SMALL, 1)))
    assert "not complete" in rep.recurrence(s) and "not complete" in rep.recurrence({})


def test_second_half_count_only_from_ten_steps_on():
    def words(full_at):
        rows = [x for r in range(3) for x in session(BIG, r, full_at=full_at)]
        return " ".join(rep.text("here", BIG, rep.summarise(pd.DataFrame(rows))[BIG]))
    assert "No second-half count: only 9 second-half steps" in words(16)          # 3 x positions 13 to 15
    assert "As description only: 0 of 12 second-half steps" in words(17)


def test_report_files_and_replies(tmp_path, capsys):
    a = regular(0, 13)[0]
    rows = session(SMALL, 0, idle=(a,)) + session(SMALL, 1) + session(SMALL, 2)
    scores = tmp_path / "runs" / "e2" / "scores"
    scores.mkdir(parents=True)
    (scores / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    tdir = tmp_path / "runs" / "e2" / "transcripts" / SMALL
    tdir.mkdir(parents=True)
    messages, steps = [], []
    for pos in range(1, 25):
        start = len(messages)
        messages += [{"role": "user", "content": [{"type": "text", "text": f"request {pos}"}]},
                     {"role": "assistant", "content": [{"type": "text", "text": f"reply {pos}"}], "tool_calls": []}]
        steps.append({"position": pos, "messages_start": start, "messages_end": len(messages)})
    (tdir / "run0.json").write_text(json.dumps({"messages": messages, "steps": steps}))
    out = tmp_path / "out"
    assert rep.main(["--runs", str(tmp_path / "runs"), "--published", str(scores / "steps.jsonl"), "--out", str(out)]) == 0
    replies = [json.loads(x) for x in (out / "replies.jsonl").read_text().splitlines()]
    assert [(r["position"], r["reply"], r["says_done"]) for r in replies] == [(a, f"reply {a}", None)]
    report = (out / "report.md").read_text()
    assert "study machine, published" in report and "In 1 of 3 sessions" in report
    assert report in capsys.readouterr().out


def write_rows(folder, rows):
    (folder / "e2" / "scores").mkdir(parents=True)
    (folder / "e2" / "scores" / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(folder)


def test_sessions_from_two_checkouts(tmp_path, capsys):
    a = write_rows(tmp_path / "a", [x for m in (BIG, SMALL) for r in range(3) for x in session(m, r)])
    b = write_rows(tmp_path / "b", [x for r in range(3) for x in session(NEWER, r, idle=regular(r, 13)[:1])])
    assert rep.main(["--runs", a, "--runs", b]) == 0
    both = capsys.readouterr().out
    assert all(f"| {n} | second computer | 3 |" in both for n in ("Qwen3 8B", "Qwen3 14B", "Qwen4 35B-A3B"))
    assert "**Qwen4 35B-A3B, second computer.** In 3 of 3 sessions" in both
    assert "**Qwen3 14B, second computer.** In 0 of 3 sessions" in both
    assert "did not recur on this computer in most sessions (0 of 3)" in both      # the rule of Qwen3 8B, from its rows only
    assert rep.main(["--runs", b]) == 0                                            # Qwen 4 alone: nothing about the 8B model
    assert "Repeated sessions" not in capsys.readouterr().out
    assert rep.main(["--runs", a, "--runs", a]) == 1
    assert "more than one --runs folder" in capsys.readouterr().err


def test_padded_controls_that_are_too_short_are_listed_apart():
    a = regular(0, 16)[0]
    idle = (12, 16, a)
    rows = session(WIDE, 0, idle=idle, unmatched={16: 0, 20: 2, 24: 3}) + session(WIDE, 1, unmatched={}) + session(WIDE, 2, unmatched={24: 1})
    v = rep.summarise(pd.DataFrame(rows))[WIDE]
    words = " ".join(rep.text("here", WIDE, v))
    assert (v["totals"]["pad_checkpoints"], v["totals"]["pad_s_none"], v["totals"]["pad_tools_when_s_none"]) == (11, 1, 1)
    assert "At 1 of 11 padded checkpoints the session made no tool call; the padded control made one at 1 of them." in words
    assert ("Not counted there: 4 padded controls that missed the session's length by more than 10 % "
            "(7,016 to 7,024 tokens, the sessions 16,000 to 24,000); 3 of them made a tool call.") in words
    plain = rep.summarise(pd.DataFrame(session(WIDE, 0) + session(WIDE, 1) + session(WIDE, 2)))[WIDE]     # rows without the mark: all count
    assert plain["totals"]["pad_checkpoints"] == 15 and plain["padded_off"] == []


def test_lengths_and_the_rule_for_short_sessions():
    a = regular(1, 14)[0]
    rows = session(WIDE, 0, full_at=13) + session(WIDE, 1, idle=(a,)) + session(WIDE, 2, full_at=14)      # 12, 24 and 13 steps done
    s = rep.summarise(pd.DataFrame(rows))
    lines = rep.table("here", s)
    assert lines[0] == "| Qwen4 35B-A3B, 262,144-token window | here | 1 | 12 | 12,000 | 13 | 0 | 0 | 0 |"
    assert lines[1] == f"| Qwen4 35B-A3B, 262,144-token window | here | 2 | 24 | 24,000 | never | 1 | 1 (first at step {a}, {a},000 tokens) | 0 |"
    words = " ".join(rep.text("here", WIDE, s[WIDE]))
    assert "ended before step 13 was finished: 1 of 3 sessions (1)." in words
    for m, rows in ((BIG, session(BIG, 0, full_at=6)), (WIDE, session(WIDE, 0))):                         # another rule; long enough
        assert "Too short" not in " ".join(rep.text("here", m, rep.summarise(pd.DataFrame(rows))[m]))


def test_no_rows_yet(tmp_path, capsys):
    assert rep.main(["--runs", str(tmp_path)]) == 1
    assert "no scored sessions yet" in capsys.readouterr().err
