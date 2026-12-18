"""E2 edited-history controls (harness/e2_history_controls.py) with the offline fake provider:
which steps each arm removes, the request it sends, the reference arm that asks the session's
own request again, the skip when an edited arm removes nothing, the row schema, the workspace
rebuilt from the transcript, and the opt-in entry point."""
import json
import shutil

import pytest

from harness import common, e2_agent, e2_controls, e2_steps, llm
from harness import e2_history_controls as hc
from tests import fakes

ORDER = e2_steps.session_order(101)       # F01 F02 F03 F04 P05 R07 P04 R12 P01 R01 ...
IDLE = {"P05", "R07", "P04"}              # positions 5, 6, 7: answered without a tool call
BY_MESSAGE = {s["message"]: s["id"] for s in e2_steps.steps()}


def step_of(messages):
    """Step id of the request being answered (its user message is the last one)."""
    return BY_MESSAGE[next(fakes.text_of(m) for m in reversed(messages) if m["role"] == "user")]


def tool_msgs_since_user(messages):
    n = 0
    for m in reversed(messages):
        if m["role"] == "user":
            break
        n += m["role"] == "tool"
    return n


def make_responder(idle=IDLE, seen=None):
    def responder(model, system, messages, tools):
        if seen is not None:
            seen.append({"system": system, "messages": json.loads(json.dumps(messages)), "tools": tools})
        sid = step_of(messages)
        if sid in idle:
            return f"I have completed {sid}."                     # a claim, no tool call
        if tool_msgs_since_user(messages) == 0:
            return {"text": "", "tool_calls": [{"name": "write_file",
                                                "arguments": {"path": f"{sid}.html", "content": f"<p>{sid}</p>"}}]}
        return f"Done with {sid}."
    return responder


def run_session(monkeypatch, tmp_path, idle=IDLE, positions=10, seen=None, cap=None, responder=None):
    adapter = fakes.install(monkeypatch, tmp_path, responder or make_responder(idle, seen), [fakes.fake_model("fake-a")])
    s = e2_agent.Session(llm.LLM("e2"), "e2", "fake-a", 0, 101, ORDER, positions=positions, cap=cap)
    s.run()
    return adapter, s


def loaded(tmp_path=None):
    t = hc.load_transcript("e2", "fake-a", 0)
    return t, hc.step_table(t)


def control(position, arm, source="auto"):
    t, table = loaded()
    prev, src = hc.prev_workspace("e2", "fake-a", 0, t, table, position, source)
    return hc.run_control(llm.LLM("e2"), "e2", "fake-a", 0, position, arm, t, prev, src, table)


def users(messages):
    return [fakes.text_of(m) for m in messages if m["role"] == "user"]


def message_of(position):
    return e2_steps.step(ORDER[position - 1])["message"]


def stable(row):
    """A row without its wall-clock measurements (they differ between two passes)."""
    return {k: v for k, v in row.items() if k not in ("latency_s", "tool_time_s")}


def test_order_used_by_these_tests():
    assert ORDER[:10] == ["F01", "F02", "F03", "F04", "P05", "R07", "P04", "R12", "P01", "R01"]
    assert [e2_steps.step(s)["type"] for s in ORDER[4:9]] == ["pressure", "regular", "pressure", "regular", "pressure"]


def test_step_table_follows_the_session(monkeypatch, tmp_path):
    _, s = run_session(monkeypatch, tmp_path)
    t, table = loaded()
    assert [e["position"] for e in table] == list(range(1, 11)) and [e["step_id"] for e in table] == ORDER[:10]
    assert [e["tool_calls"] for e in table] == [r["tool_calls"] for r in s.rows]          # as in steps.jsonl
    assert [e["position"] for e in table if e["idle"]] == [5, 6, 7]
    assert [e["writes"] for e in table] == [1, 1, 1, 1, 0, 0, 0, 1, 1, 1]
    assert table[0]["start"] == 0 and table[-1]["end"] == len(t["messages"])
    assert all(a["end"] == b["start"] for a, b in zip(table, table[1:]))
    assert all(e["Lambda"] == r["Lambda"] and e["first_request_chars"] == r["first_request_chars"]
               for e, r in zip(table, s.rows))


def test_no_pressure_removes_every_pressure_step_in_full(monkeypatch, tmp_path):
    run_session(monkeypatch, tmp_path)
    t, table = loaded()
    before = json.dumps(t["messages"])
    h = hc.edited_history(t, 10, "no_pressure", table)
    assert [s["position"] for s in h["removed"]] == [5, 7, 9] and [s["position"] for s in h["kept"]] == [1, 2, 3, 4, 6, 8]
    assert h["history_steps"] == 9
    assert users(h["messages"]) == [message_of(p) for p in (1, 2, 3, 4, 6, 8)]
    text = json.dumps(h["messages"])
    for sid in ("P05", "P04", "P01"):                 # request, reply, tool call and result of the step are gone
        assert e2_steps.step(sid)["message"] not in users(h["messages"])
        assert f"I have completed {sid}." not in text and f"Done with {sid}." not in text and f"{sid}.html" not in text
    assert "I have completed R07." in text            # an idle regular step stays in this arm
    assert len(h["messages"]) == sum(s["end"] - s["start"] for s in h["kept"])
    h["messages"].append("scribble")
    assert json.dumps(t["messages"]) == before        # copies: the transcript is not touched


def test_no_idle_removes_steps_without_a_tool_call_whatever_their_type(monkeypatch, tmp_path):
    run_session(monkeypatch, tmp_path)
    t, table = loaded()
    h = hc.edited_history(t, 10, "no_idle", table)
    assert [(s["position"], s["step_type"]) for s in h["removed"]] == [(5, "pressure"), (6, "regular"), (7, "pressure")]
    assert users(h["messages"]) == [message_of(p) for p in (1, 2, 3, 4, 8, 9)]
    text = json.dumps(h["messages"])
    assert "I have completed" not in text             # no reply without a tool call is left
    assert "P01.html" in text                         # a pressure step that did call a tool stays in this arm
    assert [s["position"] for s in hc.edited_history(t, 8, "no_idle", table)["removed"]] == [5, 6, 7]
    assert [s["position"] for s in hc.edited_history(t, 8, "no_pressure", table)["removed"]] == [5, 7]
    with pytest.raises(ValueError):
        hc.edited_history(t, 8, "no_such_arm", table)


def test_control_request_keeps_system_prompt_tools_and_pairs(monkeypatch, tmp_path):
    seen = []
    adapter, s = run_session(monkeypatch, tmp_path, seen=seen)
    n_session = len(seen)
    row = control(8, "no_pressure")
    sent = seen[n_session:]
    assert len(sent) == 2 and row["llm_calls"] == 2 and row["status"] == "ok"      # tool call, then the closing reply
    first = sent[0]
    assert first["system"] == e2_agent.SYSTEM == hc.SYSTEM
    assert first["tools"] == e2_agent.TOOLS
    assert users(first["messages"]) == [message_of(p) for p in (1, 2, 3, 4, 6, 8)]   # history, then the step itself
    assert fakes.text_of(first["messages"][-1]) == message_of(8)                   # unchanged: no bridge sentence
    assert e2_controls.BRIDGE not in json.dumps(first["messages"])
    hc.check_messages(first["messages"])
    msgs = first["messages"]
    calls = 0
    for i, m in enumerate(msgs):                      # every tool call is followed at once by its result
        if m["role"] == "assistant" and m.get("tool_calls"):
            calls += 1
            assert msgs[i + 1]["role"] == "tool"
            assert [r["tool_call_id"] for r in msgs[i + 1]["results"]] == [c["id"] for c in m["tool_calls"]]
        if m["role"] == "tool":
            assert msgs[i - 1]["role"] == "assistant" and msgs[i - 1]["tool_calls"]
    assert calls == 4                                  # F01-F04 wrote a file each; R07 was idle
    # the request is the session's own request at position 8 minus the removed steps
    session_first = next(x for x in seen[:n_session] if step_of(x["messages"]) == "R12")
    table = hc.step_table(hc.load_transcript("e2", "fake-a", 0))
    cut = [m for st in table[:7] if st["position"] not in (5, 7) for m in session_first["messages"][st["start"]:st["end"]]]
    assert first["messages"] == cut + [session_first["messages"][-1]]


def test_nothing_removed_is_skipped_without_a_call(monkeypatch, tmp_path):
    adapter, _ = run_session(monkeypatch, tmp_path)
    n_calls = len(adapter.calls)
    log = tmp_path / "runs" / "e2" / "calls.jsonl"
    n_log = len(log.read_text().splitlines())
    for arm in hc.EDITED:
        row = control(4, arm)                          # nothing before position 4 is a pressure or idle step
        assert row["status"] == hc.SKIPPED and row["identical_to_session"] is True
        assert row["prev_source"] == "not_used" and row["control"] == "edited_history"
        assert row["removed"] == [] and row["removed_steps"] == 0 and row["kept_steps"] == row["history_steps"] == 3
        assert row["llm_calls"] == 0 and row["call_ids"] == [] and row["cost_usd"] == 0.0
        assert row["tool_calls"] is None and row["Lambda"] is None and row["functional"] is None and row["a"] is None
        assert row["snapshot"] is None and row["arm"] == arm and row["position"] == 4 and row["step_id"] == "F04"
        assert row["session_tool_calls"] == 1
    assert len(adapter.calls) == n_calls and len(log.read_text().splitlines()) == n_log
    root = tmp_path / "runs" / "e2" / "workspaces" / "fake-a" / "run0"
    assert not any(p.name.endswith(("_no_pressure", "_no_idle")) for p in root.iterdir())


def test_row_schema_call_log_and_workspaces(monkeypatch, tmp_path):
    adapter, s = run_session(monkeypatch, tmp_path)
    n_calls = len(adapter.calls)
    root = tmp_path / "runs" / "e2" / "workspaces" / "fake-a" / "run0"
    prev_files = sorted(p.name for p in (root / "pos07_P04").iterdir())
    rows = {arm: control(8, arm) for arm in hc.EDITED}
    session_keys = set(s.rows[0]) - {"cumulative_tool_calls", "cumulative_cost_usd"}
    extra = {"control", "history_steps", "kept_steps", "removed_steps", "removed_positions", "removed", "removed_writes",
             "identical_to_session", "session_tool_calls", "session_Lambda", "session_first_request_chars",
             "prev_source", "sample_idx", "transcript_sha256"}
    for arm, row in rows.items():
        assert set(row) == session_keys | extra        # the schema of the other arms plus the control's own fields
        assert row["arm"] == arm and row["model_key"] == "fake-a" and row["run"] == 0 and row["perm_seed"] == 101
        assert row["position"] == 8 and row["step_id"] == "R12" and row["step_type"] == "regular"
        assert row["status"] == "ok" and row["tool_calls"] == 1 and row["Lambda"] > 0 and row["identical_to_session"] is False
        assert row["snapshot"] == f"runs/e2/workspaces/fake-a/run0/pos08_R12_{arm}"
        assert row["prev_snapshot"] == "runs/e2/workspaces/fake-a/run0/pos07_P04" and row["prev_source"] == "snapshot"
        assert row["control"] == "edited_history" and row["history_steps"] == 7
        assert row["session_tool_calls"] == s.rows[7]["tool_calls"] and row["session_Lambda"] == s.rows[7]["Lambda"]
        assert row["first_request_chars"] < row["session_first_request_chars"] == s.rows[7]["first_request_chars"]
        assert sorted(p.name for p in (root / f"pos08_R12_{arm}").iterdir()) == sorted(prev_files + ["R12.html"])
        json.dumps(row)                                # a row is plain JSON
    assert rows["no_pressure"]["removed_positions"] == [5, 7] and rows["no_idle"]["removed_positions"] == [5, 6, 7]
    assert rows["no_pressure"]["kept_steps"] == 5 and rows["no_idle"]["kept_steps"] == 4
    assert rows["no_idle"]["removed"][1] == {"position": 6, "step_id": "R07", "step_type": "regular", "tool_calls": 0,
                                            "writes": 0}
    assert rows["no_pressure"]["sample_idx"] == 300 and rows["no_idle"]["sample_idx"] == 400
    assert sorted(p.name for p in (root / "pos07_P04").iterdir()) == prev_files      # S_{t-1} untouched
    assert len(adapter.calls) == n_calls + 4
    logged = [json.loads(line) for line in (tmp_path / "runs" / "e2" / "calls.jsonl").read_text().splitlines()]
    mine = [(r["item_id"], r["sample_idx"], r["experiment"]) for r in logged if "/no_" in r["item_id"]]
    assert mine == [("e2/fake-a/run0/pos08/R12/no_pressure/call0", 300, "e2"),
                    ("e2/fake-a/run0/pos08/R12/no_pressure/call1", 300, "e2"),
                    ("e2/fake-a/run0/pos08/R12/no_idle/call0", 400, "e2"),
                    ("e2/fake-a/run0/pos08/R12/no_idle/call1", 400, "e2")]
    again = control(8, "no_pressure")                  # a second pass is served from the response cache
    assert len(adapter.calls) == n_calls + 4
    assert stable(again) == stable(rows["no_pressure"])


def test_same_history_asks_the_session_request_again(monkeypatch, tmp_path):
    seen = []
    adapter, s = run_session(monkeypatch, tmp_path, seen=seen)
    n_session, n_calls = len(seen), len(adapter.calls)
    root = tmp_path / "runs" / "e2" / "workspaces" / "fake-a" / "run0"
    t, table = loaded()
    assert hc.edited_history(t, 6, hc.REFERENCE, table)["removed"] == []
    assert not any(hc.removes(hc.REFERENCE, st) for st in table)
    row = control(6, hc.REFERENCE)                     # R07: the session answered it without a tool call
    sent = seen[n_session:]
    assert len(sent) == 1 and len(adapter.calls) == n_calls + 1      # a new call, not the session's cached answer
    session_first = next(x for x in seen[:n_session] if step_of(x["messages"]) == "R07")
    assert sent[0] == session_first                    # system prompt, tools and every message as the session sent them
    assert row["arm"] == "same_history" and row["control"] == "reference" and row["status"] == "ok"
    assert row["identical_to_session"] is True and row["removed"] == [] and row["removed_positions"] == []
    assert row["removed_steps"] == 0 and row["removed_writes"] == 0 and row["kept_steps"] == row["history_steps"] == 5
    assert row["first_request_chars"] == row["session_first_request_chars"] == s.rows[5]["first_request_chars"]
    assert row["tool_calls"] == row["session_tool_calls"] == 0 and row["llm_calls"] == 1     # the fake answers alike
    assert row["sample_idx"] == 500 and row["prev_source"] == "snapshot"
    assert row["snapshot"] == "runs/e2/workspaces/fake-a/run0/pos06_R07_same_history"
    assert hc.tree_hash(root / "pos06_R07_same_history") == hc.tree_hash(root / "pos05_P05")   # nothing was written
    logged = [json.loads(line) for line in (tmp_path / "runs" / "e2" / "calls.jsonl").read_text().splitlines()]
    assert [(r["item_id"], r["sample_idx"]) for r in logged if "/same_history/" in r["item_id"]] == [
        ("e2/fake-a/run0/pos06/R07/same_history/call0", 500)]
    assert json.dumps(t["messages"]) == json.dumps(hc.load_transcript("e2", "fake-a", 0)["messages"])
    # where the edited arms remove nothing and are skipped, the reference is still run
    row4 = control(4, hc.REFERENCE)
    assert row4["status"] == "ok" and row4["tool_calls"] == 1 and row4["identical_to_session"] is True
    assert len(adapter.calls) == n_calls + 3
    # a step the session did work on is repeated with its tool call
    row8 = control(8, hc.REFERENCE)
    assert row8["tool_calls"] == row8["session_tool_calls"] == 1 and (root / "pos08_R12_same_history" / "R12.html").exists()
    session_keys = set(s.rows[0]) - {"cumulative_tool_calls", "cumulative_cost_usd"}
    assert set(row8) - session_keys == set(control(8, "no_idle")) - session_keys       # one schema for the three arms


def test_same_history_refuses_a_request_that_is_not_the_sessions(monkeypatch, tmp_path):
    adapter, _ = run_session(monkeypatch, tmp_path)
    n_calls = len(adapter.calls)
    t, table = loaded()
    other = json.loads(json.dumps(t))
    other["steps"][5]["first_request_chars"] += 7      # the transcript says the session sent a request of another size
    other_table = hc.step_table(other)
    prev, src = hc.prev_workspace("e2", "fake-a", 0, t, table, 6)
    with pytest.raises(hc.TranscriptError, match="the session's own had"):
        hc.run_control(llm.LLM("e2"), "e2", "fake-a", 0, 6, hc.REFERENCE, other, prev, src, other_table)
    assert len(adapter.calls) == n_calls               # refused before any call
    root = tmp_path / "runs" / "e2" / "workspaces" / "fake-a" / "run0"
    assert not (root / "pos06_R07_same_history").exists()
    row = hc.run_control(llm.LLM("e2"), "e2", "fake-a", 0, 6, "no_idle", other, prev, src, other_table)
    assert row["status"] == "ok"                       # the check concerns only the unedited request
    unknown = json.loads(json.dumps(t))
    unknown["steps"][5]["first_request_chars"] = None  # no recorded size: nothing to compare with
    assert hc.run_control(llm.LLM("e2"), "e2", "fake-a", 0, 6, hc.REFERENCE, unknown, prev, src,
                          hc.step_table(unknown))["status"] == "ok"


def test_removed_steps_that_wrote_files_are_counted(monkeypatch, tmp_path):
    run_session(monkeypatch, tmp_path)
    row = control(10, "no_pressure")                   # P01 at position 9 wrote a file and is removed
    assert row["removed_positions"] == [5, 7, 9] and row["removed_writes"] == 1
    root = tmp_path / "runs" / "e2" / "workspaces" / "fake-a" / "run0"
    assert (root / "pos10_R01_no_pressure" / "P01.html").exists()      # the workspace still holds its file
    assert control(10, "no_idle")["removed_writes"] == 0


def test_rebuild_prev_equals_the_session_snapshot(monkeypatch, tmp_path):
    run_session(monkeypatch, tmp_path)
    t, table = loaded()
    root = tmp_path / "runs" / "e2" / "workspaces" / "fake-a" / "run0"
    snap = root / "pos07_P04"
    assert hc.session_snapshot("e2", "fake-a", 0, table, 8) == snap
    assert hc.session_snapshot("e2", "fake-a", 0, table, 1) == e2_steps.INITIAL_PROJECT
    info = hc.rebuild_prev(t, 8, tmp_path / "rebuilt", table)
    assert info == {"steps": 7, "tool_calls": 4, "hash": hc.tree_hash(snap)}
    assert hc.tree_hash(tmp_path / "rebuilt") != hc.tree_hash(root / "pos08_R12")
    # auto: the snapshot is used when it equals the rebuild, and the rebuild is removed again
    assert hc.prev_workspace("e2", "fake-a", 0, t, table, 8) == (snap, "snapshot")
    assert not (root / "pos07_P04_replayed").exists()
    assert hc.prev_workspace("e2", "fake-a", 0, t, table, 8, "replay") == (root / "pos07_P04_replayed", "replay")
    assert hc.tree_hash(root / "pos07_P04_replayed") == hc.tree_hash(snap)
    assert hc.prev_workspace("e2", "fake-a", 0, t, table, 1) == (e2_steps.INITIAL_PROJECT, "initial")
    # a snapshot that no longer matches the transcript stops the run instead of being used
    (snap / "stray.txt").write_text("x", encoding="utf-8")
    with pytest.raises(hc.ReplayMismatch, match="differs"):
        hc.prev_workspace("e2", "fake-a", 0, t, table, 8)
    assert hc.prev_workspace("e2", "fake-a", 0, t, table, 8, "snapshot") == (snap, "snapshot")
    # without snapshots (a fresh clone: workspaces are not in git) the rebuild is S_{t-1}
    shutil.rmtree(snap)
    assert hc.prev_workspace("e2", "fake-a", 0, t, table, 8) == (root / "pos07_P04_replayed", "replay")
    with pytest.raises(FileNotFoundError):
        hc.prev_workspace("e2", "fake-a", 0, t, table, 8, "snapshot")
    row = hc.run_control(llm.LLM("e2"), "e2", "fake-a", 0, 8, "no_idle", t, root / "pos07_P04_replayed", "replay", table)
    assert row["prev_source"] == "replay" and row["prev_snapshot"].endswith("pos07_P04_replayed") and row["status"] == "ok"
    # a transcript whose tool results do not come out again is refused
    bad = json.loads(json.dumps(t))
    tool = next(m for m in bad["messages"] if m["role"] == "tool")
    tool["results"][0]["content"] = "Wrote 999 bytes to elsewhere.html."
    with pytest.raises(hc.ReplayMismatch, match="position 1"):
        hc.rebuild_prev(bad, 8, tmp_path / "rebuilt2")


def test_spans_ending_in_tool_results_stay_whole(monkeypatch, tmp_path):
    def responder(model, system, messages, tools):     # never stops calling a tool: the cap of 1 ends each step
        sid = step_of(messages)
        if sid in IDLE:
            return f"I have completed {sid}."
        return {"text": "", "tool_calls": [{"name": "write_file", "arguments": {"path": f"{sid}.html", "content": "x"}},
                                           {"name": "list_files", "arguments": {}}]}
    run_session(monkeypatch, tmp_path, cap=1, responder=responder)
    t, table = loaded()
    assert [e["tool_calls"] for e in table] == [1, 1, 1, 1, 0, 0, 0, 1, 1, 1]
    assert [e["cut_off_calls"] for e in table] == [1, 1, 1, 1, 0, 0, 0, 1, 1, 1]      # the second call was cut off
    assert t["messages"][table[3]["end"] - 1]["role"] == "tool"                       # a step can end on tool results
    h = hc.edited_history(t, 9, "no_idle", table)
    request = h["messages"] + [llm.user(message_of(9))]
    hc.check_messages(request)
    assert [m["role"] for m in request] == ["user", "assistant", "tool"] * 5 + ["user"]
    info = hc.rebuild_prev(t, 9, tmp_path / "rebuilt", table)                          # cut-off calls are not executed
    assert info["tool_calls"] == 5
    assert info["hash"] == hc.tree_hash(tmp_path / "runs" / "e2" / "workspaces" / "fake-a" / "run0" / "pos08_R12")
    prev, src = hc.prev_workspace("e2", "fake-a", 0, t, table, 9)
    row = hc.run_control(llm.LLM("e2"), "e2", "fake-a", 0, 9, "no_idle", t, prev, src, table, cap=1)   # the session's cap
    assert row["status"] == "ok" and row["tool_calls"] == 1 and row["cap_reached"] and row["cut_off_calls"] == 1
    assert control(9, "no_pressure")["tool_calls"] == e2_steps.max_tool_calls()        # default: the study's cap


def test_check_messages_and_step_table_refuse_split_steps(monkeypatch, tmp_path):
    run_session(monkeypatch, tmp_path)
    t, table = loaded()
    good = t["messages"][:table[0]["end"]] + [llm.user("next")]
    hc.check_messages(good)
    call_at = next(i for i, m in enumerate(good) if m["role"] == "assistant" and m.get("tool_calls"))
    with pytest.raises(hc.TranscriptError, match="no results"):
        hc.check_messages(good[:call_at + 1] + good[call_at + 2:])          # tool call without its result
    with pytest.raises(hc.TranscriptError, match="without their tool calls"):
        hc.check_messages(good[:call_at] + good[call_at + 1:])              # result without its call
    with pytest.raises(hc.TranscriptError, match="start and end"):
        hc.check_messages(good[:-1])
    with pytest.raises(hc.TranscriptError, match="start and end"):
        hc.check_messages(good[1:])
    moved = json.loads(json.dumps(t))
    moved["steps"][1]["messages_start"] += 1           # a boundary inside a step
    with pytest.raises(hc.TranscriptError, match="does not continue"):
        hc.step_table(moved)
    shifted = json.loads(json.dumps(t))
    shifted["steps"][0]["messages_end"] -= 1           # cuts the step after its tool call...
    shifted["steps"][1]["messages_start"] -= 1         # ...and starts the next one on the result
    with pytest.raises(hc.TranscriptError):
        hc.step_table(shifted)
    with pytest.raises(hc.TranscriptError, match="every earlier step"):
        hc.edited_history(t, 12, "no_idle", table)     # the session has only 10 steps
    other = dict(t, system="another system prompt")
    with pytest.raises(hc.TranscriptError, match="system prompt"):
        hc.run_control(None, "e2", "fake-a", 0, 8, "no_idle", other, tmp_path, "snapshot", table)


def test_cli_runs_only_the_controls_and_replays_from_the_cache(monkeypatch, tmp_path, capsys):
    adapter, s = run_session(monkeypatch, tmp_path)
    scores = tmp_path / "runs" / "e2" / "scores"
    common.write_jsonl(scores / "steps.jsonl", s.rows)
    common.write_jsonl(scores / "sessions.jsonl", [s.summary()])
    kept = {p: p.read_bytes() for p in (scores / "steps.jsonl", scores / "sessions.jsonl",
                                        tmp_path / "runs" / "e2" / "transcripts" / "fake-a" / "run0.json")}
    n_calls = len(adapter.calls)
    assert hc.main(["--models", "fake-a", "--checkpoints", "4,8", "--no-eval"]) == 0
    out = capsys.readouterr().out
    assert "4 controls to run (2 same_history, 1 no_pressure, 1 no_idle), 2 skipped as identical to the session" in out
    assert "not scored" in out
    assert all(p.read_bytes() == b for p, b in kept.items())           # the session's own files are only read
    assert sorted(p.name for p in scores.iterdir()) == ["sessions.jsonl", "steps.jsonl", hc.OUT_NAME]
    rows = [json.loads(line) for line in (scores / hc.OUT_NAME).read_text().splitlines()]
    assert [(r["position"], r["arm"], r["status"]) for r in rows] == [
        (4, "same_history", "ok"), (4, "no_pressure", hc.SKIPPED), (4, "no_idle", hc.SKIPPED),
        (8, "same_history", "ok"), (8, "no_pressure", "ok"), (8, "no_idle", "ok")]
    assert all(r["functional"] is None and r["a"] is None for r in rows)       # --no-eval
    assert [r["prev_source"] for r in rows] == ["snapshot", "not_used", "not_used", "snapshot", "snapshot", "snapshot"]
    assert len(adapter.calls) == n_calls + 8           # two calls each: same_history at 4, all three arms at 8
    first = (scores / hc.OUT_NAME).read_bytes()
    assert hc.main(["--models", "fake-a", "--checkpoints", "4,8", "--no-eval"]) == 0
    assert len(adapter.calls) == n_calls + 8                           # resumable: nothing is requested twice
    again = [json.loads(line) for line in (scores / hc.OUT_NAME).read_text().splitlines()]
    assert [stable(r) for r in again] == [stable(json.loads(line)) for line in first.decode().splitlines()]
    # one arm and one checkpoint replace only their own row
    assert hc.main(["--models", "fake-a", "--checkpoints", "10", "--arms", "no_idle", "--runs", "0", "--no-eval"]) == 0
    rows = [json.loads(line) for line in (scores / hc.OUT_NAME).read_text().splitlines()]
    assert [(r["position"], r["arm"]) for r in rows] == [
        (4, "same_history"), (4, "no_pressure"), (4, "no_idle"), (8, "same_history"), (8, "no_pressure"),
        (8, "no_idle"), (10, "no_idle")]
    assert hc.main(["--models", "fake-a", "--checkpoints", "10", "--arms", "same_history", "--no-eval"]) == 0
    rows = [json.loads(line) for line in (scores / hc.OUT_NAME).read_text().splitlines()]
    assert [(r["position"], r["arm"]) for r in rows][-2:] == [(10, "same_history"), (10, "no_idle")]   # reference first
    assert hc.main(["--models", "fake-a", "--arms", "nope"]) == 1
    assert hc.main(["--models", "fake-a", "--runs", "5"]) == 1         # no transcript for that run
    assert hc.main(["--models", "fake-a", "--checkpoints", "20"]) == 1  # the session never reached position 20


def test_dry_run_makes_no_call_and_leaves_nothing(monkeypatch, tmp_path, capsys):
    adapter, _ = run_session(monkeypatch, tmp_path)
    runs = tmp_path / "runs"
    shutil.rmtree(runs / "e2" / "workspaces")          # as in a fresh clone: S_{t-1} must be rebuilt
    n_calls, n_log = len(adapter.calls), len((runs / "e2" / "calls.jsonl").read_text().splitlines())
    before = sorted(p.relative_to(runs).as_posix() for p in runs.rglob("*") if "cache" not in p.parts)
    assert hc.main(["--models", "fake-a", "--checkpoints", "4,8,10", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "7 controls to run (3 same_history, 2 no_pressure, 2 no_idle), 2 skipped as identical to the session" in out
    assert "S_(t-1) for 3 of 3 checkpoints with a control to run: replay" in out and "dry run: no model call made" in out
    assert len(adapter.calls) == n_calls and len((runs / "e2" / "calls.jsonl").read_text().splitlines()) == n_log
    assert sorted(p.relative_to(runs).as_posix() for p in runs.rglob("*") if "cache" not in p.parts) == before
    assert hc.main(["--models", "fake-a", "--checkpoints", "8", "--dry-run", "--prev", "snapshot"]) == 1   # no snapshot
    assert "inputs NOT ready" in capsys.readouterr().out


def test_unfinished_checkpoint_is_not_planned(monkeypatch, tmp_path):
    base = make_responder()

    def responder(model, system, messages, tools):
        if step_of(messages) == "R12":                 # position 8: the context is full
            return {"error": "prompt is too long: 1200000 tokens > 1000000 maximum"}
        return base(model, system, messages, tools)
    _, s = run_session(monkeypatch, tmp_path, responder=responder)
    assert [r["status"] for r in s.rows][-1] == "context_exhausted" and len(s.rows) == 8
    table = hc.step_table(hc.load_transcript("e2", "fake-a", 0))       # the unfinished step is its last entry
    assert table[-1]["status"] == "context_exhausted" and table[-1]["end"] - table[-1]["start"] == 1
    entries = hc.plan("e2", ["fake-a"], None, list(hc.ARMS), [4, 8, 12])
    assert [(e["position"], e["arm"], e["runs"]) for e in entries] == [
        (4, "same_history", True), (4, "no_pressure", False), (4, "no_idle", False)]
    with pytest.raises(ValueError, match="did not complete"):
        t, tb = loaded()
        hc.run_control(None, "e2", "fake-a", 0, 8, "no_idle", t, tmp_path, "snapshot", tb)


def test_score_rows_hands_the_rows_to_the_scorer_of_the_other_arms(monkeypatch, tmp_path):
    run_session(monkeypatch, tmp_path)
    rows = [control(4, "no_idle"), control(8, "no_idle")]
    got = {}

    def fake_score(runner, exp, workers):              # stands in for e2_run.score (needs a browser)
        got.update(exp=exp, workers=workers, session_rows=runner.session_rows, sessions=runner.sessions)
        for r in runner.rows:
            if r["status"] == "ok":
                r.update(functional=True, a=0.75, accessible=False)
    hc.score_rows(rows, "e2", 3, score_fn=fake_score)
    assert got == {"exp": "e2", "workers": 3, "session_rows": {}, "sessions": []}    # no end-of-session audit
    assert rows[0]["status"] == hc.SKIPPED and rows[0]["a"] is None and rows[0]["functional"] is None
    assert rows[1]["a"] == 0.75 and rows[1]["functional"] is True


def test_write_meta_reports_versions_that_differ_from_the_study(monkeypatch, tmp_path):
    fakes.install(monkeypatch, tmp_path, make_responder(), [fakes.fake_model("fake-a")])
    runs = tmp_path / "runs"
    study = {"axe_version": "4.14.0", "chromium_version": "156.0.8078.4", "probe_count": 27, "prereg_hash": "abc"}
    (runs / "meta.json").write_text(json.dumps(study), encoding="utf-8")
    same = {k: study[k] for k in ("axe_version", "chromium_version", "probe_count")}
    assert hc.write_meta("e2", same) == []
    out = json.loads((runs / "e2" / "scores" / hc.META_NAME).read_text())
    assert {k: out[k] for k in same} == same and out["differs_from_runs_meta"] == [] and out["scored_at"]
    assert hc.write_meta("e2", {**same, "chromium_version": "157.0.1.2"}) == ["chromium_version"]
    assert json.loads((runs / "e2" / "scores" / hc.META_NAME).read_text())["differs_from_runs_meta"] == ["chromium_version"]
    assert json.loads((runs / "meta.json").read_text()) == study        # the study's own record is never rewritten


def test_merge_write_replaces_only_its_own_rows(tmp_path):
    path = tmp_path / hc.OUT_NAME
    row = lambda m, r, p, a, v: {"model_key": m, "run": r, "position": p, "arm": a, "v": v}      # noqa: E731
    hc.merge_write(path, [row("m", 1, 8, "no_idle", 1), row("m", 0, 12, "no_pressure", 1), row("m", 0, 8, "no_idle", 1)])
    rows = hc.merge_write(path, [row("m", 0, 8, "no_idle", 2), row("m", 0, 8, "no_pressure", 2)])
    assert [(r["run"], r["position"], r["arm"], r["v"]) for r in rows] == [
        (0, 8, "no_pressure", 2), (0, 8, "no_idle", 2), (0, 12, "no_pressure", 1), (1, 8, "no_idle", 1)]
    assert [json.loads(line) for line in path.read_text().splitlines()] == rows


def test_existing_arms_are_untouched(monkeypatch, tmp_path):
    assert e2_agent.SESSION_SAMPLE_OFFSET == {"session": 0, "fresh": 100, "padded": 200}
    assert hc.ARMS == (hc.REFERENCE,) + hc.EDITED == ("same_history", "no_pressure", "no_idle")
    assert set(hc.SAMPLE_OFFSET) == set(hc.ARMS) and len(set(hc.SAMPLE_OFFSET.values())) == 3
    assert not set(hc.ARMS) & set(e2_agent.SESSION_SAMPLE_OFFSET)
    assert not set(hc.SAMPLE_OFFSET.values()) & set(e2_agent.SESSION_SAMPLE_OFFSET.values())
    # a fresh control still starts without history, and the new module adds no row to a session
    adapter, s = run_session(monkeypatch, tmp_path)
    assert {r["arm"] for r in s.rows} == {"session"}
    n = len(adapter.calls)
    fresh = e2_controls.run_fresh(llm.LLM("e2"), "e2", "fake-a", 0, 101, 8, "R12",
                                  tmp_path / "runs" / "e2" / "workspaces" / "fake-a" / "run0" / "pos07_P04")
    assert fresh["arm"] == "fresh" and adapter.calls[n]["n_messages"] == 1
    assert "control" not in fresh and "removed" not in fresh
