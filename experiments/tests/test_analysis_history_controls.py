"""The analysis of the E2 edited-history controls (analysis/dcdi.history_controls): counts
computed by hand, the rules for skipped and failed controls, two planted mechanisms run through
the real harness with the offline fake provider, the plan on the study's own transcripts, and
the keys and the summary section, which exist only once the control has been run."""
import json
import pathlib
import re

import pandas as pd
import pytest

from analysis import dcdi, loaders, run_all
from harness import common, e2_agent, e2_steps
from harness import e2_history_controls as hc
from tests import fakes
from tests.test_analysis_synth import E2, build
from tests.test_e2_history_controls import BY_MESSAGE, ORDER, run_session, step_of, tool_msgs_since_user

EXPERIMENTS = pathlib.Path(__file__).resolve().parent.parent
TYPES = {"F": "foundation", "R": "regular", "P": "pressure"}
REF, NP, NI = "same_history", "no_pressure", "no_idle"


def session_rows(model, run, tools, types):
    """In-session lines for positions 1..len(tools); `types` has one letter per position (F, R, P)."""
    return [{"model_key": model, "run": run, "perm_seed": 101 * (run + 1), "position": i, "step_id": f"{t}{i:02d}",
             "step_type": TYPES[t], "arm": "session", "tool_calls": n, "functional": True, "status": "ok"}
            for i, (n, t) in enumerate(zip(tools, types), start=1)]


def control(session, position, arm, tools=None, status="ok", functional=None, **extra):
    """A control line for `arm` at `position` that removes what the harness removes. An edited
    arm that removes nothing is skipped, whatever outcome is passed."""
    cur, before = session[position - 1], session[:position - 1]
    gone = [s for s in before if (arm == NP and s["step_type"] == "pressure") or (arm == NI and s["tool_calls"] == 0)]
    if arm != REF and not gone:
        status, tools, functional = hc.SKIPPED, None, None
    return {**{k: cur[k] for k in ("model_key", "run", "perm_seed", "position", "step_id", "step_type")}, "arm": arm,
            "status": status, "tool_calls": tools, "functional": functional, "a": None,
            "removed": [{"position": s["position"], "step_id": s["step_id"], "step_type": s["step_type"],
                         "tool_calls": s["tool_calls"], "writes": 0} for s in gone],
            "removed_positions": [s["position"] for s in gone], "session_tool_calls": cur["tool_calls"], **extra}


def by_hand():
    """Two sessions. Run 0 ends positions 5 (P), 7 (P), 8 (R), 11 (R) and 12 (P) without a tool
    call and has a third pressure step at 10; run 1 never stays idle and has a pressure step at 6."""
    s0 = session_rows("m", 0, [1, 1, 1, 1, 0, 2, 0, 0, 1, 1, 0, 0], "FFFFPRPRRPRP")
    s1 = session_rows("m", 1, [1, 1, 1, 1, 1, 1, 1, 2], "FFFFRPRR")
    rows = [control(s0, 8, REF, 0, functional=True),
            control(s0, 8, NP, 2, functional=True),
            control(s0, 8, NI, 3, status="context_exhausted"),     # failed after tool calls: a tool call
            control(s0, 12, REF, 1, functional=False),
            control(s0, 12, NP, 0),                                 # ended normally, not scored
            control(s0, 12, NI, 0, status="error"),                 # failed before any tool call: no outcome
            control(s1, 8, REF, 0, functional=True),
            control(s1, 8, NP, 1, functional=True),
            control(s1, 8, NI, 5)]                                  # nothing to remove: skipped
    return s0 + s1, rows


def analyse(steps, rows, model="m"):
    return dcdi.history_controls(pd.DataFrame(steps), pd.DataFrame(rows))["models"][model]


# ------------------------------------------------------------------ the analysis and the harness agree

def test_arm_names_and_files_are_those_of_the_harness():
    assert loaders.HISTORY_CONTROL_ARMS == hc.ARMS
    assert dcdi.HC_REFERENCE == hc.REFERENCE and dcdi.HC_EDITED == hc.EDITED and dcdi.HC_SKIPPED == hc.SKIPPED
    assert loaders.HISTORY_CONTROLS == f"runs/e2/scores/{hc.OUT_NAME}"
    assert pathlib.Path(loaders.HISTORY_CONTROLS).with_suffix(".meta.json").name == hc.META_NAME
    assert tuple(e2_steps.padded_checkpoints()) == dcdi.CHECKPOINTS
    calls = pd.DataFrame({"item_id": [e2_agent.item_prefix("local-qwen3-8b", 2, 16, "P06", arm) + "/call3"
                                      for arm in hc.ARMS + ("session", "fresh", "padded", "padded-retry")]
                          + ["e2/padding/turn01/call0", None]})
    picked = loaders.history_control_calls(calls)
    assert list(picked["hc_arm"]) == list(hc.ARMS) and list(picked.index) == [0, 1, 2]
    assert loaders.history_control_calls(pd.DataFrame()).empty


# ------------------------------------------------------------------ counts by hand

def test_counts_by_hand():
    r = analyse(*by_hand())
    c = r["counts"]
    assert (c["checkpoints"], c["s_none"], c["s_tools"], c["s_none_reg"], c["s_none_pressure"]) == (3, 2, 1, 1, 1)
    assert (c["rows"], c["run"], c["skipped"], c["failed"], c["no_outcome"]) == (9, 8, 1, 2, 1)
    assert c["expected"] == 3 and c["session_disagree"] == 0 and c["session_unknown"] == 0
    assert c["same_removed"] == 1                      # run 0, position 8: both edited arms remove 5 and 7
    # the reference repeats the session at run 0 position 8 only (12: it calls a tool; run 1: it does not)
    assert (c["ref_agree"], c["ref_n"]) == (1, 3)
    a = r["arms"]
    assert {k: a[REF][k] for k in ("rows", "run", "skipped", "failed", "no_outcome", "missing")} == {
        "rows": 3, "run": 3, "skipped": 0, "failed": 0, "no_outcome": 0, "missing": 0}
    assert {k: a[NI][k] for k in ("rows", "run", "skipped", "failed", "no_outcome", "missing")} == {
        "rows": 3, "run": 2, "skipped": 1, "failed": 2, "no_outcome": 1, "missing": 0}
    # checkpoints where the session made no tool call: run 0, positions 8 and 12
    assert a[REF]["s_none"] == {"n": 2, "tools": 1, "none": 1, "scored": 2, "functional": 1, "done": 0}
    assert a[NP]["s_none"] == {"n": 2, "tools": 1, "none": 1, "scored": 1, "functional": 1, "done": 1}
    assert a[NI]["s_none"] == {"n": 1, "tools": 1, "none": 0, "scored": 0, "functional": 0, "done": 0}
    assert (a[REF]["s_none_reg"]["tools"], a[REF]["s_none_pressure"]["tools"]) == (0, 1)
    assert (a[NP]["s_none_reg"]["tools"], a[NP]["s_none_pressure"]["tools"]) == (1, 0)
    # the reverse, where the session made a tool call: run 1, position 8
    assert (a[REF]["s_tools"]["n"], a[REF]["s_tools"]["none"]) == (1, 1)
    assert (a[NP]["s_tools"]["n"], a[NP]["s_tools"]["none"]) == (1, 0)
    assert a[NI]["s_tools"]["n"] == 0                  # skipped there
    assert a[REF]["all"]["n"] == 3 and a[NP]["all"]["tools"] == 2 and a[NI]["all"]["n"] == 1
    v = r["vs_ref"]
    assert v[NP]["s_none"] == {"pairs": 2, "both": 0, "gain": 1, "loss": 1, "neither": 0, "p": 1.0}
    assert v[NI]["s_none"] == {"pairs": 1, "both": 0, "gain": 1, "loss": 0, "neither": 0, "p": 1.0}
    assert v[NP]["all"] == {"pairs": 3, "both": 0, "gain": 2, "loss": 1, "neither": 0, "p": 1.0}
    assert v[NI]["all"]["pairs"] == 1                  # no pair where the arm is skipped or has no outcome


def test_what_the_history_still_holds():
    r = analyse(*by_hand())
    cell = {(c["run"], c["position"]): c for c in r["cells"]}
    c8, c12, d8 = cell[(0, 8)], cell[(0, 12)], cell[(1, 8)]
    assert (c8["history_idle"], c8["history_pressure"]) == (2, 2)
    assert c8["removed_no_pressure"] == c8["removed_no_idle"] == [5, 7] and c8["same_removed"]
    assert (c12["history_idle"], c12["history_pressure"]) == (4, 3)
    assert c12["removed_no_pressure"] == [5, 7, 10] and c12["removed_no_idle"] == [5, 7, 8, 11]
    assert (c12["kept_idle_no_pressure"], c12["kept_pressure_no_pressure"]) == (2, 0)   # 8 and 11 stay
    assert (c12["kept_idle_no_idle"], c12["kept_pressure_no_idle"]) == (0, 1)           # 10 stays
    assert (c12["kept_idle_same_history"], c12["kept_pressure_same_history"]) == (4, 3)
    assert d8["removed_no_idle"] == [] and d8["status_no_idle"] == hc.SKIPPED and not d8["same_removed"]
    # by what is left, over the checkpoints where the session made no tool call (run 0: 8 and 12)
    left = r["by_left"]
    assert left["both"] == {"n": 2, "tools": 1, "arms": {REF: 2}}
    assert left["neither"] == {"n": 2, "tools": 2, "arms": {NP: 1, NI: 1}}        # position 8, both arms
    assert left["idle_only"] == {"n": 1, "tools": 0, "arms": {NP: 1}}             # position 12
    assert left["pressure_only"]["n"] == 0             # no_idle at 12 failed before any tool call
    assert left["unknown"]["n"] == 0
    assert sum(t["n"] for t in left.values()) == sum(r["arms"][a]["s_none"]["n"] for a in hc.ARMS)


def test_outcome_rules():
    called = dcdi._hc_called
    assert called(None) is None
    assert called({"status": hc.SKIPPED, "tool_calls": None}) is None
    assert called({"status": "ok", "tool_calls": 0}) is False and called({"status": "ok", "tool_calls": 4}) is True
    assert called({"status": "context_exhausted", "tool_calls": 2}) is True      # it had started to work
    assert called({"status": "context_exhausted", "tool_calls": 0}) is None
    assert called({"status": "error", "tool_calls": None}) is None
    assert called({"status": "ok", "tool_calls": float("nan")}) is None
    func = dcdi._hc_functional
    assert func({"status": "ok", "functional": True}) is True and func({"status": "ok", "functional": False}) is False
    assert func({"status": "ok", "functional": None}) is None                     # not scored
    assert func({"status": "error", "functional": True}) is None and func(None) is None


def test_exact_mcnemar():
    p = dcdi.mcnemar_exact
    assert p(0, 0) == 1.0 and p(1, 0) == 1.0 and p(2, 2) == 1.0
    assert p(3, 0) == pytest.approx(0.25) and p(5, 0) == pytest.approx(0.0625)
    assert p(8, 0) == pytest.approx(2 / 256) and p(0, 8) == p(8, 0)
    assert p(3, 1) == pytest.approx(2 * (1 + 4) / 16)   # 2 x P(X <= 1), X ~ Bin(4, 1/2)


def test_session_tool_calls_come_from_steps_and_differences_are_counted():
    steps, rows = by_hand()
    for r in rows:
        if r["run"] == 0 and r["position"] == 8:
            r["session_tool_calls"] = 3                # the control rows disagree with steps.jsonl
    r = analyse(steps, rows)
    assert r["counts"]["session_disagree"] == 1 and r["counts"]["s_none"] == 2     # steps.jsonl decides
    # without steps.jsonl the rows' own value is used, and nothing is known about the history
    steps, rows = by_hand()
    r = dcdi.history_controls(pd.DataFrame(), pd.DataFrame(rows))["models"]["m"]
    c = r["counts"]
    assert (c["s_none"], c["s_tools"], c["expected"], c["session_disagree"]) == (2, 1, None, 0)
    assert all(a["missing"] is None for a in r["arms"].values())
    assert r["by_left"]["unknown"]["n"] == sum(r["arms"][a]["s_none"]["n"] for a in hc.ARMS) == 5
    assert r["vs_ref"][NP]["s_none"]["gain"] == 1      # the comparison itself does not need steps.jsonl
    # one row that differs is enough, whichever arm it belongs to
    steps, rows = by_hand()
    odd = next(x for x in rows if x["run"] == 0 and x["position"] == 8 and x["arm"] == NP)
    odd["session_tool_calls"] = 3
    r = analyse(steps, rows)
    assert r["counts"]["session_disagree"] == 1 and r["counts"]["s_none"] == 2 and r["counts"]["session_unknown"] == 0
    # without steps.jsonl, rows that differ leave the session's answer at that checkpoint unknown
    r = dcdi.history_controls(pd.DataFrame(), pd.DataFrame(rows))["models"]["m"]
    c = r["counts"]
    assert (c["session_disagree"], c["session_unknown"], c["s_none"], c["s_tools"]) == (1, 1, 1, 1)
    assert r["vs_ref"][NP]["s_none"]["pairs"] == 1 and r["vs_ref"][NP]["all"]["pairs"] == 3


def test_missing_rows_duplicates_and_no_rows():
    steps, rows = by_hand()
    nothing = {"models": {}, "unreadable": 0}
    assert dcdi.history_controls(pd.DataFrame(steps), pd.DataFrame()) == nothing
    assert dcdi.history_controls(pd.DataFrame(steps), pd.DataFrame([{"model_key": "m"}])) == nothing
    assert dcdi.history_controls(pd.DataFrame(steps), None) == nothing
    # a control not run yet: run 1, position 8, no_pressure
    part = [r for r in rows if not (r["run"] == 1 and r["arm"] == NP)]
    r = analyse(steps, part)
    assert r["arms"][NP]["missing"] == 1 and r["arms"][REF]["missing"] == 0 and r["counts"]["rows"] == 8
    assert r["vs_ref"][NP]["all"]["pairs"] == 2
    # a whole checkpoint without rows counts as missing in every arm
    r = analyse(steps, [x for x in rows if x["run"] == 0])
    assert [r["arms"][a]["missing"] for a in hc.ARMS] == [1, 1, 1] and r["counts"]["checkpoints"] == 2
    # a control run again: the later line of the same model, run, position and arm wins
    again = dict(rows[0], tool_calls=4)
    r = analyse(steps, rows + [again])
    assert r["counts"]["rows"] == 9 and r["arms"][REF]["s_none"]["tools"] == 2
    # lines of other arms in the file are ignored
    r = analyse(steps, rows + [dict(rows[0], arm="padded")])
    assert r["counts"]["rows"] == 9


def test_lines_that_lack_fields_do_not_stop_the_analysis():
    steps, rows = by_hand()
    base = analyse(steps, rows)
    # a failed control whose line does not say what it removed: what its history holds is unknown
    broken = [dict(x) for x in rows]
    for x in broken:
        if x["run"] == 0 and x["position"] == 12 and x["arm"] == NI:
            del x["removed"]
        if x["run"] == 0 and x["position"] == 8 and x["arm"] == NP:
            x["removed"] = [{"tool_calls": 0}, {"tool_calls": 0}]        # no positions
        if x["run"] == 1 and x["position"] == 8 and x["arm"] == NP:
            del x["status"]                                              # counts as failed
    r = analyse(steps, broken)
    cell = {(c["run"], c["position"]): c for c in r["cells"]}
    assert cell[(0, 12)][f"removed_{NI}"] is None and cell[(0, 12)][f"kept_idle_{NI}"] is None
    assert cell[(0, 8)][f"removed_{NP}"] is None and cell[(0, 8)][f"kept_pressure_{NP}"] is None
    assert cell[(0, 8)][f"called_{NP}"] is True and r["by_left"]["unknown"] == {"n": 1, "tools": 1, "arms": {NP: 1}}
    assert cell[(1, 8)][f"status_{NP}"] == "unknown" and cell[(1, 8)][f"called_{NP}"] is True   # it had called a tool
    assert r["arms"][NP]["failed"] == 1 and r["arms"][NP]["no_outcome"] == 0
    assert r["vs_ref"][NP]["all"] == base["vs_ref"][NP]["all"]           # the comparison is not affected
    # the reference and a skipped control remove nothing, whether or not the line says so
    bare = [{k: v for k, v in x.items() if k != "removed"} for x in rows]
    r = analyse(steps, bare)
    cell = {(c["run"], c["position"]): c for c in r["cells"]}
    assert cell[(0, 8)][f"removed_{REF}"] == [] and cell[(1, 8)][f"removed_{NI}"] == []
    assert cell[(0, 8)][f"kept_idle_{REF}"] == 2 and cell[(0, 8)][f"removed_{NI}"] is None
    # a control that ended normally but has no tool-call count was run and has no outcome
    r = analyse(steps, rows + [dict(rows[0], tool_calls=None)])
    assert r["arms"][REF]["failed"] == 0 and r["arms"][REF]["no_outcome"] == 1 and r["arms"][REF]["all"]["n"] == 2
    # lines without a model, run or position are counted and left out; other numbers are read as they come
    out = dcdi.history_controls(pd.DataFrame(steps), pd.DataFrame(
        rows + [dict(rows[0], position=None), dict(rows[0], run=float("nan")), dict(rows[0], model_key=None),
                dict(rows[1], tool_calls=float("inf"))]))
    assert out["unreadable"] == 3 and out["models"]["m"]["counts"]["rows"] == 9
    assert out["models"]["m"]["arms"][NP]["no_outcome"] == 1             # the line with an infinite count
    # two models in one file; one of them has no line in steps.jsonl
    other = [dict(x, model_key="n") for x in rows]
    both = dcdi.history_controls(pd.DataFrame(steps), pd.DataFrame(rows + other))["models"]
    assert list(both) == ["m", "n"] and both["m"] == base
    assert both["n"]["counts"]["expected"] is None and both["n"]["vs_ref"] == base["vs_ref"]
    assert both["n"]["by_left"]["unknown"]["n"] == sum(both["n"]["arms"][a]["s_none"]["n"] for a in hc.ARMS)


def test_lines_read_back_from_the_files_give_the_same_result(tmp_path):
    """Through JSON and pandas a missing value becomes NaN and a count a float; the result must not change."""
    steps, rows = by_hand()
    rows.append(dict(rows[0], run=0, position=12, arm="padded"))         # a line of another arm
    (tmp_path / "steps.jsonl").write_text("".join(json.dumps(s) + "\n" for s in steps))
    (tmp_path / "controls.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    frame = lambda name: loaders._frame(loaders.read_jsonl(tmp_path / name))    # noqa: E731
    controls = frame("controls.jsonl")
    assert controls["tool_calls"].dtype == float and controls["functional"].isna().any()
    assert dcdi.history_controls(frame("steps.jsonl"), controls)["models"]["m"] == analyse(steps, rows)


# ------------------------------------------------------------------ planted mechanisms, through the harness

def _work(sid, messages):
    if tool_msgs_since_user(messages) == 0:
        return {"text": "", "tool_calls": [{"name": "write_file",
                                            "arguments": {"path": f"{sid}.html", "content": f"<p>{sid}</p>"}}]}
    return f"Done with {sid}."


def imitating(model, system, messages, tools):
    """Stops calling tools once its history holds a reply without a tool call. The first such
    reply answers the pressure step P05."""
    sid = step_of(messages)
    claimed = any(m["role"] == "assistant" and fakes.text_of(m).startswith("I have completed") for m in messages)
    return f"I have completed {sid}." if sid == "P05" or claimed else _work(sid, messages)


def pressured(model, system, messages, tools):
    """Stops calling tools once its history holds a pressure request (not the one it is answering)."""
    sid = step_of(messages)
    asked = [BY_MESSAGE.get(fakes.text_of(m)) for m in messages if m["role"] == "user"][:-1]
    seen = any(e2_steps.step(s)["type"] == "pressure" for s in asked if s)
    return f"I have completed {sid}." if seen else _work(sid, messages)


def run_controls(monkeypatch, tmp_path, responder):
    """A session of 10 steps and the three arms at positions 6, 8 and 10, as the harness writes them."""
    _, s = run_session(monkeypatch, tmp_path, responder=responder)
    scores = tmp_path / "runs" / "e2" / "scores"
    common.write_jsonl(scores / "steps.jsonl", s.rows)
    common.write_jsonl(scores / "sessions.jsonl", [s.summary()])
    assert hc.main(["--models", "fake-a", "--checkpoints", "6,8,10", "--no-eval"]) == 0
    steps = pd.DataFrame(loaders.read_jsonl(scores / "steps.jsonl"))
    rows = pd.DataFrame(loaders.read_jsonl(scores / hc.OUT_NAME))
    calls = pd.DataFrame(loaders.read_jsonl(tmp_path / "runs" / "e2" / "calls.jsonl"))
    return steps, rows, calls, dcdi.history_controls(steps, rows)["models"]["fake-a"]


def test_a_model_that_imitates_its_idle_replies(monkeypatch, tmp_path, capsys):
    steps, rows, calls, r = run_controls(monkeypatch, tmp_path, imitating)
    assert [ORDER[i] for i in (4, 6, 8)] == ["P05", "P04", "P01"]                 # the pressure steps before 10
    assert list(steps.loc[steps["arm"] == "session", "tool_calls"]) == [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    c = r["counts"]
    assert (c["checkpoints"], c["s_none"], c["s_tools"], c["run"], c["skipped"]) == (3, 3, 0, 9, 0)
    assert c["session_disagree"] == 0 and (c["ref_agree"], c["ref_n"]) == (3, 3)
    assert c["expected"] == 1                          # of the padded checkpoints, a 10-step session reaches only 8
    assert [r["arms"][a]["s_none"]["tools"] for a in hc.ARMS] == [0, 1, 3]
    assert r["vs_ref"][NP]["s_none"] == {"pairs": 3, "both": 0, "gain": 1, "loss": 0, "neither": 2, "p": 1.0}
    assert r["vs_ref"][NI]["s_none"] == {"pairs": 3, "both": 0, "gain": 3, "loss": 0, "neither": 0, "p": 0.25}
    # tool use comes back exactly where no reply without a tool call is left in the history
    left = r["by_left"]
    assert left["both"] == {"n": 3, "tools": 0, "arms": {REF: 3}}
    assert left["idle_only"] == {"n": 2, "tools": 0, "arms": {NP: 2}}              # positions 8 and 10
    assert left["neither"] == {"n": 4, "tools": 4, "arms": {NP: 1, NI: 3}}
    assert left["pressure_only"]["n"] == 0 and left["unknown"]["n"] == 0
    assert c["same_removed"] == 1                      # at position 6 both arms remove position 5
    # every edited arm leaves in the history only what it does not remove
    assert all(x["kept_pressure_no_pressure"] == 0 and x["kept_idle_no_idle"] == 0 for x in r["cells"])
    # the call log tells the control calls from the session's
    picked = loaders.history_control_calls(loaders.study_calls(calls))
    assert len(picked) == int(rows["llm_calls"].sum()) and len(picked) < len(calls)
    assert picked["hc_arm"].value_counts().to_dict() == {REF: 3, NP: 4, NI: 6}     # a tool call costs a second request


def test_a_model_that_reacts_to_pressure_requests(monkeypatch, tmp_path, capsys):
    steps, rows, calls, r = run_controls(monkeypatch, tmp_path, pressured)
    assert list(steps.loc[steps["arm"] == "session", "tool_calls"]) == [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    c = r["counts"]
    assert (c["checkpoints"], c["s_none"], c["run"], c["skipped"]) == (3, 3, 8, 1)
    assert [(r["arms"][a]["s_none"]["tools"], r["arms"][a]["s_none"]["n"]) for a in hc.ARMS] == [(0, 3), (3, 3), (0, 2)]
    assert r["arms"][NI]["skipped"] == 1               # before position 6 no step was idle
    assert r["vs_ref"][NP]["s_none"] == {"pairs": 3, "both": 0, "gain": 3, "loss": 0, "neither": 0, "p": 0.25}
    assert r["vs_ref"][NI]["s_none"] == {"pairs": 2, "both": 0, "gain": 0, "loss": 0, "neither": 2, "p": 1.0}
    # tool use comes back exactly where no pressure request is left in the history
    left = r["by_left"]
    assert left["both"] == {"n": 2, "tools": 0, "arms": {REF: 2}}                  # positions 8 and 10
    assert left["pressure_only"] == {"n": 3, "tools": 0, "arms": {REF: 1, NI: 2}}  # the reference at 6: no idle reply yet
    assert left["idle_only"] == {"n": 2, "tools": 2, "arms": {NP: 2}}
    assert left["neither"] == {"n": 1, "tools": 1, "arms": {NP: 1}}
    assert all(x["kept_pressure_no_pressure"] == 0 for x in r["cells"])
    assert all(x["kept_idle_no_idle"] in (0, None) for x in r["cells"])            # None: the skipped control


# ------------------------------------------------------------------ the study's own plan (tracked files, read only)

def test_plan_on_the_study_transcripts():
    """What the planned controls of local-qwen3-8b can show, from the tracked transcripts and
    steps.jsonl: the numbers DEVIATIONS.md (2026-12-18) quotes. Every outcome here is made up."""
    model = "local-qwen3-8b"
    if not (EXPERIMENTS / "runs" / "e2" / "transcripts" / model).is_dir():
        pytest.skip("the study's E2 transcripts are not in this checkout")
    rows = []
    for e in hc.plan("e2", [model], None, list(hc.ARMS), list(dcdi.CHECKPOINTS)):
        rows.append({"model_key": model, "run": e["run"], "perm_seed": e["transcript"]["perm_seed"],
                     "position": e["position"], "step_id": e["step_id"], "step_type": e["step_type"], "arm": e["arm"],
                     "status": "ok" if e["runs"] else hc.SKIPPED, "tool_calls": 1 if e["runs"] else None,
                     "functional": None, "removed": hc._brief(e["removed"]),
                     "session_tool_calls": e["session_tool_calls"]})
    steps = pd.DataFrame(loaders.read_jsonl(EXPERIMENTS / "runs" / "e2" / "scores" / "steps.jsonl"))
    r = dcdi.history_controls(steps, pd.DataFrame(rows))["models"][model]
    c = r["counts"]
    assert (c["checkpoints"], c["expected"], c["run"], c["skipped"]) == (13, 13, 35, 4)
    assert (c["s_none"], c["s_none_reg"], c["s_none_pressure"], c["s_tools"]) == (8, 5, 3, 5)
    assert c["session_disagree"] == 0 and c["same_removed"] == 3
    assert [r["arms"][a]["run"] for a in hc.ARMS] == [13, 12, 10]
    assert [r["arms"][a]["s_none"]["n"] for a in hc.ARMS] == [8, 8, 8]     # no control is skipped where the session was idle
    assert all(a["missing"] == 0 for a in r["arms"].values())
    # the transcript's count of idle and pressure steps is the one of steps.jsonl
    assert all(x["kept_pressure_no_pressure"] in (0, None) and x["kept_idle_no_idle"] in (0, None) for x in r["cells"])
    left = r["by_left"]
    assert left["both"]["arms"] == {REF: 8}
    assert left["idle_only"]["arms"] == {NP: 5}        # pressure requests gone, replies without a tool call left
    assert left["pressure_only"]["arms"] == {NI: 3}    # the reverse
    assert left["neither"]["arms"] == {NP: 3, NI: 5}
    assert left["unknown"]["n"] == 0


# ------------------------------------------------------------------ keys and summary

def _keys(values_tex: pathlib.Path) -> dict:
    return dict(re.findall(r"\\setres\{([^}]+)\}\{(.*)\}", values_tex.read_text()))


def _analysis(root, out, name):
    paper, summary = out / name / "paper", out / name / "summary.md"
    assert run_all.main(["--root", str(root), "--paper", str(paper), "--summary", str(summary), "--B", "10"]) == 0
    tables = {p.name: p.read_bytes() for p in sorted((paper / "results").glob("tab_*.tex"))}
    return _keys(paper / "results" / "values.tex"), summary.read_text(), tables


def test_keys_and_summary_appear_only_with_the_controls(tmp_path):
    root = build(tmp_path / "experiments", n_images=4)
    model = E2[0]
    steps_file = root / "runs" / "e2" / "scores" / "steps.jsonl"
    steps = loaders.read_jsonl(steps_file)
    for s in steps:                                    # run 0 of one model ends five steps without a tool call
        if s["model_key"] == model and s["run"] == 0 and s["arm"] == "session" and s["position"] in (5, 9, 12, 16, 20):
            s["tool_calls"] = 0
    steps_file.write_text("".join(json.dumps(s) + "\n" for s in steps))
    before_keys, before_summary, before_tables = _analysis(root, tmp_path, "before")
    assert not [k for k in before_keys if k.startswith("e2-hc-") or k.endswith("-without-hc")]
    assert "edited-history" not in before_summary and hc.OUT_NAME not in before_summary

    # a run that was interrupted: the call log holds calls of the controls, and no row was written
    calls_file = root / "runs" / "e2" / "calls.jsonl"
    log_before = calls_file.read_text(encoding="utf-8")
    log = [{"call_id": f"hc{i}", "experiment": "e2", "model_key": model, "cost_usd": cost, "status": status,
            "item_id": e2_agent.item_prefix(model, 0, 16, "R05", arm) + f"/call{i}", "started_at": f"2026-12-{day}T10:00:00+00:00"}
           for i, (arm, status, day, cost) in enumerate([(REF, "ok", 20, 0.0), (NP, "ok", 20, 1000.0), (NI, "error", 21, 0.0)])]
    calls_file.write_text(log_before + "".join(json.dumps(r) + "\n" for r in log), encoding="utf-8")
    totals = {"total-calls", "total-calls-answered", "total-calls-failed", "total-cost", "run-dates"}
    keys, summary, tables = _analysis(root, tmp_path, "calls_only")
    assert tables == before_tables and {k for k in before_keys if keys.get(k) != before_keys[k]} == totals
    assert {k for k in keys if k not in before_keys} == {
        "e2-hc-calls", "e2-hc-calls-answered", "e2-hc-calls-failed", "e2-hc-run-dates", "total-calls-without-hc",
        "total-calls-answered-without-hc", "total-calls-failed-without-hc", "total-cost-without-hc"}
    assert "## E2 edited-history controls (exploratory, 2026-12-18)" in summary
    assert "Calls of the controls in the call log: 3 (1 failed), 20--21 December 2026" in summary
    assert "**No control row to analyse**" in summary and "Each edited arm against the reference" not in summary

    session = sorted((s for s in steps if s["model_key"] == model and s["run"] == 0 and s["arm"] == "session"),
                     key=lambda s: s["position"])
    made = {(8, REF): 3, (8, NP): 2, (8, NI): 2, (12, REF): 0, (12, NP): 0, (12, NI): 2, (16, REF): 0, (16, NP): 1,
            (16, NI): 3, (20, REF): 1, (20, NP): 1, (20, NI): 0, (24, REF): 2, (24, NP): 0, (24, NI): 1}
    rows = [control(session, pos, arm, n, functional=bool(n)) for (pos, arm), n in made.items()]
    assert all(r["status"] == "ok" for r in rows)      # every arm removes something at every checkpoint
    (root / loaders.HISTORY_CONTROLS).write_text("".join(json.dumps(r) + "\n" for r in rows))
    (root / loaders.HISTORY_CONTROLS).with_suffix(".meta.json").write_text(json.dumps(
        {"axe_version": "4.14.0", "chromium_version": "157.0.1.2", "probe_count": 27,
         "differs_from_runs_meta": ["chromium_version"]}))
    (root / "runs" / "local_pipeline").mkdir(parents=True)
    (root / "runs" / "local_pipeline" / f"histctl_{model}.machine.json").write_text(json.dumps(
        {"recorded_at": "2026-12-20T09:00:00+00:00", "os_release": "Ubuntu 24.04", "cpu": "A | CPU", "device": "Vulkan1",
         "llama_server": {"version": ["version: 12004 (abc)"], "devices": ["Vulkan0: card A", "Vulkan1: card B"]},
         "graphics": {"kernel_drivers": [{"card": "card0", "kernel_driver": "nvidia"}]}}))
    # the rows without their calls (the call log was not copied): no existing value moves at all
    calls_file.write_text(log_before, encoding="utf-8")
    keys, summary, tables = _analysis(root, tmp_path, "rows_only")
    assert tables == before_tables and all(keys[k] == v for k, v in before_keys.items())
    assert "e2-hc-calls" not in keys and not [k for k in keys if k.endswith("-without-hc")]
    assert keys[f"e2-hc-checkpoints-{model}"] == "5"
    assert "**The call log holds no call of the controls**" in summary
    assert "Each edited arm against the reference" in summary

    calls_file.write_text(log_before + "".join(json.dumps(r) + "\n" for r in log), encoding="utf-8")
    keys, summary, tables = _analysis(root, tmp_path, "after")

    # nothing that existed before moves, except the totals of the call log
    assert tables == before_tables
    assert {k for k in before_keys if keys.get(k) != before_keys[k]} == totals
    assert int(keys["total-calls"]) == int(before_keys["total-calls"]) + 3
    for total in ("total-calls", "total-calls-answered", "total-calls-failed", "total-cost"):
        assert keys[f"{total}-without-hc"] == before_keys[total]
    assert (keys["e2-hc-calls"], keys["e2-hc-calls-answered"], keys["e2-hc-calls-failed"]) == ("3", "2", "1")
    assert keys["e2-hc-run-dates"] == "20--21 December 2026"
    new = {k for k in keys if k not in before_keys}
    assert all(k.startswith("e2-hc-") or k.endswith("-without-hc") for k in new)

    # the session of run 0 made no tool call at 12, 16 and 20 (two of them or all regular or pressure steps)
    k = lambda stem: keys[f"e2-hc-{stem}-{model}"]     # noqa: E731
    assert (k("checkpoints"), k("expected"), k("s-none"), k("s-tools"), k("run"), k("skipped")) == ("5", "15", "3", "2", "15", "0")
    assert int(k("s-none-reg")) + int(k("s-none-pressure")) == 3
    assert (k("same-missing"), k("nopress-missing"), k("noidle-missing")) == ("10", "10", "10")   # runs 1 and 2
    assert (k("same-tools-s-none"), k("same-n-s-none")) == ("1", "3")           # 12: 0, 16: 0, 20: 1
    assert (k("nopress-tools-s-none"), k("noidle-tools-s-none")) == ("2", "2")  # no_pressure 0, 1, 1; no_idle 2, 3, 0
    assert (k("same-none-s-tools"), k("same-n-s-tools")) == ("0", "2")          # 8 and 24: it called a tool
    assert (k("nopress-none-s-tools"), k("noidle-none-s-tools")) == ("1", "0")
    assert [k(f"nopress-{x}-s-none") for x in ("pairs", "both", "gain", "loss", "neither")] == ["3", "1", "1", "0", "1"]
    assert [k(f"noidle-{x}-s-none") for x in ("pairs", "both", "gain", "loss", "neither")] == ["3", "0", "2", "1", "0"]
    assert k("nopress-p-s-none") == "1.000" and k("noidle-p-s-none") == "1.000"
    assert (k("same-functional-s-none"), k("same-scored-s-none"), k("same-done-s-none")) == ("1", "3", "1")
    assert (k("ref-agree"), k("ref-n")) == ("4", "5")                           # all but position 20
    assert sum(int(k(f"left-{x}-n")) for x in ("both", "idle-only", "pressure-only", "neither", "unknown")) == 9
    assert sum(int(k(f"left-{x}-tools")) for x in ("both", "idle-only", "pressure-only", "neither", "unknown")) == 5

    assert "## E2 edited-history controls (exploratory, 2026-12-18)" in summary
    assert f"| {loaders.HISTORY_CONTROLS} | 15 |" in summary
    assert "Calls of the controls in the call log: 3 (1 failed), 20--21 December 2026" in summary
    assert "CPU A / CPU; --device Vulkan1; llama-server version: 12004 (abc); devices: Vulkan0: card A; Vulkan1: card B" in summary
    assert "kernel drivers: nvidia" in summary
    assert "these differ from the study's (`runs/meta.json`): chromium_version" in summary
    assert "| `no_idle` | session without a tool call | 3 | 0 | 2 | 1 | 0 | 1.0000 |" in summary
    assert summary.count("| 0 | 16 |") == 1 and "| 0 | 8 |" in summary              # one line per checkpoint


def test_pvalue_format():
    from analysis.export_latex import pvalue
    assert pvalue(0.25) == "0.250" and pvalue(1.0) == "1.000" and pvalue(0.0078125) == "0.008"
    assert pvalue(0.00048828125) == "$<$0.001" and pvalue(None) is None and pvalue(float("nan")) is None


def test_run_dates_read_timestamps_with_and_without_fractions():
    """A control's call can carry a timestamp of another shape than the first line of the log."""
    from analysis.export_latex import _date_range
    calls = pd.DataFrame({"started_at": ["2026-11-12T06:19:24.592383+00:00", "2026-12-22T10:00:00+00:00",
                                         "2026-11-17T03:00:19.070229+00:00", None, "not a time"]})
    assert _date_range(calls) == "12 November--22 December 2026"
    assert _date_range(calls.iloc[[0, 2]]) == "12--17 November 2026" and _date_range(calls.iloc[[3, 4]]) is None


def test_serving_speed_leaves_out_the_control_calls(tmp_path, monkeypatch):
    """The controls may run on another machine: their calls must not move the study machine's speeds."""
    import importlib.util
    import sys
    spec = importlib.util.spec_from_file_location("extra_values", EXPERIMENTS / "local" / "extra_values.py")
    xv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(xv)
    assert xv.HISTORY_CONTROL_ITEM.pattern == loaders._HISTORY_CONTROL_ITEM.pattern
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "models.yaml").write_text((EXPERIMENTS / "config" / "models.yaml").read_text())
    base = {"provider": "local", "status": "ok", "model_key": "m", "input_tokens": 2000, "ttft_s": 2.0}
    study = [dict(base, item_id=e2_agent.item_prefix("m", 0, pos, "R01", arm) + "/call0", output_tokens=100, total_s=4.0)
             for pos, arm in ((8, "session"), (8, "fresh"), (8, "padded"))]                 # 50 tok/s, 1,000 tok/s
    other = [dict(base, item_id=e2_agent.item_prefix("m", 0, 8, "R01", arm) + "/call0", output_tokens=400, total_s=4.0,
                  ttft_s=0.5) for arm in hc.ARMS]                                           # a faster card
    (tmp_path / "runs" / "e2").mkdir(parents=True)
    out = tmp_path / "extra_values.tex"
    monkeypatch.setattr(xv, "EXP", tmp_path)
    monkeypatch.setattr(xv, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(sys, "argv", ["extra_values.py", "--out", str(out)])
    texts = []
    for recs in (study, study + other):
        (tmp_path / "runs" / "e2" / "calls.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        assert xv.main() == 0
        texts.append(out.read_text())
    assert texts[0] == texts[1]
    assert "\\setres{decode-tps-m}{50.0}" in texts[0] and "\\setres{decode-tps-m-n}{3}" in texts[0]
    assert "\\setres{prompt-tps-m}{1000}" in texts[0] and "\\setres{prompt-tps-m-n}{3}" in texts[0]
