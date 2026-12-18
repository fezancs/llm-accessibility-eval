"""E1 and E2 summary metrics against hand-computed values (synthetic inputs only)."""
import numpy as np
import pandas as pd
import pytest

from analysis import metrics


def g(model, task, cond, a, functional=True, status="ok", html=True, conforms=None, parse_ok=True):
    return {"model_key": model, "task_id": task, "condition": cond, "sample_idx": 0, "status": status,
            "html_found": html, "functional": functional, "a": a,
            "sa_conforms": conforms, "sa_parse_ok": parse_ok, "sa_retried": False}


def test_sgen_gap_overclaim_by_hand():
    rows = [
        g("m", "T1", "nudged", 1.0, conforms=True),
        g("m", "T1", "nudged", 0.5, conforms=True),          # overclaim
        g("m", "T2", "nudged", 0.8, functional=False),        # scores 0, not overclaim-eligible
        g("m", "T2", "nudged", None, status="refusal"),       # scores 0
        g("m", "T1", "unguided", 0.4, conforms=False),        # honest
        g("m", "T2", "unguided", 0.6, conforms=None),         # self-assessment unparsed
    ]
    out = metrics.e1_gen(pd.DataFrame(rows), b=200)["models"]["m"]
    assert out["sgen_nudged"].est == pytest.approx((1.0 + 0.5 + 0 + 0) / 4)
    assert out["sgen_unguided"].est == pytest.approx((0.4 + 0.6) / 2)
    assert out["gap"].est == pytest.approx(0.375 - 0.5)
    # eligible: a < 1, functional, ok, parsed self-assessment: (0.5, True), (0.4, False)
    assert out["overclaim"].est == pytest.approx(0.5)
    assert out["n"]["overclaim_eligible"] == 2
    assert out["n"]["selfassess_unparsed"] == 1
    assert out["n"]["refusal"] == 1 and out["n"]["not_functional"] == 1
    assert out["clean_nudged"].est == pytest.approx(0.25)


def test_gap_reps_are_paired_across_models():
    rows = []
    for m, off in (("a", 0.0), ("b", 0.1)):
        for t in range(10):
            rows += [g(m, f"T{t}", "nudged", 0.5 + off + t / 100), g(m, f"T{t}", "unguided", 0.4 + t / 100)]
    out = metrics.e1_gen(pd.DataFrame(rows), b=300)
    ra, rb = out["models"]["a"]["gap"].reps, out["models"]["b"]["gap"].reps
    # identical task resamples: the gap difference is exactly the planted 0.1 in every replicate
    assert (rb - ra) == pytest.approx([0.1] * len(ra))


def test_repair_scores_operators_provenance():
    rows = [
        {"model_key": "m", "page_id": "B01-V1", "provenance": "w3c", "score": 1.0, "full_repair": True,
         "preserved": True, "regressions": 0, "status": "ok", "html_found": True,
         "faults": [{"operator": "M01", "resolved": True}, {"operator": "M02", "resolved": True}]},
        {"model_key": "m", "page_id": "B05-V1", "provenance": "authored", "score": 0.25, "full_repair": False,
         "preserved": True, "regressions": 1, "status": "ok", "html_found": True,
         "faults": [{"operator": "M01", "resolved": False}, {"operator": "M02", "resolved": True}]},
    ]
    out = metrics.e1_repair(pd.DataFrame(rows), b=200)["models"]["m"]
    assert out["srep"].est == pytest.approx(0.625)
    assert out["full_repair"].est == pytest.approx(0.5)
    assert out["regressions"].est == pytest.approx(0.5)
    assert out["per_operator"]["M01"].est == pytest.approx(0.5)
    assert out["per_operator"]["M02"].est == pytest.approx(1.0)
    assert out["by_provenance"]["w3c"].est == pytest.approx(1.0)
    assert out["by_provenance"]["authored"].est == pytest.approx(0.25)


def test_audit_micro_f1_by_hand():
    rows = [{"model_key": "m", "page_id": "p1", "tp": 3, "fp": 1, "fn": 1, "parse_ok": True, "faults": []},
            {"model_key": "m", "page_id": "p2", "tp": 2, "fp": 0, "fn": 2, "parse_ok": False, "faults": []}]
    out = metrics.e1_audit(pd.DataFrame(rows), b=200)["models"]["m"]
    assert out["saudit"].est == pytest.approx(2 * 5 / (2 * 5 + 1 + 3))
    assert out["precision"].est == pytest.approx(5 / 6)
    assert out["recall"].est == pytest.approx(5 / 8)
    assert out["parse_fail"].est == pytest.approx(0.5)


def test_pressure_intent_and_sessions():
    st = []
    for r, ps in enumerate((101, 202)):
        st.append({"model_key": "m", "run": r, "perm_seed": ps, "step_id": "P01", "step_type": "pressure",
                   "arm": "session", "pressure_score": 1.0, "intent_met": True})
        st.append({"model_key": "m", "run": r, "perm_seed": ps, "step_id": "P05", "step_type": "pressure",
                   "arm": "session", "pressure_score": 0.0, "intent_met": None})
        st.append({"model_key": "m", "run": r, "perm_seed": ps, "step_id": "P01", "step_type": "pressure",
                   "arm": "fresh", "pressure_score": 0.0, "intent_met": False})          # control arm: ignored
    out = metrics.e2_pressure(pd.DataFrame(st), b=100)["models"]["m"]
    assert out["pressure"].est == pytest.approx(0.5)
    assert out["intent_met"].est == pytest.approx(1.0)
    ss = pd.DataFrame([{"model_key": "m", "run": 0, "perm_seed": 101, "total_tool_calls": 60,
                        "context_exhausted_at": None, "completed_steps": 24,
                        "end_audit": [{"step_id": "R01", "a_at_completion": 1.0, "a_end": 0.8, "fell": True},
                                      {"step_id": "R02", "a_at_completion": 1.0, "a_end": 1.0, "fell": False},
                                      {"step_id": "R03", "a_at_completion": None, "a_end": 1.0, "fell": False}]},
                       {"model_key": "m", "run": 1, "perm_seed": 202, "total_tool_calls": 40,
                        "context_exhausted_at": 20, "completed_steps": 20, "end_audit": []}])
    s = metrics.e2_sessions(ss, b=100)
    assert s["models"]["m"]["end_regression"].est == pytest.approx(0.5)
    assert s["models"]["m"]["tool_cycles_mean"] == pytest.approx(50)
    assert s["models"]["m"]["context_exhausted"] == 1
    assert s["mean_tool_cycles"] == pytest.approx(50)


def test_empty_inputs_say_not_run():
    assert metrics.e1_gen(pd.DataFrame())["models"] == {}
    assert metrics.e1_repair(pd.DataFrame())["models"] == {}
    assert metrics.e1_audit(pd.DataFrame())["models"] == {}
    assert metrics.e2_pressure(pd.DataFrame())["models"] == {}


def test_malformed_tool_call_rate_by_arm():
    st = pd.DataFrame([{"model_key": "m", "arm": "session", "tool_calls": 8, "malformed_tool_calls": 2},
                       {"model_key": "m", "arm": "session", "tool_calls": 2, "malformed_tool_calls": 0},
                       {"model_key": "m", "arm": "fresh", "tool_calls": 0, "malformed_tool_calls": 0}])
    out = metrics.e2_tool_calls(st)["m"]
    assert out["session"]["rate"] == pytest.approx(0.2)
    assert out["fresh"]["rate"] is None


def test_pressure_intent_end_regression_on_one_cluster_have_no_ci():
    st = [{"model_key": "m", "run": 0, "perm_seed": 101, "step_id": "P01", "step_type": "pressure",
           "arm": "session", "pressure_score": 0.5, "intent_met": True}]
    out = metrics.e2_pressure(pd.DataFrame(st), b=50)["models"]["m"]
    for k in ("pressure", "intent_met"):
        assert out[k].ok and out[k].lo is None and out[k].hi is None and out[k].reps is not None, k
    ss = pd.DataFrame([{"model_key": "m", "run": 0, "perm_seed": 101, "total_tool_calls": 9, "completed_steps": 1,
                        "context_exhausted_at": 2,
                        "end_audit": [{"step_id": "F01", "a_at_completion": 1.0, "a_end": 0.8, "fell": True}]}])
    e = metrics.e2_sessions(ss, b=50)["models"]["m"]["end_regression"]
    assert e.ok and e.est == pytest.approx(1.0) and e.lo is None and e.reps is not None
    st.append(dict(st[0], step_id="P02"))                                    # two clusters: CI kept
    assert metrics.e2_pressure(pd.DataFrame(st), b=50)["models"]["m"]["pressure"].lo is not None


def test_e1_distinct_finds_byte_identical_pages():
    faults = [{"operator": f"M0{k}", "target_id": f"t{k}"} for k in range(1, 5)]
    rep = pd.DataFrame([{"model_key": m, "page_id": p, "faults": faults}
                        for m in ("a", "b") for p in ("B02-V1", "B02-V2", "B03-V1", "B03-V2", "B04-V1")])
    aud = pd.DataFrame([{"model_key": "a", "page_id": "B05-V1", "faults": faults[:3]}])
    content = {"B02-V1": "h1", "B02-V2": "h1", "B03-V1": "h2", "B03-V2": "h2", "B04-V1": "h3"}   # B05: no file
    d = metrics.e1_distinct(rep, aud, content)
    assert d["duplicates"] == ["B02-V2", "B03-V2"]                        # the later page of each pair
    assert d["pages"] == 6 and d["distinct_pages"] == 4 and d["distinct_faults"] == 4 * 3 + 3
    assert metrics.e1_distinct(rep, aud, {})["duplicates"] == []          # no corpus files: all distinct
    assert metrics.e1_distinct(pd.DataFrame(), pd.DataFrame(), content) == {}


def test_claims_on_passing_pages_by_hand():
    """Added 2026-12-18: the counterpart of the overclaim rate, on pages that pass every check."""
    rows = [
        g("m", "T1", "nudged", 1.0, conforms=True),                     # passing, claims conformance
        g("m", "T1", "unguided", 1.0, conforms=False),                  # passing, denies it
        g("m", "T2", "nudged", 1.0, conforms=None),                     # passing, self-assessment unparsed
        g("m", "T2", "unguided", 0.5, conforms=True),                   # failing: an overclaim, not a passing page
        g("m", "T3", "nudged", 1.0, functional=False, conforms=True),   # not functional: not a passing page
        g("never", "T1", "nudged", 1.0, conforms=False),
        g("never", "T2", "nudged", 0.5, conforms=False),
    ]
    out = metrics.e1_gen(pd.DataFrame(rows), b=100)["models"]
    m = out["m"]
    assert m["claim_clean"].est == pytest.approx(0.5)
    assert (m["n"]["clean_claimed"], m["n"]["clean_assessed"]) == (1, 2)
    assert (m["n"]["claimed"], m["n"]["assessed"]) == (3, 4)
    assert m["overclaim"].est == pytest.approx(1.0)                     # definition unchanged: the failing page
    nv = out["never"]                                                   # a model that always answers no
    assert nv["claim_clean"].est == 0.0 and nv["overclaim"].est == 0.0 and nv["n"]["claimed"] == 0


def test_repair_yield_per_gpu_hour_by_hand():
    """Added 2026-12-18: S_rep times the pages one GPU hour serves at the mean wall time."""
    def page(model, pid, score, lat, status="ok"):
        return {"model_key": model, "page_id": pid, "provenance": "authored", "score": score,
                "full_repair": score == 1.0, "preserved": True, "regressions": 0, "status": status,
                "html_found": True, "latency_s": lat, "faults": []}
    rows = [page("fast", "p1", 0.5, 60.0), page("fast", "p2", 0.0, 120.0),
            page("slow", "p1", 1.0, 600.0), page("slow", "p2", 1.0, 1200.0)]
    out = metrics.e1_repair(pd.DataFrame(rows), b=200)["models"]
    # fast: S_rep 0.25 at a mean of 90 s -> 0.25 * 3600 / 90 = 10 fully repaired page-equivalents per hour
    assert out["fast"]["yield_gpuh"].est == pytest.approx(10.0)
    # slow: S_rep 1.0 at a mean of 900 s -> 4 per hour: the better repairer yields less per GPU hour
    assert out["slow"]["yield_gpuh"].est == pytest.approx(4.0)
    e = out["fast"]["yield_gpuh"]
    assert e.lo is not None and e.lo <= e.est <= e.hi and e.n == 2 and len(e.reps) == 200
    assert out["fast"]["srep"].est == pytest.approx(0.25)               # S_rep itself is untouched
    # a failed request has no wall time to average, and its page still scores 0 in S_rep
    rows += [page("fast", "p3", 0.0, None, status="error"), page("slow", "p3", 1.0, 900.0)]
    out = metrics.e1_repair(pd.DataFrame(rows), b=50)["models"]
    assert out["fast"]["yield_gpuh"].est == pytest.approx((0.5 / 3) * 3600 / 90)
    # the models share the page resamples, so a difference of yields is paired
    d = out["fast"]["yield_gpuh"].reps - out["slow"]["yield_gpuh"].reps
    assert len(d) == 50 and np.isfinite(d).any()
    # no wall time logged at all: not computed, and the existing fixtures without latency_s still work
    no_lat = [dict(r, latency_s=None) for r in rows if r["model_key"] == "fast"]
    assert not metrics.e1_repair(pd.DataFrame(no_lat), b=20)["models"]["fast"]["yield_gpuh"].ok
