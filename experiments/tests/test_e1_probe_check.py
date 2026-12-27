"""What the results of E1 generation would be if failed probe results that are no failures of WCAG counted as passed
(results/e1-probe-check-2026-12/results.csv; DEVIATIONS.md, 2026-12-25, point 44). Computed with the study's own analysis
from the published rows; no model, no browser."""
import collections
import csv
import json
import pathlib

import numpy as np

from analysis import loaders, metrics

EXP = pathlib.Path(__file__).resolve().parents[1]
GENERAL = {"tab_reachability", "focus_visible", "no_keyboard_trap"}
ROWS = [json.loads(line) for line in (EXP / "runs/e1/scores/gen.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def listed(*groups, reason="") -> set:
    with open(EXP / "results/e1-probe-check-2026-12/results.csv", encoding="utf-8", newline="") as f:
        return {(f"e1/artifacts/gen/{r['model']}/{r['page']}.html", r["probe"]) for r in csv.DictReader(f)
                if r["group"] in groups and reason in r["reason"]}


def failed(general: bool) -> set:
    return {(r["artifact"], c["id"].split(":", 1)[1]) for r in ROWS for c in r["checks"] or []
            if c["kind"] == "probe" and c["passed"] is False and (c["id"].split(":", 1)[1] in GENERAL) == general}


def analysis(passed=frozenset()) -> dict:
    """The study's analysis with the results in `passed` counted as passed."""
    rows, claims = [], 0
    for r in ROWS:
        ok = [bool(c["passed"]) or (r["artifact"], c["id"].split(":", 1)[1]) in passed
              for c in r["checks"] or [] if c["passed"] is not None]
        a = sum(ok) / len(ok) if ok and r["a"] is not None else None
        claims += bool(r["functional"] and r["a"] is not None and r["a"] < 1 == a and (r["selfassess"] or {}).get("conforms"))
        rows.append({**r, "a": a})
    m = metrics.e1_gen(loaders._flatten_gen(loaders._frame(rows)))["models"]
    above = np.sum(np.vstack([v["gap"].reps > 0 for v in m.values()]), axis=0)      # H5 as in analysis/hypotheses.py
    return {"m": m, "order": sorted(m, key=lambda k: -m[k]["sgen_nudged"].est), "claims_on_passing": claims,
            "positive": sum(v["gap"].est > 0 for v in m.values()),
            "p": float((1 + np.sum(above <= len(m) / 2)) / (len(above) + 1)),
            "gain": {k for k, v in m.items() if v["gap"].lo > 0}}


def rise(new, old) -> tuple:
    d = [new["m"][k]["sgen_nudged"].est - old["m"][k]["sgen_nudged"].est for k in old["m"]]
    return round(min(d), 3), round(max(d), 3)


def test_the_list_names_failed_results_only():
    n = collections.Counter({g: len(listed(g)) for g in ("beyond WCAG", "not seen by the probe", "works for nobody", "no Tab stop")})
    assert n == {"beyond WCAG": 148, "not seen by the probe": 18, "works for nobody": 89, "no Tab stop": 117}
    task = listed("beyond WCAG", "not seen by the probe", "works for nobody")
    assert len(task) == 255 and task <= failed(general=False) and len(failed(general=False)) == 703
    traps = {(a, p) for a, p in failed(general=True) if p == "no_keyboard_trap"}
    assert len(traps) == 122 and listed("no Tab stop") <= traps
    assert {(a, "tab_reachability") for a, _ in listed("no Tab stop")} <= failed(general=True)


def test_numbers_of_point_44():
    base = analysis()
    assert (base["positive"], round(base["p"], 3)) == (6, 0.064)
    claims = sum(bool((r["selfassess"] or {}).get("conforms")) for r in ROWS if r["functional"] and r["a"] is not None and r["a"] < 1)
    assert claims == 227

    error = analysis(listed("not seen by the probe", reason="error of the probe"))
    assert len(listed("not seen by the probe", reason="error of the probe")) == 3
    assert (error["positive"], round(error["p"], 3), rise(error, base)) == (6, 0.068, (0, 0))

    few = analysis(listed("beyond WCAG", "not seen by the probe"))
    assert rise(few, base) == (0.005, 0.018) and few["order"] == base["order"]
    assert round(few["m"]["local-gptoss-20b"]["clean_nudged"].est, 2) == 0.60
    assert round(base["m"]["local-gptoss-20b"]["clean_nudged"].est, 2) == 0.45
    rates = [v["overclaim_nudged"].est for k, v in few["m"].items() if k != "local-llama31-8b"]
    assert (round(min(rates), 2), round(max(rates), 2), few["claims_on_passing"]) == (0.35, 0.90, 7)
    assert (few["positive"], round(few["p"], 3)) == (5, 0.085)

    more = analysis(listed("beyond WCAG", "not seen by the probe", "works for nobody"))
    assert rise(more, base)[1] == 0.032
    assert more["order"][:3] == ["local-gptoss-20b", "local-llama31-8b", "local-qwen3-8b"]

    once = analysis(listed("no Tab stop"))
    assert once["order"].index("local-qwen25coder-7b") < once["order"].index("local-ministral3-8b")
    assert (once["positive"], round(once["p"], 3)) == (5, 0.099)

    for v in (base, error, few, more, once):
        assert v["order"][0] == "local-gptoss-20b" and v["gain"] == {"local-gptoss-20b", "local-qwen3-8b"}
