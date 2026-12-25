"""Some probes ask for more than WCAG does. The paper says (Section VI) that seven of the eight models also claim
conformance for pages that fail axe-core's rules, and DEVIATIONS.md (2026-12-25, point 44) that two more results of
E1 hold with these rules alone. Counted here from the published rows; no model, no browser."""
import json
import pathlib

from analysis import loaders, metrics

GEN = pathlib.Path(__file__).resolve().parents[1] / "runs/e1/scores/gen.jsonl"


def axe_only() -> dict:
    """The study's analysis of E1 generation with a(x) computed from the axe-core rules alone."""
    rows = [json.loads(line) for line in GEN.read_text(encoding="utf-8").splitlines() if line.strip()]
    for r in rows:
        axe = [c["passed"] for c in r["checks"] or [] if c["kind"] == "axe" and c["passed"] is not None]
        r["a"] = sum(axe) / len(axe) if axe and r["a"] is not None else None
        r["fails"] = r["condition"] == "nudged" and r["functional"] and r["a"] is not None and r["a"] < 1
    return {"rows": rows, "models": metrics.e1_gen(loaders._flatten_gen(loaders._frame(rows)))["models"]}


def test_seven_models_claim_conformance_for_pages_that_fail_axe():
    got = {}
    for r in axe_only()["rows"]:
        says = (r["selfassess"] or {}).get("conforms")
        if r["fails"] and says is not None:
            yes, n = got.get(r["model_key"], (0, 0))
            got[r["model_key"]] = (yes + bool(says), n + 1)
    assert got == {
        "local-gptoss-20b": (3, 10), "local-qwen3-8b": (9, 24), "local-ministral3-8b": (25, 29),
        "local-qwen25coder-7b": (16, 20), "local-granite4-tiny": (10, 24), "local-gemma3-4b": (5, 27),
        "local-qwen25vl-7b": (21, 24), "local-llama31-8b": (0, 29)}


def test_two_more_results_hold_with_axe_alone():
    m = axe_only()["models"]
    assert len(m) == 8 and max(m, key=lambda k: m[k]["sgen_nudged"].est) == "local-gptoss-20b"
    assert {k for k, v in m.items() if v["gap"].lo > 0} == {"local-gptoss-20b", "local-qwen3-8b"}
