"""Run the whole analysis from the logs (CLAUDE.md Phase 4).

    .venv/bin/python -m analysis.run_all                 # from experiments/
    .venv/bin/python -m analysis.run_all --B 200         # quick look (paper numbers use B = 2000)

Writes paper/results/{values.tex, tab_*_body.tex}, paper/figures/fig_*.pdf and
analysis/summary.md. If no E1, E2 or E3 record file exists at all, the paper outputs are
left untouched (the planned-model placeholders stay) and only the summary is written.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

from . import ccs, cmbpe_bt, cpds, dcdi, export_latex, figures, hypotheses, metrics
from .bootstrap import B_DEFAULT, SEED, Est
from .loaders import HISTORY_CONTROLS, Paths, display, history_control_calls, is_open, load, study_calls

RECORD_FILES = ["runs/e1/scores/gen.jsonl", "runs/e1/scores/repair.jsonl", "runs/e1/scores/audit.jsonl",
                "runs/e2/scores/steps.jsonl", "runs/e3/judgments/pointwise.jsonl",
                "runs/e3/judgments/known_pairs.jsonl", "runs/e3/judgments/gen_pairs.jsonl", "runs/e3/generated.jsonl"]


def compute(inputs, b: int = B_DEFAULT, seed: int = SEED) -> dict:
    res = {"B": b, "seed": seed}
    res["gen"] = metrics.e1_gen(inputs.gen, b, seed)
    res["rep"] = metrics.e1_repair(inputs.repair, b, seed)
    res["aud"] = metrics.e1_audit(inputs.audit, b, seed)
    # Sensitivity: E1-Repair/Audit without the byte-identical duplicate pages (DEVIATIONS.md
    # 2026-11-14); the main estimates above keep all pages.
    res["e1_distinct"] = metrics.e1_distinct(inputs.repair, inputs.audit, inputs.variant_hashes)
    dup = res["e1_distinct"].get("duplicates", [])
    res["rep_dedup"] = metrics.e1_repair(inputs.repair[~inputs.repair["page_id"].isin(dup)], b, seed) \
        if not inputs.repair.empty else {"models": {}}
    res["aud_dedup"] = metrics.e1_audit(inputs.audit[~inputs.audit["page_id"].isin(dup)], b, seed) \
        if not inputs.audit.empty else {"models": {}}
    pairs = dcdi.paired(inputs.steps)
    res["dcdi"] = dcdi.dcdi(pairs, b, seed)
    res["decomp"] = dcdi.decomposition(pairs, b, seed)
    res["beta"] = dcdi.drift_rate(pairs)
    res["drops"] = dcdi.drops(pairs)
    res["curves"] = dcdi.curves(pairs, b, seed)
    res["activity"] = dcdi.activity(inputs.steps)
    res["activity_runs"] = dcdi.activity_by_run(inputs.steps)
    # exploratory, added after the reviews (DEVIATIONS.md 2026-12-18)
    res["dcdi_fail"] = dcdi.dcdi_failures(pairs, b, seed)
    res["completion"] = dcdi.completion(inputs.steps, b, seed)
    # edited-history controls (DEVIATIONS.md 2026-12-18): empty until the control has been run
    res["histctl"] = dcdi.history_controls(inputs.steps, inputs.history_controls)
    res["press"] = metrics.e2_pressure(inputs.steps, b, seed)
    res["sess"] = metrics.e2_sessions(inputs.sessions, b, seed)
    res["toolcalls"] = metrics.e2_tool_calls(inputs.steps)
    res["e3"] = cmbpe_bt.analyse(inputs, b, seed)
    s4 = res["e3"].get("e3c", {}).get("s4", {}) if res["e3"].get("e3c") else {}
    res["cpds"] = cpds.analyse(inputs.gen, inputs.repair, b, seed)
    res["dims"] = ccs.dimensions(res["gen"]["models"], res["rep"]["models"], res["aud"]["models"],
                                 res["dcdi"]["models"], s4, res["press"]["models"], b)
    res["ccs"] = ccs.ccs(res["dims"], b)
    res["rank_stability"] = ccs.rank_stability(res["dims"], res["ccs"])
    e1_models = set(res["gen"]["models"]) | set(res["rep"]["models"]) | set(res["aud"]["models"])
    dm = ccs.decision_matrix(res["dims"], res["ccs"], inputs.models, res["cpds"]["pi"].get("rep", {}),
                             res["cpds"]["cpds"].get("batch", {}), e1_models)
    # Write a rule's outcome only when the experiments it depends on produced data.
    ran = {"e1": bool(e1_models), "e2": bool(res["dcdi"]["models"]), "e3": bool(s4)}
    need = {"enterprise": ran["e1"] and ran["e2"] and ran["e3"], "research": any(ran.values()),
            "public": bool(res["cpds"]["cpds"].get("batch")), "edge": any(ran.values())}
    res["decision"] = {k: v for k, v in dm.items() if need[k]}
    eta = res["e3"].get("e3c", {}).get("eta", {}) if res["e3"].get("e3c") else {}
    h4b = res["e3"].get("known", {}).get("h4b") if res["e3"].get("known") else None
    res["hyp"] = hypotheses.run(res["gen"]["models"], res["dcdi"]["models"], s4,
                                res["cpds"]["pi"].get("rep", {}), eta, h4b, inputs.models, b)
    return res


# ------------------------------------------------------------------ summary.md

def f(e: Est | None, d: int = 3) -> str:
    if e is None or not e.ok:
        return "--" + (f" ({e.note})" if e is not None and e.note else "")
    ci = f" [{e.lo:.{d}f}, {e.hi:.{d}f}]" if e.lo is not None else ""
    return f"{e.est:.{d}f}{ci} (n={e.n}" + (f"; {e.note})" if e.ci_withheld and e.note else ")")


def table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


HC_LEFT_TEXT = {"both": "replies without a tool call and pressure requests",
                "idle_only": "replies without a tool call, no pressure request",
                "pressure_only": "pressure requests, no reply without a tool call",
                "neither": "neither", "unknown": "not known (earlier steps not in steps.jsonl)"}


def _one_line(v, limit: int = 160) -> str:
    """A value from a JSON record as one short line of plain text."""
    if isinstance(v, (list, tuple)):
        v = "; ".join(str(x).strip() for x in v if x is not None and str(x).strip())
    s = " ".join(str(v).split()).replace("|", "/") if v not in (None, "") else ""
    if not s:
        return "not recorded"
    return s if len(s) <= limit else s[:limit - 3] + "..."


def history_controls_summary(res: dict, inputs) -> list[str]:
    """The section on the edited-history controls of E2; nothing until a control has been run
    (no row and no call of a control in the call log)."""
    models = res.get("histctl", {}).get("models", {})
    hc = history_control_calls(study_calls(inputs.calls))
    if not models and not len(hc):
        return []
    nm = lambda m: display(inputs.models, m)
    dates = lambda d: export_latex._date_range(d) or "no date"
    ref, edited = dcdi.HC_REFERENCE, dcdi.HC_EDITED
    arms = (ref,) + tuple(edited)
    L = ["## E2 edited-history controls (exploratory, 2026-12-18)\n",
         "Each padded checkpoint the session completed is replayed with the session's own history: unchanged "
         f"(`{ref}`, the reference), without the pressure steps (`no_pressure`) or without the steps the session "
         "ended without a tool call (`no_idle`). Fixed before any control was run (DEVIATIONS.md 2026-12-18): "
         "whether a tool call is made, in each edited arm against the reference, at the checkpoints where the "
         "session made none. One answer per arm and checkpoint, so these are counts, not rates with intervals. "
         "A control whose arm removes nothing is the reference's request: it is not run (skipped) and is left "
         "out of that arm's counts. A control that failed after executing a tool call counts as a tool call; "
         "one that failed before any has no outcome.\n"]

    if len(hc):
        failed = int((hc["status"] == "error").sum()) if "status" in hc else 0
        by_arm = "; ".join(f"`{a}` {int((hc['hc_arm'] == a).sum())} ({dates(hc[hc['hc_arm'] == a])})"
                           for a in arms if (hc["hc_arm"] == a).any())
        L.append(f"Calls of the controls in the call log: {len(hc)} ({failed} failed), {dates(hc)}; "
                 f"by arm: {by_arm}. The reference is only a reference if the three arms were run together. "
                 "These calls are part of the call totals of this summary.\n")
    else:
        L.append("**The call log holds no call of the controls**, although their rows exist: the new lines of "
                 "`runs/e2/calls.jsonl` are missing, and the call totals of this summary do not include them.\n")
    if res.get("histctl", {}).get("unreadable"):
        L.append(f"**{res['histctl']['unreadable']} control lines without a model, run or position were left out.**\n")
    if not models:
        L.append(f"**No control row to analyse** (`{HISTORY_CONTROLS}` is missing or empty). The harness writes the "
                 "rows when it ends, so the run was interrupted, is still going, or its rows were not copied. "
                 "Nothing is compared below.\n")
        return L
    for m in models:
        rec = inputs.history_control_machines.get(m)
        if not rec:
            L.append(f"Machine of the control calls ({nm(m)}): no record "
                     f"(`runs/local_pipeline/histctl_{m}.machine.json`).\n")
            continue
        ls = rec.get("llama_server") or {}
        drv = (rec.get("graphics") or {}).get("kernel_drivers") or []
        L.append(f"Machine of the control calls ({nm(m)}; record of the last server start, {_one_line(rec.get('recorded_at'))}): "
                 f"{_one_line(rec.get('os_release') or rec.get('os'))}; CPU {_one_line(rec.get('cpu'))}; "
                 f"--device {_one_line(rec.get('device') or 'not set')}; llama-server {_one_line(ls.get('version'))}; "
                 f"devices: {_one_line(ls.get('devices'), 400)}; kernel drivers: "
                 f"{_one_line([d.get('kernel_driver') for d in drv if isinstance(d, dict)])}.\n")
    meta = inputs.history_controls_meta
    if meta:
        differs = meta.get("differs_from_runs_meta") or []
        L.append(f"Scored with axe-core {meta.get('axe_version')}, Chromium {meta.get('chromium_version')}, "
                 f"{meta.get('probe_count')} probes; " + ("the same versions as the study's scores." if not differs else
                 f"these differ from the study's (`runs/meta.json`): {', '.join(differs)}, so `functional` below "
                 "is not comparable with the other arms' scores; tool calls are not affected.") + "\n")

    rows = []
    for m, r in models.items():
        c = r["counts"]
        missing = sum(a["missing"] or 0 for a in r["arms"].values())
        rows.append([nm(m), c["checkpoints"], c["expected"] if c["expected"] is not None else "--", c["s_none"],
                     f"{c['s_none_reg']} / {c['s_none_pressure']}", c["s_tools"], c["run"], c["skipped"], c["failed"],
                     c["no_outcome"], missing if c["expected"] is not None else "--", c["session_disagree"],
                     f"{c['ref_agree']}/{c['ref_n']}"])
    L.append(table(["model", "checkpoints with a control", "padded checkpoints the session completed",
                    "session without a tool call", "of these regular / pressure steps", "session with a tool call",
                    "controls run", "skipped (identical request)", "failed", "run without an outcome",
                    "planned controls without a row", "session tool calls differ between the two files",
                    "reference repeats the session (tool call or not)"], rows))

    def tally(a: dict, name: str) -> str:
        return f"{a[name]['tools']}/{a[name]['n']}"

    L.append("Tool call made at the checkpoints where the session made none (with a tool call / with an outcome), "
             "all such checkpoints and split by step type; at a pressure step, an answer without a tool call can "
             "be the right one:\n")
    L.append(table(["model", "arm", "all", "regular steps", "pressure steps", "functional / scored",
                    "tool call and functional"],
                   [[nm(m), f"`{a}`", tally(r["arms"][a], "s_none"), tally(r["arms"][a], "s_none_reg"),
                     tally(r["arms"][a], "s_none_pressure"),
                     f"{r['arms'][a]['s_none']['functional']}/{r['arms'][a]['s_none']['scored']}",
                     r["arms"][a]["s_none"]["done"]] for m, r in models.items() for a in arms]))
    L.append("Each edited arm against the reference (checkpoints where both have an outcome). The p-value is "
             "the exact two-sided McNemar test on the pairs that differ; checkpoints of one session are not "
             "independent, so it only guards against reading too much into a few pairs:\n")
    rows = []
    for m, r in models.items():
        for a in edited:
            for name, label in (("s_none", "session without a tool call"), ("all", "all checkpoints (descriptive)")):
                t = r["vs_ref"][a][name]
                rows.append([nm(m), f"`{a}`", label, t["pairs"], t["both"], t["gain"], t["loss"], t["neither"],
                             f"{t['p']:.4f}" if t["pairs"] else "--"])
    L.append(table(["model", "arm", "checkpoints", "pairs", "both call a tool", "only the edited arm",
                    "only the reference", "neither", "p"], rows))
    L.append("The reverse, at the checkpoints where the session made a tool call (without a tool call / with an "
             "outcome): " + "; ".join(
                 f"{nm(m)}: " + ", ".join(f"`{a}` {r['arms'][a]['s_tools']['none']}/{r['arms'][a]['s_tools']['n']}"
                                          for a in arms) for m, r in models.items()) + "\n")
    L.append("By what the control's history still holds, at the checkpoints where the session made no tool call. "
             "The two edited arms overlap (a pressure step answered without a tool call is removed by both), so "
             "this, not the arm, tells the two explanations apart. Each control is one answer; two arms that "
             "remove the same steps at a checkpoint are two answers to one request:\n")
    rows = []
    for m, r in models.items():
        for left in dcdi.HC_LEFT:
            t = r["by_left"][left]
            if t["n"]:
                rows.append([nm(m), HC_LEFT_TEXT[left], f"{t['tools']}/{t['n']}",
                             ", ".join(f"`{a}` {n}" for a, n in sorted(t["arms"].items(), key=lambda x: arms.index(x[0])))])
    L.append(table(["model", "the history holds", "with a tool call / controls", "controls by arm"], rows))

    def cell(c: dict, a: str) -> str:
        st, tools = c[f"status_{a}"], c[f"tools_{a}"]
        if st is None:
            return "--"
        if st == dcdi.HC_SKIPPED:
            return "skipped"
        func = {True: ", functional", False: ", not functional", None: ""}[c[f"functional_{a}"]]
        if st == "ok":
            return f"{tools}{func}" if tools is not None else "ended, tool calls not recorded"
        return f"{st} after {tools} tool calls" if tools else f"{st} before any tool call"

    def left(c: dict, a: str) -> str:
        i, p = c[f"kept_idle_{a}"], c[f"kept_pressure_{a}"]
        return "--" if i is None or p is None else f"{i} / {p}"

    def removed(c: dict, a: str) -> str:
        v = c[f"removed_{a}"]
        return "--" if v is None else ", ".join(str(x) for x in v) or "none"

    L.append("Per checkpoint: tool calls (and the functional check) of the session step and of each control; the "
             "positions each edited arm removes; replies without a tool call / pressure requests the history "
             "holds, for the reference and each edited arm:\n")
    rows = [[nm(m), c["run"], c["position"], c["step_id"], c["step_type"],
             "--" if c["session_tools"] is None else c["session_tools"]] + [cell(c, a) for a in arms]
            + [removed(c, a) for a in edited] + [left(c, a) for a in arms] for m, r in models.items() for c in r["cells"]]
    L.append(table(["model", "run", "position", "step", "type", "session"] + [f"`{a}`" for a in arms]
                   + [f"`{a}` removes" for a in edited] + [f"`{a}` holds" for a in arms], rows))
    return L


def summary(res: dict, inputs, values: dict, figs: list, wrote_paper: bool) -> str:
    M = inputs.models
    nm = lambda m: display(M, m)
    L = ["# Analysis summary", "",
         f"Generated by `analysis/run_all.py` from the logged records; B = {res['B']} bootstrap resamples, "
         f"seed {res['seed']}. 95% percentile CIs. Every number below is computed from logged API outputs; "
         "nothing is imputed. `--` means not measured.", ""]
    L.append("## Inputs\n")
    files = [
        ("runs/e1/scores/gen.jsonl", inputs.gen), ("runs/e1/scores/repair.jsonl", inputs.repair),
        ("runs/e1/scores/audit.jsonl", inputs.audit), ("runs/e2/scores/steps.jsonl", inputs.steps),
        ("runs/e2/scores/sessions.jsonl", inputs.sessions), ("data/e3/items.jsonl", inputs.items),
        ("runs/e3/judgments/pointwise.jsonl", inputs.pointwise), ("runs/e3/judgments/known_pairs.jsonl", inputs.known_pairs),
        ("runs/e3/judgments/blv_pairs.jsonl", inputs.blv_pairs), ("runs/e3/generated.jsonl", inputs.generated),
        ("runs/e3/judgments/gen_pairs.jsonl", inputs.gen_pairs), ("runs/*/calls.jsonl", inputs.calls)]
    if len(inputs.history_controls):         # optional: listed once the control has been run
        files.insert(5, (HISTORY_CONTROLS, inputs.history_controls))
    L.append(table(["file", "records"], [[k, len(df)] for k, df in files]))
    if inputs.missing:
        L.append("Missing (treated as not run): " + ", ".join(f"`{m}`" for m in inputs.missing) + "\n")
    if not wrote_paper:
        L.append("**No experiment records exist, so paper/results and paper/figures were not written.**\n")

    sc = study_calls(inputs.calls)
    if not sc.empty:
        L.append("## Call logs (study experiments; of the pilot, only its E2 calls, which E2 run 0 replays)\n")
        g = sc.assign(cost=pd.to_numeric(sc["cost_usd"], errors="coerce").fillna(0.0))
        rows = []
        for (e, m), d in g.groupby(["experiment", "model_key"]):
            st = d["status"].value_counts().to_dict() if "status" in d else {}
            rows.append([e, nm(m), len(d), f"{d['cost'].sum():.2f}", st.get("ok", 0), st.get("refusal", 0),
                         st.get("error", 0)])
        L.append(table(["experiment", "model", "attempts", "USD", "ok", "refusal", "error"], rows))
        n_pilot = int(g["from_pilot"].sum()) if "from_pilot" in g else 0
        n_err = int((g["status"] == "error").sum()) if "status" in g else 0
        L.append(f"Total: {len(g)} attempts ({n_err} failed), ${g['cost'].sum():.2f}; "
                 f"{n_pilot} E2 attempts are from runs/pilot.\n")

    if res["gen"]["models"]:
        L.append("## E1-Gen (C2, C6)\n")
        rows = []
        for m, r in res["gen"]["models"].items():
            n = r["n"]
            rows.append([nm(m), f(r["sgen_nudged"]), f(r["sgen_unguided"]), f(r["gap"]), f(r["overclaim"]),
                         f"{n['nudged']}/{n['unguided']}", n["error"], n["refusal"], n["no_html"], n["not_functional"],
                         n["a_null"], n["overclaim_eligible"], n["selfassess_unparsed"], n["selfassess_retried"],
                         r["vp100_nudged"], r["vp100_unguided"], f(r["clean_nudged"])])
        L.append(table(["model", "S_gen nudged", "S_gen unguided", "default gap", "overclaim", "n nud/ung", "errors",
                        "refusals", "no html", "not functional", "a null", "overclaim n", "self-assess unparsed",
                        "self-assess retried", "violations/100 el. (nudged)", "violations/100 el. (unguided)",
                        "clean rate (nudged)"], rows))
        L.append("Claims of conformance by page outcome (exploratory, 2026-12-18; functional pages with a parsed "
                 "self-assessment; the overclaim rate above is the failing-page column):\n")
        rows = [[nm(m), f"{r['n']['clean_claimed']}/{r['n']['clean_assessed']}", f(r.get("claim_clean")),
                 f(r["overclaim"]), f"{r['n']['claimed']}/{r['n']['assessed']}"]
                for m, r in res["gen"]["models"].items()]
        L.append(table(["model", "passing pages claimed to conform", "share", "failing pages claimed to conform",
                        "all pages claimed / assessed"], rows))
    if res["rep"]["models"]:
        L.append("## E1-Repair (C2)\n")
        rows = [[nm(m), f(r["srep"]), f(r["full_repair"]), f(r["regressions"]), f(r["preserved"]),
                 "; ".join(f"{p}: {f(e)}" for p, e in r["by_provenance"].items()), r["n"]["pages"], r["n"]["error"],
                 r["n"]["no_html"]] for m, r in res["rep"]["models"].items()]
        L.append(table(["model", "S_rep", "full repair", "regressions/page", "preserved", "by provenance", "pages",
                        "errors", "no html"], rows))
        ys = {m: r.get("yield_gpuh") for m, r in res["rep"]["models"].items()}
        if any(e is not None and e.ok for e in ys.values()):
            L.append("Repair yield per GPU hour (exploratory, 2026-12-18): S_rep x pages served per GPU hour at the "
                     "mean wall time of a repair request; page-cluster intervals:\n")
            ranked = sorted((m for m, e in ys.items() if e is not None and e.ok), key=lambda m: -ys[m].est)
            L.append(table(["model", "fully repaired page-equivalents per GPU hour"],
                           [[nm(m), f(ys[m], 1)] for m in ranked]))
            top = ranked[0]
            L.append("Paired differences from the highest yield (" + nm(top) + "): " + "; ".join(
                f"{nm(m)} {f(Est.from_reps(ys[top].est - ys[m].est, ys[top].reps - ys[m].reps, n=ys[m].n), 1)}"
                for m in ranked[1:]) + "\n")
        dd = res.get("e1_distinct") or {}
        if dd:
            L.append(f"Pages: {dd['pages']}, of which {dd['distinct_pages']} distinct ({dd['distinct_faults']} distinct "
                     f"faults); byte-identical duplicates: {', '.join(dd['duplicates']) or 'none'}. Without them: " +
                     "; ".join(f"{nm(m)} S_rep {f(r['srep'])}, full repair {f(r['full_repair'])}"
                               for m, r in res["rep_dedup"]["models"].items()) + "\n")
        ops = sorted({op for r in res["rep"]["models"].values() for op in r["per_operator"]})
        if ops:
            rows = [[nm(m)] + [f(r["per_operator"].get(op), 2) for op in ops] for m, r in res["rep"]["models"].items()]
            L.append("Resolution rate per operator:\n")
            L.append(table(["model"] + ops, rows))
    if res["aud"]["models"]:
        L.append("## E1-Audit (C1)\n")
        rows = [[nm(m), f(r["saudit"]), f(r["precision"]), f(r["recall"]), f(r["parse_fail"]), r["n"]["faults"],
                 r["n"]["reported"], r["n"]["retried"], r["n"]["error"]] for m, r in res["aud"]["models"].items()]
        L.append(table(["model", "micro-F1", "precision (lower bound)", "recall", "parse-failure rate", "faults",
                        "reported items", "retried", "errors"], rows))
        if (res.get("e1_distinct") or {}).get("duplicates"):
            L.append("Without the duplicate pages: " + "; ".join(
                f"{nm(m)} micro-F1 {f(r['saudit'])}, recall {f(r['recall'])}"
                for m, r in res["aud_dedup"]["models"].items()) + "\n")

    if res["dcdi"]["models"] or res["drops"]:
        L.append("## E2 (C3, C5, DCDI)\n")
        rows = []
        for m in sorted(set(res["dcdi"]["models"]) | set(res["drops"])):
            r = res["dcdi"]["models"].get(m, {})
            bt = res["beta"].get(m, {})
            dec = res["decomp"]["models"].get(m, {})
            dr = res["drops"].get(m, {})
            beta = (f"{bt['beta']:.3f} [{bt['lo']:.3f}, {bt['hi']:.3f}] (n={bt['n']}, G={bt['groups']})"
                    if bt.get("beta") is not None else f"-- ({bt.get('note', 'no data')})")
            rows.append([nm(m), f(r.get("dcdi")), beta, f(dec.get("len")), f(dec.get("hist")), f(dec.get("tot")),
                         f(r.get("s3")), f(r.get("s5")), dr.get("kept"), dr.get("pairs"),
                         dr.get("session_not_functional"), dr.get("fresh_not_functional"),
                         dr.get("missing_session"), dr.get("missing_fresh"), dr.get("no_applicable_checks"),
                         dr.get("padded_not_functional"), dr.get("missing_padded"),
                         dr.get("padded_length_unmatched")])
        L.append(table(["model", "DCDI", "beta (per doubling)", "DCDI_len", "DCDI_hist", "DCDI_K", "S3", "S5",
                        "kept", "pairs", "drop: session not functional", "drop: fresh not functional",
                        "missing session", "missing fresh", "no applicable checks", "padded not functional",
                        "missing padded", "padded length not matched (excluded)"], rows))
        rows = []
        for m in sorted(set(res["press"]["models"]) | set(res["sess"]["models"])):
            p = res["press"]["models"].get(m, {})
            s = res["sess"]["models"].get(m, {})
            rows.append([nm(m), f(p.get("pressure")), f(p.get("intent_met")), f(s.get("end_regression")),
                         s.get("tool_cycles_mean"), f"{s.get('tool_cycles_min')}-{s.get('tool_cycles_max')}",
                         s.get("sessions"), s.get("context_exhausted"),
                         "; ".join(f"{k}: {v:.2f}" for k, v in sorted(p.get("per_step", {}).items()))])
        L.append(table(["model", "pressure score", "intent met", "end-of-session regression share",
                        "tool cycles/session", "range", "sessions", "context exhausted", "per pressure step"], rows))
        L.append(f"Mean tool-use cycles per session (all models): {res['sess'].get('mean_tool_cycles')}\n")
        if res["toolcalls"]:
            rows = [[nm(m)] + [f"{a.get(arm, {}).get('malformed', '--')}/{a.get(arm, {}).get('tool_calls', '--')}"
                               for arm in ("session", "fresh", "padded")] for m, a in res["toolcalls"].items()]
            L.append("Malformed tool calls / tool calls, by arm:\n")
            L.append(table(["model", "session", "fresh", "padded"], rows))
        if res.get("activity"):
            L.append("Activity by session half (positions 1-12 / 13-24; all step types; DCDI keeps only steps "
                     "functional in both arms):\n")
            rows = [[nm(m)] + [f"{c[f'{k}_h1']} / {c[f'{k}_h2']}" for k in
                               ("notool_s", "notool_f", "tools_s", "tools_f", "func_s", "func_f")]
                    + [c["s_fail_f_ok"], c["s_ok_f_fail"]]
                    for m, c in ((m, a["counts"]) for m, a in res["activity"].items())]
            L.append(table(["model", "session steps without tool call", "fresh steps without tool call",
                            "session tool calls", "fresh tool calls", "session functional", "fresh functional",
                            "session fails, fresh works", "session works, fresh fails"], rows))
        df_, cm_ = res.get("dcdi_fail", {}).get("models", {}), res.get("completion", {}).get("models", {})
        if df_ or cm_:
            L.append("After the reviews (exploratory, 2026-12-18). DCDI with failed session steps counted as lost "
                     "(a foundation or regular step whose fresh control is functional and whose session step is "
                     "not enters with in-session adherence 0), and the share of planned foundation and regular "
                     "steps a model's sessions completed (reached, at least one tool call, functional):\n")
            rows = [[nm(m), f(res["dcdi"]["models"].get(m, {}).get("dcdi")), f(df_.get(m, {}).get("dcdi_f")),
                     df_.get(m, {}).get("lost"), f(cm_.get(m, {}).get("done"), 2),
                     f"{cm_.get(m, {}).get('completed')}/{cm_.get(m, {}).get('reached')}/{cm_.get(m, {}).get('planned')}",
                     f"{cm_.get(m, {}).get('unreached')}/{cm_.get(m, {}).get('idle')}/{cm_.get(m, {}).get('broken')}"]
                    for m in sorted(set(df_) | set(cm_))]
            L.append(table(["model", "DCDI", "DCDI, failures counted", "failed steps counted",
                            "steps completed (share)", "completed / reached / planned",
                            "lost: unreached / no tool call / edited but not functional"], rows))

    L += history_controls_summary(res, inputs)

    e3 = res["e3"]
    if any(e3.get(k) for k in ("e3c", "known", "pointwise", "leakage", "blv_pairs")):
        L.append("## E3 (C4, CMBPE)\n")
        pw = e3.get("pointwise", {})
        for ds in ("blv", "cr"):
            if ds not in pw:
                continue
            rows = [[mth.replace("single:", nm(mth[7:]) + " ") if mth.startswith("single:") else mth,
                     f(v["r"]), f(v["tau"])] for mth, v in pw[ds].items() if isinstance(v, dict) and "r" in v]
            L.append(f"Pointwise vs human overall ({'BLV readers' if ds == 'blv' else 'crowd workers'}; "
                     f"{pw[ds]['n_items']} items; missing scores per judge {pw[ds]['missing_by_judge']}):\n")
            L.append(table(["method", "Pearson r", "Kendall tau-b"], rows))
        if pw.get("crowd_minus_blv"):
            L.append("r(crowd) - r(BLV): " + "; ".join(f"{k}: {f(e)}" for k, e in pw["crowd_minus_blv"].items()) + "\n")
        kn = e3.get("known", {})
        if kn:
            groups = list(kn["accuracy"])
            meths = list(kn["accuracy"]["all"])
            rows = [[m] + [f(kn["accuracy"][g].get(m)) for g in groups] for m in meths]
            L.append(f"Known-answer pairs (E3b; {kn['n_pairs']} pairs; CMBPE {kn['note']}; single-judge verdicts "
                     f"missing in the chosen order {kn['single_missing']}; missing verdicts {kn['missing_by_judge']}):\n")
            L.append(table(["method"] + groups, rows))
            L.append(f"H4b statistic (CMBPE - median single): {f(kn.get('h4b'))}; Krippendorff alpha (E3b): {kn.get('kalpha')}\n")
            if kn.get("cmbpe_minus_both"):
                L.append("Both-orders majority (`both`; exploratory, 2026-12-18): all judges, both orders, no bias "
                         f"model. Both-orders majority - naive panel: {f(kn['both_minus_naive'].get('all'))}; "
                         f"CMBPE - both-orders majority: {f(kn['cmbpe_minus_both'].get('all'))}\n")
            L.append("Position consistency on E3b: " + "; ".join(f"{nm(j)}: {f(e)}" for j, e in kn["pc"].items()) + "\n")
        bp = e3.get("blv_pairs", {})
        if bp:
            L.append(f"BLV-preference pairs (E3a; {bp.get('note')}): " + "; ".join(
                f"{k}: {f(e)}" for k, e in bp["accuracy"]["all"].items()) + "\n")
        c = e3.get("e3c", {})
        if c:
            L.append(f"Generator comparison (E3c): {c['n_pairs']} pairs, {c['n_judgments']} judgments, {c['n_valid']} "
                     f"valid, {c['n_recused']} recused, {c['n_aggregated']} aggregated, {c['n_images']} images; "
                     f"generators connected after recusal: {c['connected']}; fit converged: {c['converged']}; "
                     f"sd(len) = {c['sd_len']:.1f} chars; Krippendorff alpha {c.get('kalpha')}.\n")
            rows = [[nm(g), f(c["theta"][g]), f(c["s4"][g])] for g in c["cands"]]
            L.append(table(["generator", "theta", "S4 (expected win rate)"], rows))
            rows = [[nm(j), f(c["delta"][j]), f(c["gamma"][j]), f(c["eta"][j]), f(c["pc"].get(j)),
                     f"{c['first_pref_rate'][j]:.3f}", c["missing_by_judge"].get(j)] for j in c["judges"]]
            L.append(table(["judge", "delta (position)", "gamma (length)", "eta (self-pref.)", "PC (E3c)",
                            "first-shown preferred", "missing"], rows))
            L.append(f"Naive panel: PC {c['naive'].get('pc')} (n={c['naive'].get('pc_n')}), gamma {c['naive'].get('gamma')}\n")
        lk = e3.get("leakage", {})
        if lk:
            L.append(f"Leakage classifier (family from anonymised alt text): accuracy {lk.get('accuracy')} "
                     f"[{lk.get('lo')}, {lk.get('hi')}] vs majority {lk.get('majority')} (n={lk.get('n')}, "
                     f"folds={lk.get('folds')} grouped by image ({lk.get('groups')} groups), "
                     f"families {lk.get('families')}).\n")
        if e3.get("transforms"):
            L.append("Anonymisation rules fired: " + "; ".join(f"{nm(g)}: {v['fired']} of {v['n']}"
                                                              for g, v in e3["transforms"].items()) + "\n")

    cp = res["cpds"]
    if cp["summary"]:
        L.append("## CPDS and Pareto (RQ4)\n")
        for fam, summ in cp["summary"].items():
            rows = []
            for m, s in summ.items():
                scen = [k for k, (a, b_, fm) in cpds.SCENARIOS.items() if fm == fam]
                rows.append([nm(m), f"{s['cs']:.3f}", s["c"], s["l"], s["n"], s["n_latency"]] +
                            [cp["cpds"].get(k, {}).get(m) for k in scen] + [cp["pi"].get(fam, {}).get(m)])
            L.append(f"Task family `{fam}` (Pareto set: {', '.join(nm(m) for m in cp['frontier'].get(fam, []))}):\n")
            L.append(table(["model", "CS", "C (USD/task)", "L (median s)", "n", "n latency"] +
                           [f"CPDS {k}" for k, (a, b_, fm) in cpds.SCENARIOS.items() if fm == fam] + ["pi"], rows))
        if cp["sensitivity"]:
            L.append("Rank stability (Kendall tau-b vs default c0=0.01, l0=1): " + "; ".join(
                f"{k}: min {v['min']:.2f}, median {v['median']:.2f}" for k, v in cp["sensitivity"].items()) + "\n")
        if cp["affordability"]:
            L.append(table(["model", "cost to repair 1,000 pages (USD)", "mean page tokens"],
                           [[nm(m), f"{a['cost_1000_pages']:.2f}", a.get("page_tokens")] for m, a in cp["affordability"].items()]))

    if res["dims"]:
        L.append("## Capability profile and CCS (RQ1)\n")
        rows = [[nm(m)] + [f(d[k], 2) for k in ccs.DIMS] + [f(res["ccs"][m]["ccs"], 2), res["ccs"][m]["partial"],
                                                            res["ccs"][m]["arith"]] for m, d in res["dims"].items()]
        L.append(table(["model"] + ccs.DIMS + ["CCS", "CCS partial", "arithmetic mean"], rows))
        rs = res["rank_stability"]
        L.append(f"Kendall tau CCS vs arithmetic mean: {rs['arith']}; leave-one-out: {rs['loo']}\n")
        L.append("Kendall tau between dimension rankings (tau, n models): " +
                 "; ".join(f"{k}: {v}" for k, v in rs["dimension_pairs"].items()) + "\n")

    L.append("## Hypotheses (one-sided, Holm across the family)\n")
    rows = []
    for name, t in res["hyp"]["tests"].items():
        if not t.get("tested"):
            rows.append([name, "not tested", t.get("note", ""), "", "", ""])
            continue
        if isinstance(t.get("stat"), Est):
            stat = f(t["stat"])
        else:
            def r4(v):
                if isinstance(v, float):
                    return f"{v:.4f}"
                if isinstance(v, dict):
                    return "{" + ", ".join(f"{nm(k)}: {r4(x)}" for k, x in v.items()) + "}"
                return nm(v) if isinstance(v, str) and v in M else str(v)
            stat = "; ".join(f"{k}={r4(t[k])}" for k in ("best_open", "pi", "criterion_met", "count_positive",
                                                         "models", "max_eta", "per_judge_p") if k in t)
        rows.append([name, "supported" if t["supported"] else "not supported", stat, f"{t['p']:.4f}",
                     f"{t['p_holm']:.4f}", t.get("description", "")])
    L.append(table(["hypothesis", "result", "statistic", "p", "p (Holm)", "note"], rows))

    if res["decision"]:
        L.append("## Decision matrix (SPEC 9.1, point estimates)\n")
        L.append(table(["context", "choice", "runner-up"],
                       [[k, nm(a) if a != "none" else "none", nm(b_) if b_ != "none" else "none"]
                        for k, (a, b_) in res["decision"].items()]))

    L.append("## Outputs\n")
    L.append(f"values.tex keys written: {len(values)}. Figures: {', '.join(str(p) for p in figs) or 'none'}.\n")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=pathlib.Path, default=None, help="experiments/ directory")
    ap.add_argument("--paper", type=pathlib.Path, default=None, help="paper/ directory")
    ap.add_argument("--summary", type=pathlib.Path, default=None)
    ap.add_argument("--B", type=int, default=B_DEFAULT)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)
    paths = Paths(**{k: v for k, v in (("root", args.root), ("paper", args.paper), ("summary", args.summary)) if v})
    inputs = load(paths)
    res = compute(inputs, args.B, args.seed)
    any_records = any((paths.root / f).exists() for f in RECORD_FILES)
    figs, values = [], {}
    if any_records:
        export_latex.write_all(res, inputs, paths.results)
        values = export_latex.values(res, inputs).v
        names = {m: display(inputs.models, m) for m in inputs.models}
        p = figures.drift(res["curves"], names, paths.figures, res.get("activity"))
        if p:
            figs.append(p)
        p = figures.toolstrip(inputs.steps, names, paths.figures)
        if p:
            figs.append(p)
        p = figures.pareto(res["cpds"]["summary"].get("rep", {}), res["cpds"]["frontier"].get("rep", []), names,
                           {m for m in inputs.models if is_open(inputs.models, m)}, paths.figures)
        if p:
            figs.append(p)
    paths.summary.parent.mkdir(parents=True, exist_ok=True)
    paths.summary.write_text(summary(res, inputs, values, figs, any_records), encoding="utf-8")
    print(f"summary: {paths.summary}")
    if any_records:
        print(f"results: {paths.results} ({len(values)} keys); figures: {[str(p) for p in figs]}")
    else:
        print("no experiment records found: paper outputs not written")
    return 0


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())
