#!/usr/bin/env python3
"""Extra values for the local-run paper: serving speed and GPU memory, E1 diagnostics, and the
completed E2 steps that lack a requested part.

    .venv/bin/python local/extra_values.py [--out results/local-run-2026-11/results/extra_values.tex]

Hardware (study experiments e1, e2, e3; successful calls of the local models):
- decode-tps-<m>: median output_tokens / (total_s - ttft_s) over calls with >= 64 output tokens;
- prompt-tps-<m>: median uncached prompt tokens / ttft_s over calls with >= 1,000 uncached
  prompt tokens. The chat adapter logs input_tokens = prompt tokens minus those llama.cpp served
  from its prompt cache, and TTFT covers only the uncached ones, so this is the rate at which the
  server processed new prompt tokens. (Requiring a nearly uncached prompt left no Ministral call:
  its chat template's ~534-token system prefix is always cached.) Caveat: every E3 prompt of the
  vision models carries an image, so their TTFT includes image encoding; Gemma 3 4B and
  Ministral 3 8B, which run E3 only, are therefore not comparable with the text prompts of
  Qwen3 8B and (mostly E1) Qwen2.5-VL 7B;
- vram-mib-<m>: median VRAM in use (all processes, desktop included) over the 10 s samples of
  runs/local_pipeline/gpu_usage.csv (local/gpu_monitor.py) while the model was working.
- decode-tps-e1-<m>, prompt-tps-e1-<m>, vram-mib-e1-<m>: the same over E1 calls (VRAM: samples
  of E1 pipeline steps) only, so that all E1 models are compared on text prompts at the same
  32,768-token window (added 2026-11-15).
- The calls of the E2 edited-history controls (harness/e2_history_controls.py) are left out of
  these speeds: they may come from another machine than the study's (DEVIATIONS.md 2026-12-18).
E1 diagnostics (first attempt of each request; JSON retries excluded):
- capped-<family>-<m>: share of requests whose answer stopped at the output-token cap
  (families: gen, selfassess, repair, audit);
- unchanged-repair-<m>: repairs whose HTML equals the faulty page (whitespace-normalised),
  as a share of repairs that returned an HTML block (-count, -n);
- functional-gen-<m>: share of E1-Gen samples (both conditions) that pass the task's
  functional checks (-count, -n);
- rep-mean-s-<m>, rep-hours1000-<m>: mean wall time of an E1-Repair request (scored pages,
  including those without an HTML block) and the GPU hours that 1,000 such pages would take
  with requests serialised as in the study; rep-out-tokens-<m>: median output tokens per
  repair (reasoning included).
- rep-yield-gpuh-<m>: repair yield per GPU hour, mean page score (= S_rep, all pages) times the
  pages one GPU hour serves at the mean wall time per repair (rep-mean-s): the number of fully
  repaired page-equivalents per GPU hour (added 2026-11-15, descriptive; no interval).
- regr-total-<m>, regr-pages-<m> (-n): new failures that repairs introduced (regression_list in
  runs/e1/scores/repair.jsonl, summed over pages) and the pages with at least one;
  regr-aria-share-<m>: share of those failures from ARIA rules (axe rule ids starting "aria-")
  or list structure (axe "list", "listitem") (added 2026-11-15, descriptive).
E2 (added 2026-12-28, descriptive; from runs/e2/scores/steps.jsonl):
- e2-kept-fresh-capped-<m>: steps behind DCDI (foundation or regular, functional in both arms; their
  number is e2-kept-<m> in values.tex) whose fresh control ended at the limit of 10 tool calls.
E2 (added 2026-12-24, exploratory; from results/e2-request-parts-2026-12/steps.jsonl as stored, which
local/e2_request_parts.py writes; that script opens the sites in a browser and is not run here):
- e2-parts-steps, e2-parts-steps-<m>: completed foundation and regular steps of all models, of one;
- e2-parts-lack, e2-parts-lack-<m>: those that lack a part of what the request asked for (at least).
Values are \\setres{key}{value} lines, as in analysis/export_latex.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
import statistics

EXP = pathlib.Path(__file__).resolve().parent.parent
RUNS = EXP / "runs"
STUDY = ("e1", "e2", "e3")
FAMILIES = ("gen", "selfassess", "repair", "audit")
# a call of an edited-history control: the pattern of analysis/loaders.py (tests keep the two equal)
HISTORY_CONTROL_ITEM = re.compile(r"^e2/[^/]+/run\d+/pos\d+/[^/]+/(same_history|no_pressure|no_idle)/call\d+$")


def norm(html: str) -> str:
    return re.sub(r"\s+", " ", html).strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=pathlib.Path,
                    default=EXP / "results" / "local-run-2026-11" / "results" / "extra_values.tex")
    args = ap.parse_args()
    import yaml
    cfg = yaml.safe_load((EXP / "config" / "models.yaml").read_text(encoding="utf-8"))
    alias = {m["provider_model_id"]: m["key"] for m in cfg["models"] if m.get("provider") == "local"}

    decode, prompt, first = {}, {}, {}
    for exp in STUDY:
        p = RUNS / exp / "calls.jsonl"
        if not p.exists():
            continue
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r.get("provider") != "local" or r.get("status") != "ok":
                continue
            if HISTORY_CONTROL_ITEM.match(str(r.get("item_id"))):
                continue                                # not served by the study machine: no speed from it
            m = r["model_key"]
            out, total, ttft = r.get("output_tokens") or 0, r.get("total_s"), r.get("ttft_s")
            if out >= 64 and total and ttft is not None and total - ttft > 0:
                decode.setdefault(m, []).append(out / (total - ttft))
                if exp == "e1":
                    decode.setdefault(("e1", m), []).append(out / (total - ttft))
            n_new = r.get("input_tokens") or 0          # prompt tokens not served from the prompt cache
            if n_new >= 1000 and ttft:
                prompt.setdefault(m, []).append(n_new / ttft)
                if exp == "e1":
                    prompt.setdefault(("e1", m), []).append(n_new / ttft)
            if exp == "e1":
                fam = r["item_id"].split("/")[0]
                if fam in FAMILIES and not r["item_id"].endswith("/retry"):
                    first.setdefault((m, fam), {})[(r["item_id"], r.get("sample_idx"))] = r.get("stop_reason")

    vram = {}
    gpu = RUNS / "local_pipeline" / "gpu_usage.csv"
    if gpu.exists():
        for row in csv.DictReader(open(gpu, encoding="utf-8")):
            k = alias.get(row.get("model", ""))
            if k and row.get("state") in ("generating", "reading prompt") and row.get("vram_used_mib"):
                vram.setdefault(k, []).append(int(row["vram_used_mib"]))
                if (row.get("step") or "").startswith("e1"):
                    vram.setdefault(("e1", k), []).append(int(row["vram_used_mib"]))

    functional = {}                       # E1-Gen samples (both conditions) that pass the task's checks
    gen = RUNS / "e1" / "scores" / "gen.jsonl"
    if gen.exists():
        for line in open(gen, encoding="utf-8"):
            r = json.loads(line)
            f = functional.setdefault(r["model_key"], [0, 0])
            f[1] += 1
            f[0] += bool(r.get("functional"))

    unchanged, rep_s, rep_out, regr, rep_score = {}, {}, {}, {}, {}
    rep = RUNS / "e1" / "scores" / "repair.jsonl"
    if rep.exists():
        for line in open(rep, encoding="utf-8"):
            r = json.loads(line)
            if r.get("score") is not None:
                rep_score.setdefault(r["model_key"], []).append(float(r["score"]))
            if r.get("status") == "ok":
                rules = [str(x).split("|")[0] for x in (r.get("regression_list") or [])]
                g = regr.setdefault(r["model_key"], [0, 0, 0, 0])   # failures, ARIA/list, pages with any, pages
                g[0] += len(rules)
                g[1] += sum(1 for x in rules if x.startswith("aria-") or x in ("list", "listitem"))
                g[2] += bool(rules)
                g[3] += 1
            if r.get("status") == "ok" and r.get("latency_s") is not None:
                rep_s.setdefault(r["model_key"], []).append(float(r["latency_s"]))
                rep_out.setdefault(r["model_key"], []).append(int(r.get("output_tokens") or 0))
            art = r.get("artifact")
            if not r.get("html_found") or not art:
                continue
            path = pathlib.Path(art) if pathlib.Path(art).is_absolute() else RUNS / art
            src = EXP / "data" / "corpus" / "variants" / f"{r['page_id']}.html"
            if path.exists() and src.exists():
                u = unchanged.setdefault(r["model_key"], [0, 0])
                u[1] += 1
                u[0] += norm(path.read_text(encoding="utf-8")) == norm(src.read_text(encoding="utf-8"))

    capped_f, arms = {}, {}               # E2: steps behind DCDI whose fresh control the tool-call limit ended
    e2 = RUNS / "e2" / "scores" / "steps.jsonl"
    if e2.exists():
        for line in open(e2, encoding="utf-8"):
            r = json.loads(line)
            arms[(r["model_key"], r["run"], r["position"], r["arm"])] = r
        for (m, run, pos, arm), f in arms.items():
            s = arms.get((m, run, pos, "session"))
            if arm == "fresh" and s and f["step_type"] in ("foundation", "regular") and \
                    all(x.get("functional") is True and x.get("a") is not None for x in (s, f)):
                capped_f[m] = capped_f.get(m, 0) + bool(f.get("cap_reached"))

    lines = ["% Generated by experiments/local/extra_values.py. Do not edit by hand."]
    for m in sorted({k[1] for k in list(decode) + list(prompt) + list(vram) if isinstance(k, tuple)}):
        if ("e1", m) in decode:
            lines.append(f"\\setres{{decode-tps-e1-{m}}}{{{statistics.median(decode[('e1', m)]):.1f}}}")
        if ("e1", m) in prompt:
            lines.append(f"\\setres{{prompt-tps-e1-{m}}}{{{statistics.median(prompt[('e1', m)]):.0f}}}")
        if ("e1", m) in vram:
            lines.append(f"\\setres{{vram-mib-e1-{m}}}{{{statistics.median(vram[('e1', m)]):.0f}}}")
    for m in sorted({k for k in set(decode) | set(prompt) | set(vram) if isinstance(k, str)}
                    | {k for k, _ in first} | set(unchanged) | set(rep_s)):
        if m in decode:
            lines += [f"\\setres{{decode-tps-{m}}}{{{statistics.median(decode[m]):.1f}}}",
                      f"\\setres{{decode-tps-{m}-n}}{{{len(decode[m])}}}"]
        if m in prompt:
            lines += [f"\\setres{{prompt-tps-{m}}}{{{statistics.median(prompt[m]):.0f}}}",
                      f"\\setres{{prompt-tps-{m}-n}}{{{len(prompt[m])}}}"]
        if m in vram:
            lines += [f"\\setres{{vram-mib-{m}}}{{{statistics.median(vram[m]):.0f}}}",
                      f"\\setres{{vram-mib-{m}-max}}{{{max(vram[m])}}}"]
        for fam in FAMILIES:
            reqs = first.get((m, fam))
            if reqs:
                capped = sum(1 for s in reqs.values() if s == "max_tokens")
                lines += [f"\\setres{{capped-{fam}-{m}}}{{{capped / len(reqs):.2f}}}",
                          f"\\setres{{capped-{fam}-{m}-count}}{{{capped}}}",
                          f"\\setres{{capped-{fam}-{m}-n}}{{{len(reqs)}}}"]
        if m in functional and functional[m][1]:
            f_ok, f_n = functional[m]
            lines += [f"\\setres{{functional-gen-{m}}}{{{f_ok / f_n:.2f}}}",
                      f"\\setres{{functional-gen-{m}-count}}{{{f_ok}}}",
                      f"\\setres{{functional-gen-{m}-n}}{{{f_n}}}"]
        if m in unchanged and unchanged[m][1]:
            u, n = unchanged[m]
            lines += [f"\\setres{{unchanged-repair-{m}}}{{{u / n:.2f}}}",
                      f"\\setres{{unchanged-repair-{m}-count}}{{{u}}}",
                      f"\\setres{{unchanged-repair-{m}-n}}{{{n}}}"]
        if regr.get(m) and regr[m][3]:
            tot, aria, pages, n = regr[m]
            lines += [f"\\setres{{regr-total-{m}}}{{{tot}}}",
                      f"\\setres{{regr-pages-{m}}}{{{pages}}}",
                      f"\\setres{{regr-pages-{m}-n}}{{{n}}}"]
            if tot:
                lines.append(f"\\setres{{regr-aria-share-{m}}}{{{aria / tot:.2f}}}")
        if rep_s.get(m):
            mean_s = statistics.fmean(rep_s[m])
            lines += [f"\\setres{{rep-mean-s-{m}}}{{{mean_s:.0f}}}",
                      f"\\setres{{rep-mean-s-{m}-n}}{{{len(rep_s[m])}}}",
                      f"\\setres{{rep-hours1000-{m}}}{{{mean_s * 1000 / 3600:.0f}}}",
                      *([f"\\setres{{rep-yield-gpuh-{m}}}{{{statistics.fmean(rep_score[m]) * 3600 / mean_s:.1f}}}"]
                        if rep_score.get(m) and mean_s > 0 else []),
                      f"\\setres{{rep-out-tokens-{m}}}{{{f'{statistics.median(rep_out[m]):,.0f}'.replace(",", "{,}")}}}"]
    lines += [f"\\setres{{e2-kept-fresh-capped-{m}}}{{{n}}}" for m, n in sorted(capped_f.items())]
    parts = EXP / "results" / "e2-request-parts-2026-12" / "steps.jsonl"
    if parts.exists():
        steps = [json.loads(line) for line in parts.read_text(encoding="utf-8").splitlines()]
        for m in [None, *sorted({s["model_key"] for s in steps})]:
            mine, end = [s for s in steps if m in (None, s["model_key"])], f"-{m}" if m else ""
            lines += [f"\\setres{{e2-parts-steps{end}}}{{{len(mine)}}}",
                      f"\\setres{{e2-parts-lack{end}}}{{{sum(s['lacks_a_part'] for s in mine)}}}"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[1:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
