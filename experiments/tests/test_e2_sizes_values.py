"""local/e2_sizes_values.py. Most tests use made-up rows: no model, no browser, no file of the study.
The last three read files of the repository (and change nothing): the generated e2_sizes_values.tex
against the run data of the later sessions, against values.tex, and the replies sorted by hand."""
import json
import pathlib
import re

import pandas as pd
import pytest

from local import e2_sizes_report as rep
from local import e2_sizes_values as val
from tests.test_e2_sizes_report import BIG, NEWER, SMALL, WIDE, regular, session, write_rows


def keys(text: str) -> dict:
    return dict(re.findall(r"\\setres\{([^}]+)\}\{(.*)\}", text))


def tagged(rows, tag):
    """Rows with call ids, as the harness writes them; `tag` tells two sets of sessions apart."""
    return [{**r, "call_ids": [f"{tag}-{r['model_key']}-{r['run']}-{r['position']}-{r['arm']}"]} for r in rows]


def sessions(model, **per_run):
    """Three sessions of a model; a keyword holds one value per run, e.g. idle=[(13,), (), ()]."""
    return [x for r in range(3) for x in session(model, r, **{k: v[r] for k, v in per_run.items()})]


def published():
    """The published study as made-up rows: Qwen3 8B fails from step 13 on in every session; another model too."""
    late = [regular(r, 13) for r in range(3)]
    return tagged(sessions(SMALL, idle=late) + sessions("local-gptoss-20b", full_at=[8, 8, 8]), "pub")


def later(small=None):
    """The later sessions in two folders: (rows of the two Qwen3 models, rows of the two Qwen4 sets)."""
    small = small if small is not None else sessions(SMALL, idle=[regular(0, 13)[:2], (), ()])
    return (tagged(small + sessions(BIG, full_at=[8, 8, 8]), "new"),
            tagged(sessions(NEWER, full_at=[6, 7, 5]) + sessions(WIDE), "new"))


def run(tmp_path, a, b, pub, *more, name="out.tex", logs=None):
    """Runs the script on made-up folders. It never reads the study's own values files: --existing is an
    empty file and --values-tex a file that is not there, unless `more` names others."""
    fa, fb = write_rows(tmp_path / "a", a), write_rows(tmp_path / "b", b)
    for folder, rows in (logs or {}).items():
        for exp, calls in rows.items():
            p = tmp_path / folder / exp / "calls.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("".join(json.dumps(c) + "\n" for c in calls))
    (tmp_path / "pub").mkdir()
    p = tmp_path / "pub" / "steps.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in pub))
    (tmp_path / "none.tex").write_text("")
    out = tmp_path / name
    return val.main(["--runs", fa, "--runs", fb, "--published", str(p), "--out", str(out),
                     "--existing", str(tmp_path / "none.tex"), "--values-tex", str(tmp_path / "absent.tex"), *more]), out


def test_repeated_and_published_sessions_have_keys_of_their_own(tmp_path):
    code, out = run(tmp_path, *later(), published())
    assert code == 0
    k = keys(out.read_text())
    n_pub = sum(len(regular(r, 13)) for r in range(3))
    assert (k[f"e2-sizes-fail-sessions-{SMALL}"], k[f"e2-sizes-fail-steps-{SMALL}"]) == ("1", "2")
    assert (k[f"e2-sizes-pub-fail-sessions-{SMALL}"], k[f"e2-sizes-pub-fail-steps-{SMALL}"]) == ("3", str(n_pub))
    assert (k[f"e2-sizes-done-idle-{SMALL}"], k[f"e2-sizes-done-reached-{SMALL}"]) == ("2", "54")
    assert (k[f"e2-sizes-pub-done-idle-{SMALL}"], k[f"e2-sizes-pub-done-reached-{SMALL}"]) == (str(n_pub), "54")
    assert k[f"e2-sizes-pub-fail-first-min-{SMALL}"] == str(rep.FIRST_PUBLISHED) == "13"
    assert all(re.fullmatch(r"e2-sizes-[a-z0-9-]+", x) for x in k)                    # one stem, lowercase, hyphenated
    assert {x for x in k if x.startswith("e2-sizes-pub-")} and all(x.endswith(SMALL) for x in k if x.startswith("e2-sizes-pub-"))
    assert not any("gptoss" in x for x in k)                                          # other published models: no key
    for m in (BIG, SMALL, NEWER, WIDE):                                               # every model of the report has its keys
        assert k[f"e2-sizes-sessions-{m}"] == "3"
    assert not any(x.startswith("e2-sizes-calls") for x in k)                         # no call logs in these folders: no call keys


def test_session_keys_smallest_and_largest_and_thousands(tmp_path):
    a = regular(1, 14)[0]
    wide = session(WIDE, 0, full_at=13) + session(WIDE, 1, idle=(a,)) + session(WIDE, 2, full_at=14)   # 12, 24 and 13 steps done
    first, second = later()
    second = [r for r in second if r["model_key"] != WIDE] + tagged(wide, "new")
    code, out = run(tmp_path, first, second, published())
    assert code == 0
    k = keys(out.read_text())
    assert [k[f"e2-sizes-r{i}-steps-{WIDE}"] for i in (1, 2, 3)] == ["12", "24", "13"]
    assert (k[f"e2-sizes-steps-{WIDE}"], k[f"e2-sizes-steps-min-{WIDE}"], k[f"e2-sizes-steps-max-{WIDE}"]) == ("49", "12", "24")
    assert (k[f"e2-sizes-r1-full-at-{WIDE}"], k[f"e2-sizes-r3-full-at-{WIDE}"]) == ("13", "14")
    assert f"e2-sizes-r2-full-at-{WIDE}" not in k                                     # never full: no key, as in values.tex
    assert (k[f"e2-sizes-full-runs-{WIDE}"], k[f"e2-sizes-full-at-{WIDE}"]) == ("2", "13, 14")
    assert (k[f"e2-sizes-full-at-min-{WIDE}"], k[f"e2-sizes-full-at-max-{WIDE}"]) == ("13", "14")
    assert [k[f"e2-sizes-r{i}-tokens-last-{WIDE}"] for i in (1, 2, 3)] == ["12{,}000", "24{,}000", "13{,}000"]
    assert (k[f"e2-sizes-tokens-last-min-{WIDE}"], k[f"e2-sizes-tokens-last-max-{WIDE}"]) == ("12{,}000", "24{,}000")
    assert (k[f"e2-sizes-r2-fail-first-{WIDE}"], k[f"e2-sizes-r2-fail-first-tokens-{WIDE}"]) == (str(a), f"{a}{{,}}000")
    assert f"e2-sizes-r1-fail-first-{WIDE}" not in k and k[f"e2-sizes-r1-fail-steps-{WIDE}"] == "0"
    assert k[f"e2-sizes-short-sessions-{WIDE}"] == "1" and k[f"e2-sizes-short-sessions-{NEWER}"] == "3"
    assert f"e2-sizes-short-sessions-{BIG}" not in k                                  # the plan gives this rule to Qwen4 only
    assert f"e2-sizes-full-at-{SMALL}" not in k and k[f"e2-sizes-full-runs-{SMALL}"] == "0"


def test_the_keys_say_what_the_report_says():
    """Both are views of one summary: the numbers of the report's table and sentences are the values."""
    a = regular(0, 16)[0]
    rows = (session(WIDE, 0, idle=(12, 16, a), unmatched={16: 0, 20: 2, 24: 3}) + session(WIDE, 1, unmatched={})
            + session(WIDE, 2, broken=(regular(2, 5)[0],), unmatched={24: 1}))
    s = rep.summarise(pd.DataFrame(rows))
    k = val.values(s, "e2-sizes")
    words = " ".join(rep.text("here", WIDE, s[WIDE]))
    g = lambda what: k[f"e2-sizes-{what}-{WIDE}"]  # noqa: E731
    assert f"In {g('fail-sessions')} of {g('sessions')} sessions" in words
    assert f"The sessions ended {g('notool-s')} of {g('steps')} steps without a tool call, the fresh controls of the same steps {g('notool-f')}." in words
    assert (f"They completed {g('done-count')} of the {g('done-planned')} planned foundation and regular steps; {g('done-idle')} ended "
            f"without a tool call, {g('done-broken')} were edited but not functional and {g('done-unreached')} were never reached.") in words
    assert int(g("done-count")) + int(g("done-idle")) + int(g("done-broken")) == int(g("done-reached"))
    assert int(g("done-reached")) + int(g("done-unreached")) == int(g("done-planned")) == 54
    assert f"As description only: {g('notool-s-h2')} of {g('steps-h2')} second-half steps" in words
    assert (f"At {g('pad-s-none')} of {g('pad-checkpoints')} padded checkpoints the session made no tool call; the padded control "
            f"made one at {g('pad-tools-when-s-none')} of them.") in words
    plain = lambda what: g(what).replace("{,}", ",")  # noqa: E731
    assert (f"Not counted there: {g('padded-unmatched')} padded controls that missed the session's length by more than 10 % "
            f"({plain('padded-unmatched-tokens-min')} to {plain('padded-unmatched-tokens-max')} tokens, the sessions "
            f"{plain('padded-unmatched-session-tokens-min')} to {plain('padded-unmatched-session-tokens-max')}); "
            f"{g('padded-unmatched-tools')} of them made a tool call.") in words
    assert (g("padded-unmatched"), g("padded-unmatched-tokens-min"), g("padded-unmatched-session-tokens-max")) == ("4", "7{,}016", "24{,}000")
    line = rep.table("here", s)[0].split(" | ")
    assert line[3:7] == [g("r1-steps"), plain("r1-tokens-last"), "never", g("r1-notool-s")]
    assert line[7].startswith(f"{g('r1-fail-steps')} (first at step {g('r1-fail-first')}, {plain('r1-fail-first-tokens')} tokens)")
    none = val.values(rep.summarise(pd.DataFrame(sessions(BIG))), "e2-sizes")          # nothing missed: a count of 0 and no range
    assert none[f"e2-sizes-padded-unmatched-{BIG}"] == "0" and f"e2-sizes-padded-unmatched-tokens-min-{BIG}" not in none


def test_second_half_count_only_from_ten_steps_on():
    def k(full_at):
        return val.values(rep.summarise(pd.DataFrame(sessions(BIG, full_at=[full_at] * 3))), "e2-sizes")
    few, enough = k(16), k(17)                                                         # 3 x positions 13 to 15, then 13 to 16
    assert few[f"e2-sizes-steps-h2-{BIG}"] == "9" and f"e2-sizes-notool-s-h2-{BIG}" not in few
    assert (enough[f"e2-sizes-steps-h2-{BIG}"], enough[f"e2-sizes-notool-s-h2-{BIG}"]) == ("12", "0")


def test_call_counts_come_from_the_call_logs_of_every_folder(tmp_path, capsys):
    def calls(n, errors=0):
        return [{"call_id": f"c{i}", "status": "error" if i < errors else "ok"} for i in range(n)]
    a, b = later()
    code, out = run(tmp_path / "all", a, b, published(),
                    logs={"a": {"e2": calls(1200, 2), "pilot": calls(30)}, "b": {"e2": calls(7, 1)}})
    k = keys(out.read_text())
    assert code == 0
    assert (k["e2-sizes-calls"], k["e2-sizes-calls-failed"], k["e2-sizes-calls-answered"]) == ("1{,}237", "3", "1{,}234")
    assert "pilot/calls.jsonl" in out.read_text()                                      # each log is named with its fingerprint
    code, out = run(tmp_path / "some", a, b, published(), logs={"a": {"e2": calls(5)}})   # a count of a part would mislead
    assert code == 1 and not out.exists() and "some --runs folders hold call logs" in capsys.readouterr().err


def test_file_is_sorted_and_does_not_depend_on_the_order_of_the_folders(tmp_path, capsys):
    a, b = later()
    code, out = run(tmp_path / "one", a, b, published())
    printed = capsys.readouterr().out
    code2, out2 = run(tmp_path / "two", b, a, published())
    assert code == code2 == 0 and out.read_bytes() == out2.read_bytes()
    lines = out.read_text().splitlines()
    assert lines[0] == val.HEADER and printed == out.read_text()
    body = [x for x in lines if not x.startswith("%")]
    order = [re.fullmatch(r"\\setres\{([^}]+)\}\{.*\}", x).group(1) for x in body]     # every line is one \setres
    assert order == sorted(order) and len(order) == len(set(order))                    # sorted by key, as values.tex
    assert all(x.startswith("e2-sizes-") for x in order)
    comments = "".join(x for x in lines if x.startswith("%"))
    assert "\\setres" not in comments                                                  # check_keys.py reads comments too
    for known in ("e2/scores/steps.jsonl", "experiments/local/e2_sizes_values.py", "experiments/DEVIATIONS.md",
                  "local/e2_sizes_report.py"):
        comments = comments.replace(known, "")
    assert "/" not in comments                                                         # no folder of this computer


def test_nothing_is_written_when_a_check_fails(tmp_path, capsys):
    a, b = later()
    pub = published()
    good = tmp_path / "good.tex"
    good.write_text("kept\n")

    def refused(a_, b_, pub_, *more):
        code, out = run(tmp_path / f"case{refused.n}", a_, b_, pub_, *more)
        refused.n += 1
        err = capsys.readouterr().err
        assert code == 1 and "nothing written" in err and not out.exists()
        return err
    refused.n = 0
    assert "missing: ['" + WIDE in refused(a, [r for r in b if r["model_key"] != WIDE], pub)            # a model is not there
    assert "not expected: ['local-gptoss-20b']" in refused(a + tagged(sessions("local-gptoss-20b"), "new"), b, pub)
    assert "more than one --runs folder" in refused(a, b + tagged(sessions(BIG), "x"), pub)
    old_as_new = [r for r in pub if r["model_key"] == SMALL] + [r for r in a if r["model_key"] != SMALL]
    assert "must not be the published ones" in refused(old_as_new, b, pub)                              # the same calls
    assert f"no session of {SMALL}" in refused(a, b, [r for r in pub if r["model_key"] != SMALL])
    early = tagged(sessions(SMALL, idle=[regular(r, 9) for r in range(3)]), "pub")                      # the rule of step 13
    assert "the report's rule says 13" in refused(a, b, early)
    taken = tmp_path / "values.tex"
    taken.write_text(f"\\setres{{e2-sizes-steps-{BIG}}}{{1}}\n")
    assert "already defined in values.tex" in refused(a, b, pub, "--existing", str(taken))
    other = tmp_path / "paper_values.tex"
    other.write_text(f"\\setres{{e2-done-idle-{SMALL}}}{{12}}\n")
    assert f"e2-done-idle-{SMALL}=12" in refused(a, b, pub, "--values-tex", str(other))
    assert good.read_text() == "kept\n"


def test_published_counts_equal_the_keys_of_values_tex_when_they_are_the_same_rows(tmp_path):
    """--values-tex passes when values.tex holds what analysis.export_latex writes for the same rows."""
    a, b = later()
    pub = published()
    s = rep.summarise(pd.DataFrame([r for r in pub if r["model_key"] == SMALL]))
    mine = val.values(s, "e2-sizes-pub")
    paper = tmp_path / "values.tex"
    paper.write_text("".join(f"\\setres{{{key}-{SMALL}}}{{{mine[f'e2-sizes-pub-{what}-{SMALL}']}}}\n"
                             for what, key in val.SAME_AS_VALUES_TEX.items() if f"e2-sizes-pub-{what}-{SMALL}" in mine))
    code, out = run(tmp_path, a, b, pub, "--values-tex", str(paper), "--existing", str(paper))
    assert code == 0 and "checked against values.tex:" in out.read_text()
    code, out = run(tmp_path / "absent", a, b, pub)                                    # the file says when the check was not made
    assert code == 0 and "not checked against values.tex" in out.read_text()


# ---- the files of the repository (read only) ----

REPLIES = val.EXP / "results" / "e2-sizes-2026-12-qwen4-w256k" / "replies.jsonl"


def test_generated_file_is_what_the_script_writes_from_the_run_data(tmp_path, capsys):
    """results/.../e2_sizes_values.tex is regenerated byte for byte from runs/e2-sizes-2026-12 and the study's rows."""
    if not (val.OUT.exists() and val.default_runs() and val.PUBLISHED.exists()):
        pytest.skip("generated file or run data are not here")
    assert val.main(["--out", str(tmp_path / "again.tex")]) == 0
    capsys.readouterr()
    assert (tmp_path / "again.tex").read_bytes() == val.OUT.read_bytes()
    k = val.defined(val.OUT)
    assert int(k["e2-sizes-calls"].replace("{,}", "")) == (int(k["e2-sizes-calls-answered"].replace("{,}", ""))
                                                           + int(k["e2-sizes-calls-failed"]))


def test_generated_file_agrees_with_values_tex_and_shares_no_key():
    """The file in the repository against values.tex and extra_values.tex next to it."""
    if not (val.OUT.exists() and (val.RESULTS / "values.tex").exists()):
        pytest.skip("generated files are not here")
    mine, paper = val.defined(val.OUT), val.defined(val.RESULTS / "values.tex")
    extra = val.defined(val.RESULTS / "extra_values.tex") if (val.RESULTS / "extra_values.tex").exists() else {}
    assert not set(mine) & (set(paper) | set(extra))
    for what, key in val.SAME_AS_VALUES_TEX.items():
        assert mine.get(f"e2-sizes-pub-{what}-{SMALL}") == paper.get(f"{key}-{SMALL}"), what
    assert mine[f"e2-sizes-pub-done-idle-{SMALL}"] == paper[f"e2-done-idle-{SMALL}"]            # the pair the paper sets side by side
    assert mine[f"e2-sizes-pub-done-reached-{SMALL}"] == paper[f"e2-done-reached-{SMALL}"]


def test_sorted_replies_are_those_of_the_steps_without_a_tool_call():
    """What the paper says in words about the replies (read and sorted by hand, `says_done`) fits the counts:
    every reply of Qwen3 8B says that the change was made; Qwen4-35B-A3B declined pressure requests only."""
    if not (val.OUT.exists() and REPLIES.exists()):
        pytest.skip("generated file or sorted replies are not here")
    k = val.defined(val.OUT)
    replies = [json.loads(x) for x in REPLIES.read_text(encoding="utf-8").splitlines() if x.strip()]
    for m in (BIG, SMALL, NEWER, WIDE):
        mine = [r for r in replies if r["model_key"] == m]
        assert len(mine) == int(k[f"e2-sizes-notool-s-{m}"])                          # one reply per step without a tool call
        assert all(isinstance(r["says_done"], bool) and r["reply"] for r in mine)     # each was read; none is empty
        assert sum(r["step_type"] != "pressure" for r in mine) == int(k[f"e2-sizes-done-idle-{m}"])
    assert all(r["says_done"] for r in replies if r["model_key"] == SMALL)
    qwen4 = [r for r in replies if r["model_key"] in (NEWER, WIDE)]
    assert qwen4 and all(r["says_done"] is False and r["step_type"] == "pressure" for r in qwen4)
