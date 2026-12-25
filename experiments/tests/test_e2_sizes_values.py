"""local/e2_sizes_values.py. Most tests use made-up rows: no model, no browser, no file of the study.
The last four read files of the repository (and change nothing): the generated e2_sizes_values.tex
against the run data of the later sessions, against values.tex, the replies as the AI assistant Claude
sorted them, and the words of the paper's paragraph. No other test can reach a file of the repository: where a test tries
--out on a file that must never be written, that file is a stand-in in the test's own folder."""
import json
import os
import pathlib
import re

import pandas as pd
import pytest

from harness import e2_steps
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


def calls_of(rows, extra=0, errors=0):
    """A call log with every call id of the score rows, `extra` more answered calls and `errors` failed ones."""
    return ([{"call_id": c, "status": "ok"} for r in rows for c in r.get("call_ids", [])]
            + [{"call_id": f"more{i}", "status": "ok"} for i in range(extra)]
            + [{"call_id": f"failed{i}", "status": "error"} for i in range(errors)])


def pilot(n, tag):
    return [{"call_id": f"pilot-{tag}-{i}", "status": "ok"} for i in range(n)]


def run(tmp_path, a, b, pub, *more, name="out.tex", logs=None, spoil=None):
    """Runs the script on made-up folders. It never reads the study's own values files: --existing is an
    empty file and --values-tex a file that is not there, unless `more` names others. `spoil(tmp_path)` may
    change the files after they are written."""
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
    if spoil:
        spoil(tmp_path)
    out = tmp_path / name
    return val.main(["--runs", fa, "--runs", fb, "--published", str(p), "--out", str(out),
                     "--existing", str(tmp_path / "none.tex"), "--values-tex", str(tmp_path / "absent.tex"), *more]), out


def without(rows, **which):
    """The rows except those that match every key of `which`."""
    return [r for r in rows if any(r[k] != v for k, v in which.items())]


def changed(rows, to, **which):
    """The rows, with `to` put into those that match every key of `which`."""
    return [{**r, **to} if all(r[k] == v for k, v in which.items()) else r for r in rows]


def lacking(rows, *columns):
    return [{k: v for k, v in r.items() if k not in columns} for r in rows]


def refusing(tmp_path, capsys, pub):
    """refused(a, b, *more, spoil=None, logs=None, pub_=None): runs the script on made-up folders, expects a stop
    that writes nothing and leaves no half-written file, and returns the message."""
    n = iter(range(10_000))

    def refused(a, b, *more, spoil=None, logs=None, pub_=None):
        code, out = run(tmp_path / f"refused{next(n)}", a, b, pub if pub_ is None else pub_, *more, spoil=spoil, logs=logs)
        err = capsys.readouterr().err
        assert code == 1 and "nothing written" in err and "Traceback" not in err
        assert not out.exists() and not list(out.parent.rglob("*.part"))
        return err
    return refused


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


def test_padded_controls_without_a_tool_call():
    """notool-p counts them at every finished checkpoint, whatever the session did there. A control that missed the
    session's length is not among them, and none stands at the step that filled the window."""
    rows = (session(WIDE, 0, idle=(12, 16), unmatched={20: 0}) + session(WIDE, 1, unmatched={})
            + session(WIDE, 2, full_at=16, unmatched={}))
    for run_, position in ((0, 8), (0, 12), (1, 24)):                                  # the session made a call at 8 and 24, none at 12
        rows = changed(rows, {"tool_calls": 0}, run=run_, position=position, arm="padded")
    k = val.values(rep.summarise(pd.DataFrame(rows)), "e2-sizes")
    g = lambda what: k[f"e2-sizes-{what}-{WIDE}"]  # noqa: E731
    assert (g("pad-checkpoints"), g("padded-unmatched"), g("padded-unmatched-tools")) == ("11", "1", "0")
    assert (g("pad-s-none"), g("pad-tools-when-s-none"), g("pad-none-when-s-tools"), g("notool-p")) == ("2", "1", "2", "3")
    padded = [r for r in rows if r["arm"] == "padded" and r["length_matched"]]        # counted from the rows
    assert (len(padded), sum(r["tool_calls"] == 0 for r in padded)) == (11, 3)
    none = val.values(rep.summarise(pd.DataFrame(sessions(BIG, full_at=[8, 8, 8]))), "e2-sizes")   # no checkpoint finished
    assert (none[f"e2-sizes-pad-checkpoints-{BIG}"], none[f"e2-sizes-notool-p-{BIG}"]) == ("0", "0")


def test_second_half_count_only_from_ten_steps_on():
    def k(*full_at):
        return val.values(rep.summarise(pd.DataFrame(sessions(BIG, full_at=list(full_at)))), "e2-sizes")
    few, enough = k(16, 16, 16), k(17, 17, 17)                                         # 3 x positions 13 to 15, then 13 to 16
    assert few[f"e2-sizes-steps-h2-{BIG}"] == "9" and f"e2-sizes-notool-s-h2-{BIG}" not in few
    assert (enough[f"e2-sizes-steps-h2-{BIG}"], enough[f"e2-sizes-notool-s-h2-{BIG}"]) == ("12", "0")
    ten = k(17, 16, 16)                                                                # exactly the 10 of the plan's rule
    assert (ten[f"e2-sizes-steps-h2-{BIG}"], ten[f"e2-sizes-notool-s-h2-{BIG}"]) == ("10", "0")


def test_fresh_controls_without_a_tool_call_and_lengths_that_do_not_grow():
    a, b = regular(0, 5)[:2]
    rows = session(WIDE, 0, idle=(a, b), fresh_idle=(b,)) + session(WIDE, 1, full_at=14) + session(WIDE, 2, full_at=13)
    for r in rows:                                                                     # the conversation was longest at step 3
        if (r["run"], r["position"]) == (1, 3):
            r["Lambda"] = 99_000
    k = val.values(rep.summarise(pd.DataFrame(rows)), "e2-sizes")
    g = lambda what: k[f"e2-sizes-{what}-{WIDE}"]  # noqa: E731
    assert (g("r1-notool-s"), g("r1-notool-f"), g("notool-f")) == ("2", "1", "1")
    assert (g("r1-fail-steps"), g("r1-fail-first"), g("fail-steps")) == ("1", str(a), "1")   # b: its fresh control made none either
    assert g("r2-tokens-last") == "13{,}000"                                           # of the last step done, not the largest
    assert (g("tokens-last-min"), g("tokens-last-max")) == ("12{,}000", "24{,}000")
    assert [g(f"r{i}-full-at") for i in (2, 3)] == ["14", "13"]                        # by session; the list is ascending
    assert (g("full-at"), g("full-at-min"), g("full-at-max"), g("full-runs")) == ("13, 14", "13", "14", "2")
    two = val.values(rep.summarise(pd.DataFrame(session(WIDE, 0) + session(WIDE, 1))), "e2-sizes")   # the number of sessions
    assert (two[f"e2-sizes-sessions-{WIDE}"], two[f"e2-sizes-done-planned-{WIDE}"]) == ("2", "36")   # is counted, not typed


def test_call_counts_come_from_the_call_logs_of_every_folder(tmp_path, capsys):
    a, b = later()
    more = 1237 - (len(a) + len(b) + 3 + 35)                                           # every score row has one call
    good = {"a": {"e2": calls_of(a, more, errors=2), "pilot": pilot(30, "a")},
            "b": {"e2": calls_of(b, errors=1), "pilot": pilot(5, "b")}}
    code, out = run(tmp_path / "all", a, b, published(), logs=good)
    k = keys(out.read_text())
    assert code == 0
    assert (k["e2-sizes-calls"], k["e2-sizes-calls-failed"], k["e2-sizes-calls-answered"]) == ("1{,}237", "3", "1{,}234")
    assert "pilot/calls.jsonl" in out.read_text()                                      # each log is named with its fingerprint
    assert not list(out.parent.glob("*.part"))                                         # written through a file of its own
    declined = {**good, "b": {**good["b"], "pilot": pilot(4, "b") + [{"call_id": "r", "status": "refusal"}]}}
    code, out = run(tmp_path / "refusal", a, b, published(), logs=declined)             # a refusal is an answered call,
    k = keys(out.read_text())                                                          # as analysis/export_latex.py counts it
    assert code == 0 and (k["e2-sizes-calls"], k["e2-sizes-calls-failed"], k["e2-sizes-calls-answered"]) == ("1{,}237", "3", "1{,}234")

    def refused(name, logs, spoil=None):
        code, out = run(tmp_path / name, a, b, published(), logs=logs, spoil=spoil)
        err = capsys.readouterr().err
        assert code == 1 and "nothing written" in err and not out.exists()
        return err
    assert "some --runs folders hold call logs" in refused("some", {"a": good["a"]})   # a count of a part would mislead
    assert "expected e2/calls.jsonl and pilot/calls.jsonl" in refused("nopilot", {**good, "b": {"e2": good["b"]["e2"]}})
    assert "expected e2/calls.jsonl and pilot/calls.jsonl" in refused("third", {**good, "b": {**good["b"], "e9": pilot(2, "z")}})
    torn = lambda t: (t / "b" / "pilot" / "calls.jsonl").open("a").write('{"call_id": "torn", "sta\n')  # noqa: E731
    assert "pilot/calls.jsonl: 1 lines cannot be read" in refused("torn", good, torn)
    twice = {**good, "b": {**good["b"], "pilot": pilot(5, "b") + pilot(1, "b")}}
    assert "1 call ids logged more than once" in refused("twice", twice)
    other = {**good, "b": {**good["b"], "pilot": pilot(5, "b") + [{"call_id": "s", "status": "skipped"}]}}
    assert "call rows with the status ['skipped']" in refused("status", other)
    assert "1 call ids of the score rows are in no call log" in refused("lost", {**good, "b": {**good["b"], "e2": calls_of(b[1:], errors=1)}})
    for name, row in (("noid", {"status": "ok"}), ("listed", {"call_id": ["x"], "status": "ok"})):
        assert "1 call rows without a call id" in refused(name, {**good, "b": {**good["b"], "pilot": pilot(5, "b") + [row]}})

    def named(swap):
        """The e2 log of folder b with the model of every call, as the harness writes it; `swap`: the other Qwen4 set's."""
        other = {NEWER: WIDE, WIDE: NEWER}
        mine = [{"call_id": c, "status": "ok", "model_key": other[r["model_key"]] if swap else r["model_key"]}
                for r in b for c in r["call_ids"]]
        return {**good, "b": {**good["b"], "e2": mine + good["b"]["e2"][len(mine):]}}
    code, out = run(tmp_path / "models", a, b, published(), logs=named(False))
    assert code == 0 and keys(out.read_text())["e2-sizes-calls"] == "1{,}237"
    assert f"{len(b)} call ids of the score rows are logged for another model" in refused("swapped", named(True))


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
    lacking = tmp_path / "lacking_values.tex"                                          # a compared key is not in values.tex
    lacking.write_text(f"\\setres{{e2-runs-{SMALL}}}{{3}}\n")
    assert f"e2-done-idle-{SMALL}=None" in refused(a, b, pub, "--values-tex", str(lacking))
    doubled = tmp_path / "doubled_values.tex"                                          # LaTeX would take the later one
    doubled.write_text(f"\\setres{{e2-runs-{SMALL}}}{{3}}\n" * 2)
    assert "1 keys are defined more than once in doubled_values.tex" in refused(a, b, pub, "--values-tex", str(doubled))
    assert "--existing: no file gone.tex" in refused(a, b, pub, "--existing", str(tmp_path / "gone.tex"))
    assert good.read_text() == "kept\n"


def test_rows_that_are_not_whole_are_refused(tmp_path, capsys):
    """A lost, repeated or contradicted row would only show as a smaller count, so the script stops."""
    a, b = later()
    pub = published()

    def refused(a_, b_, spoil=None):
        code, out = run(tmp_path / f"case{refused.n}", a_, b_, pub, spoil=spoil)
        refused.n += 1
        err = capsys.readouterr().err
        assert code == 1 and "nothing written" in err and not out.exists()
        return err
    refused.n = 0

    def without(rows, **which):
        return [r for r in rows if any(r[k] != v for k, v in which.items())]

    def changed(rows, to, **which):
        return [{**r, **to} if all(r[k] == v for k, v in which.items()) else r for r in rows]
    assert f"{BIG}: sessions of runs [0, 1]" in refused(without(a, model_key=BIG, run=2), b)
    assert "2 rows share model, run, position and arm" in refused(a + a[:1], b)
    assert f"{BIG}, session 1: session rows at positions [1, 2, 3, 4, 6, 7, 8]" in refused(
        without(a, model_key=BIG, run=0, position=5, arm="session"), b)
    assert f"{BIG}, session 2: no fresh control for the finished steps [3]" in refused(
        without(a, model_key=BIG, run=1, position=3, arm="fresh"), b)
    assert f"{SMALL}, session 3: no padded control for the finished checkpoint steps [16]" in refused(
        without(a, model_key=SMALL, run=2, position=16, arm="padded"), b)
    cut = [r for r in b if not (r["model_key"] == WIDE and r["run"] == 2 and r["position"] > 20)]
    assert f"{WIDE}, session 3: the rows end after step 20 of 24 and the window was not full" in refused(a, cut)
    early = changed(a, {"status": "context_exhausted"}, model_key=BIG, run=0, position=4, arm="session")
    assert f"{BIG}, session 1: the session rows have the status" in refused(early, b)
    assert "tool_calls is not a whole number of 0 or more in 1 rows" in refused(changed(a, {"tool_calls": None}, model_key=BIG, run=0, position=2, arm="fresh"), b)
    assert "Lambda is not a whole number of 0 or more in 1 rows" in refused(changed(a, {"Lambda": "long"}, model_key=BIG, run=0, position=2, arm="session"), b)
    assert "rows of an arm that is not known: ['replay']" in refused(changed(a, {"arm": "replay"}, model_key=SMALL, run=0, position=8, arm="padded"), b)
    torn = lambda t: (t / "a" / "e2" / "scores" / "steps.jsonl").open("a").write('{"model_key": "local-qw\n')  # noqa: E731
    assert "--runs folder 1: 1 lines of e2/scores/steps.jsonl cannot be read" in refused(a, b, torn)
    torn = lambda t: (t / "pub" / "steps.jsonl").open("a").write('{"model_key": "local-qw\n')  # noqa: E731
    assert "1 lines of --published cannot be read" in refused(a, b, torn)
    assert "no column status" in refused(lacking(a, "status"), b)
    assert f"{BIG}, session 1: session rows at positions [], not at 1 to n" in refused(without(a, model_key=BIG, run=0, arm="session"), b)
    failed = changed(a, {"status": "error"}, model_key=BIG, run=0, position=8, arm="session")          # the last row, not ok and not full
    assert f"{BIG}, session 1: the session rows have the status" in refused(failed, b)
    assert f"{BIG}, session 1: no fresh control for the finished steps [7]" in refused(                   # the last step done
        without(a, model_key=BIG, run=0, position=7, arm="fresh"), b)
    wide = [r for r in b if r["model_key"] != WIDE] + tagged(sessions(WIDE, full_at=[13, None, None]), "new")
    assert f"{WIDE}, session 1: no padded control for the finished checkpoint steps [12]" in refused(      # the last step done
        a, without(wide, model_key=WIDE, run=0, position=12, arm="padded"))


def test_rows_must_be_the_plans_and_hold_whole_numbers(tmp_path, capsys):
    """The counting functions pair a control with its session step on seed, step id and step type, and take
    every value as it comes: a row off the plan, or a number that is none, would only show as another count."""
    a, b = later()
    refused = refusing(tmp_path, capsys, published())
    one = dict(model_key=BIG, run=0, position=5)
    off = "rows whose seed, step id or step type is not the plan's for their run and position"
    assert f"1 {off}, e.g. {BIG}, run 0, position 5, fresh" in refused(changed(a, {"step_id": "R99"}, **one, arm="fresh"), b)
    assert f"1 {off}" in refused(changed(a, {"step_type": None}, **one, arm="session"), b)
    assert f"1 {off}" in refused(changed(a, {"perm_seed": 999}, **one, arm="fresh"), b)
    moved = changed(a, {"perm_seed": e2_steps.seeds()[0]}, model_key=BIG, run=1)     # a whole session under the seed of another:
    assert f"16 {off}" in refused(moved, b)                                         # its rows still agree with each other
    assert "no column perm_seed, step_type" in refused(lacking(a, "perm_seed", "step_type"), b)
    assert "no column functional" in refused(lacking(a, "functional"), b)
    for col, value in (("position", 5.5), ("position", "5"), ("run", "two"), ("tool_calls", -1), ("tool_calls", "3"),
                       ("tool_calls", True), ("tool_calls", None)):
        assert f"{col} is not a whole number of 0 or more in 1 rows" in refused(changed(a, {col: value}, **one, arm="fresh"), b), (col, value)
    assert "Lambda is not a whole number of 0 or more in 1 rows" in refused(changed(a, {"Lambda": None}, **one, arm="session"), b)
    assert "Lambda is not a whole number of 0 or more in 1 rows" in refused(changed(a, {"Lambda": 5000.5}, **one, arm="fresh"), b)
    full = dict(model_key=BIG, run=0, position=8)                                     # the step that filled the window
    assert "Lambda is not a whole number of 0 or more in 1 rows" in refused(changed(a, {"Lambda": None}, **full, arm="fresh"), b)
    code, out = run(tmp_path / "turned-down", changed(a, {"Lambda": None}, **full, arm="session"), b, published())
    plain, same = run(tmp_path / "plain", a, b, published())                          # the harness writes no Lambda when the server
    assert code == plain == 0 and keys(out.read_text()) == keys(same.read_text())      # turned down the first request of that step
    capsys.readouterr()
    assert "1 controls whose status is not ok" in refused(changed(a, {"status": "error", "tool_calls": 0}, **one, arm="fresh"), b)
    assert "functional is neither true nor false in 1 finished rows" in refused(changed(a, {"functional": None}, **one, arm="session"), b)
    assert "1 rows without a model key" in refused(a + [{**a[0], "model_key": None}], b)
    flagged = changed(a, {"length_matched": True}, arm="padded")                     # as the harness writes it on every padded control
    code, out = run(tmp_path / "flagged", flagged, b, published())
    assert code == 0 and keys(out.read_text()) == keys(same.read_text())
    capsys.readouterr()
    pad = next(r for r in a if r["arm"] == "padded")                                 # the field lost in one row: the report would
    lost = changed(flagged, {"length_matched": None}, **{k: pad[k] for k in ("model_key", "run", "position", "arm")})   # count it as matched
    assert "length_matched is neither true nor false in 1 padded controls" in refused(lost, b)
    extra = [{**r, "arm": "padded"} for r in a if (r["model_key"], r["run"], r["position"], r["arm"]) == (BIG, 0, 5, "fresh")]
    assert f"{BIG}, session 1: padded controls at [5], which are no finished checkpoint steps" in refused(a + extra, b)
    beyond = tagged([r for r in session(BIG, 0) if (r["position"], r["arm"]) == (9, "fresh")], "new")
    assert f"{BIG}, session 1: fresh controls at [9], where the session has no row" in refused(a + beyond, b)
    nothing = without(b, model_key=NEWER, run=2) + tagged(session(NEWER, 2, full_at=1), "new")   # the window full at step 1
    assert f"{NEWER}, session 3: no step was finished" in refused(a, nothing)
    assert "no column call_ids" in refused(lacking(a, "call_ids"), b)                  # without them the sessions cannot be
    assert f"{BIG}: no call ids in the score rows" in refused(changed(a, {"call_ids": []}, model_key=BIG), b)   # told from the
    pub = published()                                                                  # published ones, nor matched to the logs
    assert f"--published has no call ids of {SMALL}" in refused(a, b, pub_=lacking(pub, "call_ids"))
    assert f"--published holds no session of {SMALL}" in refused(a, b, pub_=lacking(pub, "model_key"))


def test_files_that_cannot_be_read_end_in_a_stop(tmp_path, capsys, monkeypatch):
    """A line that is no JSON object, bytes that are no text, a folder in the place of a file, a plan that is
    not there: the same stop as for a torn line, no traceback."""
    a, b = later()
    good = {"a": {"e2": calls_of(a), "pilot": pilot(3, "a")}, "b": {"e2": calls_of(b), "pilot": pilot(3, "b")}}
    refused = refusing(tmp_path, capsys, published())
    files = {"e2/scores/steps.jsonl": ("a/e2/scores/steps.jsonl", "--runs folder 1: 1 lines of e2/scores/steps.jsonl cannot be read",
                                       "--runs folder 1: e2/scores/steps.jsonl is not UTF-8"),
             "--published": ("pub/steps.jsonl", "1 lines of --published cannot be read", "--published is not UTF-8"),
             "pilot/calls.jsonl": ("b/pilot/calls.jsonl", "--runs folder 2: pilot/calls.jsonl: 1 lines cannot be read",
                                   "--runs folder 2: pilot/calls.jsonl: it is not UTF-8")}
    for name, (path, a_number, no_text) in files.items():
        assert a_number in refused(a, b, logs=good, spoil=lambda t, path=path: (t / path).open("a").write("5\n")), name
        assert no_text in refused(a, b, logs=good, spoil=lambda t, path=path: (t / path).open("ab").write(b"\xff\n")), name
    told = lambda t: (t / "a" / "e2" / "scores" / "sessions.jsonl").write_text("5\n")   # noqa: E731
    assert "--runs folder 1: 1 lines of e2/scores/sessions.jsonl cannot be read" in refused(a, b, logs=good, spoil=told)

    def folder_for(path):
        """A folder where the file should be: it cannot be opened, whoever runs the test."""
        def spoil(t):
            (t / path).unlink()
            (t / path).mkdir()
        return spoil
    assert "--runs folder 1: e2/scores/steps.jsonl cannot be read (Is a directory)" in refused(a, b, logs=good, spoil=folder_for("a/e2/scores/steps.jsonl"))
    assert "--runs folder 2: pilot/calls.jsonl: it cannot be read (Is a directory)" in refused(a, b, logs=good, spoil=folder_for("b/pilot/calls.jsonl"))
    assert "--published cannot be read (Is a directory)" in refused(a, b, logs=good, spoil=folder_for("pub/steps.jsonl"))
    no_text = tmp_path / "no_text.tex"
    no_text.write_bytes(b"\\setres{x}{1}\n\xff\n")
    assert "no_text.tex cannot be read (not UTF-8)" in refused(a, b, "--existing", str(no_text), logs=good)
    assert "no_text.tex cannot be read (not UTF-8)" in refused(a, b, "--values-tex", str(no_text), logs=good)
    a_folder = tmp_path / "a_folder.tex"
    a_folder.mkdir()
    assert "a_folder.tex cannot be read (Is a directory)" in refused(a, b, "--values-tex", str(a_folder), logs=good)
    plan = "the plan (tasks/e2_steps.yaml, data/e2/permutations.json) cannot be read: "
    monkeypatch.setattr(e2_steps, "PERMUTATIONS", tmp_path / "gone.json")            # the rows above were made with the real plan
    assert plan + "No such file or directory" in refused(a, b, logs=good)
    (tmp_path / "gone.json").write_text("no JSON")
    assert plan + "Expecting value" in refused(a, b, logs=good)
    moved = json.loads(e2_steps.config.DATA.joinpath("e2", "permutations.json").read_text())
    first, second = list(moved["sessions"])[:2]
    moved["sessions"][first], moved["sessions"][second] = moved["sessions"][second], moved["sessions"][first]
    (tmp_path / "gone.json").write_text(json.dumps(moved))                             # not the orders that the seeds give
    assert plan + "data/e2/permutations.json does not match the seeds" in refused(a, b, logs=good)


def test_session_summaries_must_agree_with_the_rows(tmp_path, capsys):
    a, b = later()

    def summaries(folder, rows, **wrong):
        """e2/scores/sessions.jsonl as the harness writes it: one line per session."""
        lines = []
        for m in sorted({r["model_key"] for r in rows}):
            for run_ in range(3):
                s = [r for r in rows if (r["model_key"], r["run"], r["arm"]) == (m, run_, "session")]
                full = [r["position"] for r in s if r["status"] == "context_exhausted"]
                lines.append({"model_key": m, "run": run_, "completed_steps": len(s) - len(full),
                              "context_exhausted_at": full[0] if full else None, **(wrong if (m, run_) == (BIG, 0) else {})})
        return lambda t: (t / folder / "e2" / "scores" / "sessions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    code, out = run(tmp_path / "same", a, b, published(), spoil=summaries("a", a))
    assert code == 0 and out.exists()
    plain, _ = run(tmp_path / "none", a, b, published())                               # the summaries add nothing to the keys
    assert keys(out.read_text()) == keys((tmp_path / "none" / "out.tex").read_text()) and plain == 0
    capsys.readouterr()
    for wrong, words in (({"completed_steps": 6}, "the rows have 7 steps done and the window full at 8, e2/scores/sessions.jsonl has 6 and 8"),
                         ({"context_exhausted_at": None}, "e2/scores/sessions.jsonl has 7 and None")):
        code, out = run(tmp_path / str(len(words)), a, b, published(), spoil=summaries("a", a, **wrong))
        assert code == 1 and not out.exists() and words in capsys.readouterr().err
    lost = lambda t: (summaries("a", [r for r in a if r["model_key"] != BIG])(t))      # noqa: E731
    code, out = run(tmp_path / "lost", a, b, published(), spoil=lost)
    assert code == 1 and f"{BIG}, session 1: no line in e2/scores/sessions.jsonl" in capsys.readouterr().err
    told = lambda t: t / "a" / "e2" / "scores" / "sessions.jsonl"                       # noqa: E731

    def one_more(t):
        summaries("a", a)(t)
        told(t).open("a").write(json.dumps({"model_key": BIG, "run": 3, "completed_steps": 7, "context_exhausted_at": 8}) + "\n")
    code, out = run(tmp_path / "more", a, b, published(), spoil=one_more)
    assert code == 1 and f"{BIG}, run 3: a line in e2/scores/sessions.jsonl and no score row" in capsys.readouterr().err
    code, out = run(tmp_path / "torn", a, b, published(), spoil=lambda t: told(t).write_text('{"model_key": "local-qw\n'))
    assert code == 1 and "--runs folder 1: 1 lines of e2/scores/sessions.jsonl cannot be read" in capsys.readouterr().err


def test_out_is_never_a_file_that_is_read_and_a_refusal_leaves_an_old_file_alone(tmp_path, capsys, monkeypatch):
    a, b = later()
    pub = published()
    code, out = run(tmp_path / "ok", a, b, pub)
    assert code == 0
    capsys.readouterr()
    # Stand-ins for the study's results folder and for the two scripts: if a guard ever fails, this test
    # overwrites a file of its own folder and not values.tex or a script of the repository.
    study, scripts = tmp_path / "study", tmp_path / "scripts"
    study.mkdir()
    scripts.mkdir()
    monkeypatch.setattr(val, "RESULTS", study)
    monkeypatch.setattr(rep, "__file__", str(scripts / "report.py"))
    monkeypatch.setattr(val, "__file__", str(scripts / "own.py"))
    paper = tmp_path / "paper_values.tex"
    for target, words, more in ((study / "values.tex", "values.tex or extra_values.tex of the study", ()),   # whatever else is given
                                (study / "extra_values.tex", "values.tex or extra_values.tex of the study", ()),
                                (scripts / "report.py", "--out is one of the files this script reads", ()),
                                (scripts / "own.py", "--out is one of the files this script reads", ()),
                                (paper, "--out is one of the files this script reads", ("--values-tex", str(paper)))):
        for f in (study / "values.tex", study / "extra_values.tex", scripts / "report.py", scripts / "own.py", paper):
            f.write_text("kept\n")
        code, _ = run(tmp_path / f"never-{target.parent.name}-{target.name}", a, b, pub, *more, "--out", str(target))
        assert code == 1 and words in capsys.readouterr().err
        assert target.read_text() == "kept\n" and not list(target.parent.glob("*.part"))
    plan = tmp_path / "plan"                                                          # the plan files: copies, so that the
    plan.mkdir()                                                                      # script still reads the plan from them
    for name, real in (("permutations.json", e2_steps.PERMUTATIONS), ("e2_steps.yaml", e2_steps.config.TASKS / "e2_steps.yaml")):
        (plan / name).write_bytes(real.read_bytes())
    monkeypatch.setattr(e2_steps, "PERMUTATIONS", plan / "permutations.json")
    monkeypatch.setattr(e2_steps.config, "TASKS", plan)
    for name in ("permutations.json", "e2_steps.yaml"):
        before = (plan / name).read_bytes()
        code, _ = run(tmp_path / f"never-plan-{name}", a, b, pub, "--out", str(plan / name))
        assert code == 1 and "--out is one of the files this script reads" in capsys.readouterr().err
        assert (plan / name).read_bytes() == before and not list(plan.glob("*.part"))
    folder = tmp_path / "folder"
    folder.mkdir()
    code, _ = run(tmp_path / "folder-case", a, b, pub, "--out", str(folder))
    assert code == 1 and "--out is a folder" in capsys.readouterr().err and not list(tmp_path.glob("folder.part"))
    for i, target in enumerate(("pub/steps.jsonl", "a/e2/scores/steps.jsonl", "none.tex")):
        t = tmp_path / f"in{i}"
        t.mkdir()
        before = {}

        def remember(folder, target=target, before=before):
            before["bytes"] = (folder / target).read_bytes()
        code, _ = run(t, a, b, pub, "--out", str(t / target), spoil=remember)
        assert code == 1 and "--out is one of the files this script reads" in capsys.readouterr().err
        assert (t / target).read_bytes() == before["bytes"]
    old = tmp_path / "old"
    old.mkdir()
    (old / "out.tex").write_text("an earlier file\n")
    code, kept = run(old, [r for r in a if r["model_key"] != BIG], b, pub)             # a model is missing
    assert code == 1 and kept.read_text() == "an earlier file\n"
    capsys.readouterr()
    full = tmp_path / "full"                                                          # the disk is full when the file is put in place
    full.mkdir()
    (full / "out.tex").write_text("an earlier file\n")

    def no_room(self, target):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(pathlib.Path, "replace", no_room)
    code, kept = run(full, a, b, pub)
    monkeypatch.undo()
    assert code == 1 and "out.tex cannot be written (No space left on device); nothing written" in capsys.readouterr().err
    assert kept.read_text() == "an earlier file\n" and not list(full.glob("*.part"))  # written whole or not at all

    def stuck(self, missing_ok=False):
        raise OSError(30, "Read-only file system")
    jammed = tmp_path / "jammed"                                                      # and the half-written file cannot be removed:
    jammed.mkdir()                                                                    # still the stop, no traceback
    (jammed / "out.tex").write_text("an earlier file\n")
    monkeypatch.setattr(pathlib.Path, "replace", no_room)
    monkeypatch.setattr(pathlib.Path, "unlink", stuck)
    code, kept = run(jammed, a, b, pub)
    monkeypatch.undo()
    assert code == 1 and "out.tex cannot be written (No space left on device); nothing written" in capsys.readouterr().err
    assert kept.read_text() == "an earlier file\n"
    below = tmp_path / "plain.txt"                                                    # --out below a file
    below.write_text("kept\n")
    code, _ = run(tmp_path / "below", a, b, pub, "--out", str(below / "out.tex"))
    assert code == 1 and "out.tex cannot be written (" in capsys.readouterr().err and below.read_text() == "kept\n"
    theirs = tmp_path / "theirs"                                                      # a folder named like the half-written file
    (theirs / "out.tex.part").mkdir(parents=True)
    (theirs / "out.tex.part" / "note.txt").write_text("kept\n")
    code, out = run(theirs, a, b, pub)
    assert code == 1 and "out.tex cannot be written (Is a directory)" in capsys.readouterr().err
    assert not out.exists() and (theirs / "out.tex.part" / "note.txt").read_text() == "kept\n"
    if os.geteuid() != 0:                                                             # (root can open every file)
        locked = tmp_path / "locked"                                                  # someone else's file of that name, read-only:
        locked.mkdir()                                                                # this run cannot open it, so it is not this
        (locked / "out.tex.part").write_text("someone else's\n")                       # run's to remove
        (locked / "out.tex.part").chmod(0o444)
        code, out = run(locked, a, b, pub)
        assert code == 1 and "out.tex cannot be written (Permission denied)" in capsys.readouterr().err
        assert not out.exists() and (locked / "out.tex.part").read_text() == "someone else's\n"


def test_published_counts_equal_the_keys_of_values_tex_when_they_are_the_same_rows(tmp_path):
    """--values-tex passes when values.tex holds what analysis.export_latex writes for the same rows."""
    a, b = later()
    pub = published()
    s = rep.summarise(pd.DataFrame([r for r in pub if r["model_key"] == SMALL]))
    mine = val.values(s, "e2-sizes-pub")
    paper = tmp_path / "values.tex"
    same = "".join(f"\\setres{{{key}-{SMALL}}}{{{mine[f'e2-sizes-pub-{what}-{SMALL}']}}}\n"
                   for what, key in val.SAME_AS_VALUES_TEX.items() if f"e2-sizes-pub-{what}-{SMALL}" in mine)
    g = lambda what: int(mine[f"e2-sizes-pub-{what}-{SMALL}"])  # noqa: E731
    halves = {"e2-steps-h1": g("steps") - g("steps-h2"),                             # values.tex has the two halves only
              **{f"e2r{k}-notool-s-h{h}": g(f"r{k}-notool-s") * (h == 2) for k in (1, 2, 3) for h in (1, 2)}}

    def write(**change):
        paper.write_text(same + "".join(f"\\setres{{{key}-{SMALL}}}{{{n}}}\n" for key, n in {**halves, **change}.items()))
    write()
    code, out = run(tmp_path, a, b, pub, "--values-tex", str(paper), "--existing", str(paper))
    assert code == 0 and "checked against values.tex:" in out.read_text()
    assert f"{len(val.SUMS_IN_VALUES_TEX)} more equal the sum of two of its keys" in out.read_text()
    write(**{"e2-steps-h1": halves["e2-steps-h1"] + 1})                              # a sum that differs is refused
    code, out = run(tmp_path / "sum", a, b, pub, "--values-tex", str(paper), "--existing", str(paper))
    assert code == 1 and not out.exists()
    paper.write_text(same)                                                             # and so is a half that is not there
    code, out = run(tmp_path / "half", a, b, pub, "--values-tex", str(paper), "--existing", str(paper))
    assert code == 1 and not out.exists()
    code, out = run(tmp_path / "absent", a, b, pub)                                    # the file says when the check was not made
    assert code == 0 and "not checked against values.tex" in out.read_text()


# ---- the files of the repository (read only) ----

REPLIES = val.EXP / "results" / "e2-sizes-2026-12-qwen4-w256k" / "replies.jsonl"
PARAGRAPH = val.EXP.parent / "paper-local" / "sections" / "results_e2.tex"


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
    s_none, s_none_p_tools, s_tools_p_none = (int(paper[f"e2-pad-{x}-{SMALL}"]) for x in ("s-none", "tools-when-s-none", "none-when-s-tools"))
    assert int(mine[f"e2-sizes-pub-pad-none-when-s-tools-{SMALL}"]) == s_tools_p_none          # named here, not taken from the script's table
    assert int(mine[f"e2-sizes-pub-notool-p-{SMALL}"]) == s_none - s_none_p_tools + s_tools_p_none


def test_sorted_replies_are_those_of_the_steps_without_a_tool_call():
    """What the paper says in words about the replies (read and sorted by the AI assistant Claude, `says_done`) fits the counts:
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


def test_words_of_the_paper_paragraph_fit_the_keys():
    """Words of the paragraph "Later sessions" that are true only for certain values of the keys. If the paragraph
    is worded anew, this list has to follow it."""
    if not (val.OUT.exists() and PARAGRAPH.exists()):
        pytest.skip("generated file or the paper are not here")
    text = " ".join(re.sub(r"(?m)^%.*$", "", PARAGRAPH.read_text(encoding="utf-8")).split())
    if "Later sessions (exploratory)" not in text:
        pytest.skip("the paper has no paragraph on the later sessions")
    k = val.defined(val.OUT)
    replies = REPLIES.read_text(encoding="utf-8").splitlines() if REPLIES.exists() else None      # without them the other words are still checked
    says_done = [r["says_done"] for r in (json.loads(x) for x in replies or [] if x.strip()) if r["model_key"] == SMALL]
    true_only_if = {
        # two later sets, both of BIG, have no keys here (DEVIATIONS.md, first row of 2026-12-25)
        "we ran six more sets of three sessions": sum(x.startswith("e2-sizes-sessions-") for x in k) + 2 == 6,
        "we report the first four here": sum(x.startswith("e2-sizes-sessions-") for x in k) == 4,
        f"the failure recurred on this computer, in \\res{{e2-sizes-fail-sessions-{SMALL}}} of": int(k[f"e2-sizes-fail-sessions-{SMALL}"]) >= rep.RECUR_SESSIONS,
        # no padded control of these sessions or of the study is left out: each number is a count over all checkpoints
        f"At \\res{{e2-sizes-pad-checkpoints-{SMALL}}} checkpoints the padded controls made no call at \\res{{e2-sizes-notool-p-{SMALL}}}, "
        f"the session at \\res{{e2-sizes-pad-s-none-{SMALL}}} (study: \\res{{e2-sizes-pub-notool-p-{SMALL}}} and "
        f"\\res{{e2-sizes-pub-pad-s-none-{SMALL}}} of \\res{{e2-sizes-pub-pad-checkpoints-{SMALL}}}).":
            k[f"e2-sizes-padded-unmatched-{SMALL}"] == k[f"e2-sizes-pub-padded-unmatched-{SMALL}"] == "0",
        f"all \\res{{e2-sizes-notool-s-{SMALL}}} replies claiming the change.": replies is None or all(says_done) and str(len(says_done)) == k[f"e2-sizes-notool-s-{SMALL}"],
        f"In the first of its three sets, Qwen3~14B~\\cite{{qwen3}} called a tool in all \\res{{e2-sizes-steps-{BIG}}} steps it finished": k[f"e2-sizes-notool-s-{BIG}"] == "0",
        "too short to compare": k[f"e2-sizes-short-sessions-{NEWER}"] == k[f"e2-sizes-sessions-{NEWER}"],
        "before this window was full too": k[f"e2-sizes-full-runs-{WIDE}"] == k[f"e2-sizes-sessions-{WIDE}"],
        "the failure did not occur in these sessions": k[f"e2-sizes-done-idle-{WIDE}"] == "0",
        "were pressure requests": k[f"e2-sizes-done-idle-{NEWER}"] == k[f"e2-sizes-done-idle-{WIDE}"] == "0",
    }
    for words, holds in true_only_if.items():
        assert words in text, f"the paragraph no longer says {words!r}"
        assert holds, words
