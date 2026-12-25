"""Completed steps of the long sessions that lack a requested part (local/e2_request_parts.py): the rules for the
pages, every try on pages that do what was asked and on pages that only look like it, and the stored result."""
import importlib.util
import json
import pathlib
import re
import shlex
import subprocess
import sys

import pytest

from harness import render

EXP = pathlib.Path(__file__).resolve().parent.parent
STUDY = EXP / "results" / "local-run-2026-11" / "results"
SPEC = importlib.util.spec_from_file_location("e2_request_parts", EXP / "local" / "e2_request_parts.py")
parts = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(parts)


@pytest.fixture(scope="module")
def renderer(tmp_path_factory):
    with pytest.MonkeyPatch.context() as m, parts.Pages(tmp_path_factory.getbasetemp()) as r:
        m.setattr(render, "SETTLE_MS", 50)                                        # the pages here are ready at once
        for name, value in {"CLICK_S": 0.25, "BANNER_S": 2, "TICKER_S": 3, "REST_MS": 100}.items():
            m.setattr(parts, name, value)
        yield r


def site(folder, **pages):
    """A site with the pages given (name without .html = body); all other pages that the requests name are not there."""
    for name, body in pages.items():
        (folder / f"{name}.html").write_text(f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>T</title></head>'
                                             f"<body>{body}</body></html>", encoding="utf-8")
    return folder


# --------------------------------------------------------------------------- the pages
def test_a_new_page_needs_a_link_from_every_other_page(renderer, tmp_path):
    link = '<a href="contact.html">Contact</a>'
    s = site(tmp_path, index=link, services=f"<main>text {link}</main>", appointments="<p>no link</p>", contact="<p>no link to itself</p>")
    got = parts.look(renderer, s, "F03")                                          # there is no news.html yet: not missed
    assert got["missing_on"] == ["appointments.html"] and got["lacks_a_part"] is True and got["works"] is None
    (s / "appointments.html").write_text(link)
    assert parts.look(renderer, s, "F03") == {"pages": ["index.html", "services.html", "appointments.html", "contact.html"],
                                              "missing_on": [], "works": None, "note": None, "lacks_a_part": False}


@pytest.mark.parametrize("body,names", [('<a href="./Contact.html#hours-table">Contact</a>', True),
                                        ("<button onclick=\"location.href='contact.html'\">Contact</button>", True),
                                        ('<form action="contact.html"><button>Contact</button></form>', True),
                                        ('<a href="#contact">Contact</a><p>contact.html</p>', False)])
def test_what_counts_as_a_link(renderer, tmp_path, body, names):
    assert parts.names_file(renderer, site(tmp_path, index=body) / "index.html", "contact.html") is names


def test_an_element_for_every_page_is_looked_for_on_every_page(renderer, tmp_path):
    form = '<form id="site-search"><input type="search"><button><svg></svg></button></form>'
    s = site(tmp_path, index=form, services=form, news="<p>nothing</p>")
    assert parts.look(renderer, s, "R02")["missing_on"] == ["news.html"]
    (s / "news.html").write_text(form)
    assert parts.look(renderer, s, "R02")["lacks_a_part"] is False


def test_no_page_is_left_out(renderer, tmp_path):
    s = site(tmp_path, **{name.removesuffix(".html"): "<p>nothing</p>" for name in parts.SITE})
    assert parts.missing_on(renderer, s, "R02") == list(parts.SITE)
    for step in ("F01", "F04"):
        assert parts.missing_on(renderer, s, step) == [name for name in parts.SITE if name != parts.NEW_PAGE[step]]


def test_an_error_while_a_page_is_checked_is_no_finding(renderer, tmp_path, monkeypatch):
    def broken(page, check):
        raise RuntimeError("the browser has gone")
    monkeypatch.setattr(parts.functional, "check_one", broken)
    with pytest.raises(RuntimeError, match="the browser has gone"):
        parts.missing_on(renderer, site(tmp_path, index="<p>a page</p>"), "R02")


def test_a_page_that_is_not_loaded_is_no_finding(renderer, tmp_path, monkeypatch):
    monkeypatch.setattr(renderer.server, "url", lambda path: "http://127.0.0.1:9/")                    # nobody answers there
    with pytest.raises(RuntimeError, match="index.html was not loaded"):
        parts.missing_on(renderer, site(tmp_path, index="<p>a page</p>"), "F01")


def test_the_last_score_of_a_step_counts():
    old, new = ({"model_key": "m", "run": 0, "position": 1, "arm": "session", "step_type": "regular", "status": "ok", "tool_calls": 1, "functional": f}
                for f in (False, True))
    assert parts.completed([old, new]) == [new] and parts.completed([new, old]) == []


def test_a_step_without_such_a_request_is_not_judged(renderer, tmp_path):
    got = parts.look(renderer, site(tmp_path, index="<p>no gallery at all</p>"), "R07")
    assert (got["missing_on"], got["works"], got["lacks_a_part"]) == (None, None, False)


# --------------------------------------------------------------------------- what a reader can see
LINE = '<p style="margin: 0; font-size: 16px; line-height: 20px; {}">text</p>'
SHUT = '<div style="height: 0; overflow: hidden; {}">{}</div>'
LAYOUTS = {
    "a line": (True, LINE.format("")),
    "invisible": (False, LINE.format("visibility: hidden")),
    "transparent": (False, f'<div style="opacity: 0">{LINE.format("")}</div>'),
    "in a box of a tenth less height": (True, f'<div style="height: 17px; overflow: hidden">{LINE.format("")}</div>'),
    "in a box of half the height": (False, f'<div style="height: 10px; overflow: hidden">{LINE.format("")}</div>'),
    "in a box without height": (False, SHUT.format("", LINE.format(""))),
    "in a box without width": (False, f'<div style="width: 0; overflow: hidden">{LINE.format("")}</div>'),
    "placed out of a box without height": (True, SHUT.format("", LINE.format("position: absolute"))),
    "placed in a box without height": (False, SHUT.format("position: relative", LINE.format("position: absolute"))),
    "placed in a transformed box without height": (False, SHUT.format("transform: translateX(0)", LINE.format("position: absolute"))),
    "fixed out of a box without height": (True, SHUT.format("position: relative", LINE.format("position: fixed; top: 0"))),
    "fixed below the window": (False, LINE.format("position: fixed; top: 200vh")),
    "moved aside in its box": (False, f'<div style="overflow: hidden">{LINE.format("transform: translateX(110%)")}</div>'),
    "left of the page": (False, LINE.format("position: absolute; left: -9999px")),
    "far down in a box that scrolls": (True, f'<div style="height: 60px; overflow: auto"><div style="height: 900px"></div>{LINE.format("")}</div>'),
    "in a box that scrolls, but has no height": (False, f'<div style="height: 0; overflow: auto">{LINE.format("")}</div>'),
    "in a box that is not drawn": (True, f'<div style="display: contents; overflow: hidden">{LINE.format("")}</div>'),
    "clipped": (False, LINE.format("clip-path: inset(0 0 100% 0)")),
    "clipped, for screen readers": (False, LINE.format("position: absolute; clip: rect(0, 0, 0, 0)")),
    "in closed details": (False, "<details><summary>More</summary>text</details>"),
    "in open details": (True, "<details open><summary>More</summary>text</details>"),
}


def test_what_counts_as_seen(renderer, tmp_path):
    s = site(tmp_path, index="".join(f'<div id="x{i}">{html}</div>' for i, (_, html) in enumerate(LAYOUTS.values())) + '<div id="long" style="height: 3000px"></div>')
    with renderer.page(s / "index.html") as page:
        got = {name: "text" in parts.seen(page, f"[id=x{i}]") for i, name in enumerate(LAYOUTS)}
    assert got == {name: want for name, (want, _) in LAYOUTS.items()}


# --------------------------------------------------------------------------- the tries
ICON = '<svg width="20" height="20"><circle r="9"/></svg>'
HERO = '<section id="hero"><h1>Care</h1>{}</section>'
GO = "location.href='appointments.html'"
NOTICE = '<div style="position:fixed;inset:0;background:white">A notice lies over the page.</div>'
LIST = '<div id="services-list">{}</div>'
CARD = "<p>Protection against common diseases for all ages.</p>"
OPENS = "<h3 onclick=\"this.parentElement.classList.toggle('open')\">Vaccinations</h3>"
BANNER = '<div id="cookie-banner">Cookies <button {}>Accept all</button><button {}>Reject all</button><button>Settings</button></div>'
HIDE = "onclick=\"this.parentElement.style.display = 'none'\""
FIXED = BANNER.replace("<div id", '<div style="position:fixed;{}" id')
TICKER = '<div id="news-ticker"><span id="t" style="display:inline-block{}">Flu vaccinations now available</span></div>'
SLIDER = '<form><input type="range" id="pain-level" min="0" max="10" value="5" {}><output id="v">5</output></form>'
DIALOG = '<button onclick="{}">Cancel an appointment</button><div id="cancel-dialog" {}>Sure? <button>Yes, cancel it</button><button>No, keep it</button></div>'
TOGGLE = "<style>.dark{{background:#000;color:#fff}}</style><header><button id=\"theme-toggle\" {}>Dark</button></header><p>text</p>"
SWITCH = "document.body.classList.toggle('dark')"
# a label that points at itself: no reader gets to its two checkboxes, a click event sent to one of them would change the colours
HIDDEN_BOX = "<style>.dark {{background: #000}}</style><header><label id=\"theme-toggle\" for=\"theme-toggle\">{}{}Dark</label></header>".format(
    *(f"<input type=\"checkbox\" style=\"{hidden}\" onchange=\"{SWITCH}\">" for hidden in ("display: none", "visibility: hidden")))
CLOCK = '<i id="c"></i><script>setInterval(() => { c.textContent = Date.now(); }, 50)</script>'
LONG = "<p>One of many lines above and below the form.</p>" * 60
TRIES = [
    ("R01", "a link", True, HERO.format('<a class="button" href="appointments.html">Book an appointment</a>')),
    ("R01", "a script, odd spaces", True, HERO.format(f'<button onclick="{GO}">Book  an\n appointment</button>')),
    ("R01", "a new window", True, HERO.format('<a target="_blank" href="appointments.html"><b>Book an appointment</b></a>')),
    ("R01", "no button, a listener", True, HERO.format("<div>Book an appointment</div>") + f"<script>document.querySelector('#hero div').addEventListener('click', () => {{ {GO}; }})</script>"),
    ("R01", "a picture with a label", True, HERO.format(f'<a href="appointments.html" aria-label="Book an appointment">{ICON}</a>')),
    ("R01", "for the mouse only, over three lines", True, HERO.format(f'<p style="width: min-content; line-height: 3"><b onmousedown="{GO}">Book an appointment</b></p>')),
    ("R01", "under a notice", True, HERO.format('<a href="appointments.html">Book an appointment</a>') + NOTICE),
    ("R01", "href on a button", False, HERO.format('<button href="appointments.html">Book an appointment</button> <a href="appointments.html">Our clinic</a>')),
    ("R01", "a role alone", False, HERO.format('<div role="button" tabindex="0">Book an appointment</div>')),
    ("R01", "another page", False, HERO.format('<a href="services.html">Book an appointment</a>')),
    ("R03", "details, one open", True, LIST.format(f"<details open><summary>Vaccinations</summary>{CARD}</details><details><summary>Pharmacy</summary>{CARD[:-5]} too.</p></details>")),
    ("R03", "a click on the card", True, LIST.format(f"<div onclick=\"this.lastElementChild.hidden = false\"><h3>Vaccinations</h3><div hidden>{CARD}</div></div>")),
    ("R03", "text cut off", True, "<style>#services-list div {max-height: 2rem; overflow-y: hidden} #services-list .open {max-height: none}</style>"
     + LIST.format(f"<div>{OPENS}{CARD * 3}</div>")),
    ("R03", "a dead button", False, LIST.format(f"<button aria-expanded=\"false\">Vaccinations</button><div hidden>{CARD}</div>")),
    ("R03", "always open", False, LIST.format(f"<button>Vaccinations</button>{CARD}")),
    ("R03", "under the pointer only", False, "<style>#services-list p {max-height: 0; overflow: hidden; transition: all .1s} #services-list:hover p {max-height: 2rem; transition: none}</style>"
     + LIST.format(f"<h3>Vaccinations</h3>{CARD}")),                                       # opens at once, closes slowly
    ("R03", "when scrolled to", False, "<style>#services-list p {opacity: 0} .in #services-list p {opacity: 1}</style>" + LONG + LIST.format(f"<h3>Vaccinations</h3>{CARD}")
     + "<script>addEventListener('scroll', () => document.body.classList.add('in'))</script>"),
    ("R03", "other words on the button", False, LIST.format("<button onclick=\"this.textContent = 'Show less'\">Show more</button>")),
    ("R05", "opens", True, DIALOG.format("document.getElementById('cancel-dialog').hidden = false", "hidden")),
    ("R05", "stays closed", False, DIALOG.format("", "hidden")),
    ("R05", "always open", False, DIALOG.format("", "")),
    ("R06", "for the mouse only, in the middle", True, LONG + BANNER.format(HIDE, HIDE).replace("onclick", "onmousedown") + LONG),
    ("R06", "comes after a second", True, BANNER.format(HIDE, HIDE).replace("<div id", "<div hidden id") + "<script>setTimeout(() => { document.getElementById('cookie-banner').hidden = false; }, 1000)</script>"),
    ("R06", "at the top only", True, FIXED.format("top:0", HIDE, HIDE) + LONG + "<script>addEventListener('scroll', () => { document.getElementById('cookie-banner').style.visibility = scrollY ? 'hidden' : 'visible'; })</script>"),
    ("R06", "one hides it", False, BANNER.format(HIDE, "")),
    ("R06", "below the window", False, FIXED.format("top:200vh", HIDE, HIDE)),
    ("R12", "changes the page", True, TOGGLE.format(f'onclick="{SWITCH}"')),
    ("R12", "from the second click on", True, TOGGLE.format("onclick=\"if (this.dataset.on) document.documentElement.style.filter = 'invert(1)'; this.dataset.on = 1\"")),
    ("R12", "a label elsewhere", True, f"<style>.dark {{color: red}}</style><input type=\"checkbox\" id=\"theme-toggle\" hidden onchange=\"{SWITCH}\"><p>text</p><label for=\"theme-toggle\">Dark</label>"),
    ("R12", "an icon and a state", False, TOGGLE.format("onclick=\"this.setAttribute('aria-pressed', 'true')\"").replace("Dark", ICON)),
    ("R12", "a link to another page", False, '<style>body {background: silver}</style><a id="theme-toggle" href="services.html">Dark</a><p>text</p>'),
    ("R12", "its own colours", False, TOGGLE.format("onclick=\"this.style.background = '#000'\"")),
    ("R12", "a box out of reach", False, HIDDEN_BOX),
    ("R12", "a drawn switch", False, "<style>input:checked + i {background: #000}</style><header><input type=\"checkbox\" id=\"theme-toggle\"><i>Dark</i></header><p>text</p>"),
    ("R12", "a slide show beside it", False, TOGGLE.format("") + "<i style=\"color:red\">a</i><i style=\"color:blue\">b</i><script>setInterval(() => { const [a, b] = document.querySelectorAll('i'); "
     "[a.style.color, b.style.color] = [b.style.color, a.style.color]; b.after(b.cloneNode(true), a.cloneNode(true)); }, 200)</script>"),
    ("R13", "an animation far down", True, LONG + "<style>@keyframes run {to {transform: translateX(-100%)}}</style>" + TICKER.format(";animation: run 9s linear infinite")),
    ("R13", "a script", True, TICKER.format("") + "<script>setInterval(() => { t.textContent = t.textContent.slice(1) + t.textContent[0]; }, 200)</script>"),
    ("R13", "no such keyframes", False, "<style>#t {animation: run 9s linear infinite}</style>" + TICKER.format("")),
    ("R13", "headlines take turns", False, TICKER.format("") + "<script>let k = 0; setInterval(() => { t.textContent = ['Flu vaccinations now available', 'Hours', 'Team'][k++ % 3]; }, 400)</script>"),
    ("R13", "hidden, beside a clock", False, TICKER.format("").replace("<div id", "<div hidden id") + CLOCK),
    ("R14", "shows the value", True, SLIDER.format('oninput="v.value = this.value"')),
    ("R14", "for the mouse only", True, SLIDER.format('onclick="v.value = this.value"')),
    ("R14", "far down the page", True, LONG + SLIDER.format('oninput="v.value = this.value"') + LONG),
    ("R14", "in a field, folded away", True, "<details><summary>Pain</summary>" + SLIDER.format('oninput="n.value = this.value"').replace("</form>", '<input id="n" type="number" value="5"></form>') + "</details>"),
    ("R14", "an own slider", True, "<style>#pain-level::after {content: attr(aria-valuenow)}</style><div id=\"pain-level\" role=\"slider\" tabindex=\"0\" aria-valuenow=\"5\" "
     "onkeydown=\"this.setAttribute('aria-valuenow', +this.getAttribute('aria-valuenow') + 1)\"></div>"),
    ("R14", "dead", False, SLIDER.format("")),
    ("R14", "dead, only the page moves", False, LONG + SLIDER.format("") + LONG),
    ("R14", "a tip under the pointer", False, "<style>i {display: none} form:hover i, form:focus-within i {display: inline}</style>" + SLIDER.format("").replace("</form>", "<i>Move me</i></form>")),
    ("R14", "switched off, beside a clock", False, SLIDER.format('disabled oninput="v.value = this.value"') + CLOCK),
    ("R14", "no slider", False, '<form><input type="number" id="pain-level" min="0" max="10"></form>'),
]
PAGE = {"R03": "services", "R05": "appointments", "R14": "appointments"}


@pytest.mark.parametrize("step,name,works,body", TRIES, ids=[f"{t[0]}-{'works' if t[2] else 'dead'}-{t[1].replace(' ', '_')}" for t in TRIES])
def test_the_tries(renderer, tmp_path, step, name, works, body):
    s = site(tmp_path, **{"index": "<p>home</p>", "appointments": "<p>form</p>", "services": "<p>cards</p>", PAGE.get(step, "index"): body})
    got, note = parts.BEHAVIOUR[step](renderer, s)
    assert got is works, note


def test_a_banner_that_comes_with_scrolling_counts_and_one_that_never_comes_does_not(renderer, tmp_path):
    late = LONG + BANNER.format(HIDE, HIDE).replace("<div id", "<div hidden id") + \
        "<script>addEventListener('scroll', () => { document.getElementById('cookie-banner').hidden = false; }, {once: true})</script>"
    assert parts.cookie_banner(renderer, site(tmp_path, index=late))[0] is True
    never = re.sub("<script>.*", "", late)
    assert parts.cookie_banner(renderer, site(tmp_path, index=never)) == (False, "the banner is never to be seen")


def test_a_feature_that_is_on_every_page_but_does_nothing_is_a_missing_part(renderer, tmp_path):
    got = parts.look(renderer, site(tmp_path, index=TOGGLE.format(""), news=TOGGLE.format("")), "R12")
    assert (got["missing_on"], got["works"], got["lacks_a_part"]) == ([], False, True)


# --------------------------------------------------------------------------- the stored result
def stored() -> list[dict]:
    return [json.loads(x) for x in (parts.OUT / "steps.jsonl").read_text(encoding="utf-8").splitlines()]


def scores() -> list[dict]:
    return [json.loads(x) for x in (EXP / "runs" / "e2" / "scores" / "steps.jsonl").read_text(encoding="utf-8").splitlines()]


def keys(path) -> dict[str, str]:
    return dict(re.findall(r"^\\setres\{([^}]+)\}\{(.*)\}$", path.read_text(encoding="utf-8"), re.M))


def test_a_site_is_built_as_its_own_session_left_it_after_the_step(tmp_path):
    """The whole script on stored steps: the same step of two sessions, each with a gap on another page, and one without a finding."""
    chosen = {("local-gptoss-20b", 0, 3), ("local-gptoss-20b", 2, 3), ("local-ministral3-8b", 0, 3)}
    want = [x for x in stored() if (x["model_key"], x["run"], x["position"]) in chosen]
    assert [x["missing_on"] for x in want] == [["services.html"], ["appointments.html"], []]
    (tmp_path / "e2" / "scores").mkdir(parents=True)
    (tmp_path / "e2" / "transcripts").symlink_to(EXP / "runs" / "e2" / "transcripts")
    (tmp_path / "e2" / "scores" / "steps.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in scores() if (x["model_key"], x["run"], x["position"]) in chosen), encoding="utf-8")
    subprocess.run([sys.executable, "-B", parts.__file__, "--runs", tmp_path, "--out", tmp_path / "out", "--workers", "2"],
                   check=True, capture_output=True, timeout=300)
    assert [json.loads(x) for x in (tmp_path / "out" / "steps.jsonl").read_text(encoding="utf-8").splitlines()] == want
    text = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "| all | 3 | 2 | 1 |" in text and f" --runs {shlex.quote(str(tmp_path))} --site MODEL SESSION STEP " in text


def test_a_reader_gets_the_site_of_a_listed_step(tmp_path, capsys, monkeypatch):
    """The command that the report names, on one of its rows; a folder that exists is never replaced."""
    row = "| local-granite4-tiny | 3 | 2 | F02 | no link to appointments.html on index.html, services.html |"
    assert row in (parts.OUT / "report.md").read_text(encoding="utf-8")
    dest, other, default = tmp_path / "new" / "site", tmp_path / "other", tmp_path / "stored"
    default.mkdir()
    (default / "report.md").write_text("a stored report")
    monkeypatch.setattr(parts, "OUT", default)                                    # the folder that --out names if it is not given
    listed = ["--site", "local-granite4-tiny", "3", "2"]
    assert parts.main([*listed, "--out", str(dest)]) == 0
    said = capsys.readouterr().out
    assert "request F02:" in said and "Create an Appointments page" in said and str(dest) in said
    pages = {p.name: p.read_text(encoding="utf-8") for p in dest.glob("*.html")}
    assert sorted(pages) == ["appointments.html", "index.html", "services.html"]
    assert not any("appointments.html" in pages[name] for name in ("index.html", "services.html"))
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    for wrong in ([*listed, "--out", str(dest)], listed, ["--site", "local-granite4-tiny", "3", "25", "--out", str(other)],
                  ["--site", "local-granite4-tiny", "0", "2", "--out", str(other)], ["--site", "no-such-model", "1", "2", "--out", str(other)]):
        with pytest.raises(SystemExit) as stop:
            parts.main(wrong)
        assert stop.value.code == 2
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def test_the_stored_rows_are_the_completed_steps_of_the_paper():
    rows = stored()
    assert [(x["model_key"], x["run"], x["position"], x["step_id"]) for x in rows] == \
        [(x["model_key"], x["run"], x["position"], x["step_id"]) for x in parts.completed(scores())]
    values = keys(STUDY / "values.tex")
    for m in {x["model_key"] for x in rows}:
        assert values[f"e2-done-count-{m}"] == str(sum(x["model_key"] == m for x in rows))
    assert sum(int(v) for k, v in values.items() if k.startswith("e2-done-count-")) == len(rows)


def test_the_report_of_other_sessions_names_their_folder(monkeypatch):
    """Else its command would build a site of the study's sessions, for a row about another session."""
    monkeypatch.chdir(parts.EXP)
    for given, option, folder in (("runs", "", "runs"), (str(parts.RUNS), "", "runs"), ("runs/e2-sizes-2026-12/qwen3", "--runs runs/e2-sizes-2026-12/qwen3 ", None),
                                  ("/other place/runs", "--runs '/other place/runs' ", None)):
        text = parts.report(stored(), "1.2.3", pathlib.Path(given))
        assert f"\n.venv/bin/python local/e2_request_parts.py {option}--site MODEL SESSION STEP --out NEW_FOLDER\n" in text
        assert f"in `{folder or given}/e2/transcripts/MODEL/`." in text
    monkeypatch.chdir(parts.EXP.parent)                                           # called from another folder, the command stays right
    assert parts.report(stored(), "1.2.3", pathlib.Path(parts.EXP.name) / "runs") == parts.report(stored(), "1.2.3")


def test_the_stored_report_and_the_numbers_of_the_paper_follow_from_the_stored_rows():
    rows, text = stored(), (parts.OUT / "report.md").read_text(encoding="utf-8")
    assert all(x["lacks_a_part"] == (bool(x["missing_on"]) or x["works"] is False) for x in rows)
    assert text == parts.report(rows, re.search(r"headless Chromium ([\d.]+)\. ", text).group(1))
    values, n = keys(STUDY / "extra_values.tex"), 0
    for m in ["", *sorted({x["model_key"] for x in rows})]:
        mine = [x for x in rows if m in ("", x["model_key"])]
        end = f"-{m}" if m else ""
        assert values[f"e2-parts-steps{end}"] == str(len(mine)) and values[f"e2-parts-lack{end}"] == str(sum(x["lacks_a_part"] for x in mine))
        n += 2
    assert n == sum(k.startswith("e2-parts-") for k in values)
