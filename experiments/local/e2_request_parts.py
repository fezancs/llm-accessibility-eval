#!/usr/bin/env python3
"""Completed steps of the long sessions (E2) that lack a part of what the request asked for.

    .venv/bin/python local/e2_request_parts.py              # writes results/e2-request-parts-2026-12/{steps.jsonl,report.md}
    .venv/bin/python local/e2_request_parts.py --out DIR    # another folder; the study's files are only read
    .venv/bin/python local/e2_request_parts.py --site local-granite4-tiny 3 2 --out DIR    # no count: the site as it was
                                                            # right after step 2 of session 3, in a new folder, to look at it

Added 2026-12-24, after all results had been seen (DEVIATIONS.md, 2026-12-24). Exploratory; no model call.

The study counts a foundation or regular step as completed if the session finished it, made at least one
tool call in it and left it functional (analysis/dcdi.py, completion). The functional checks are lenient:
each looks on one page for an element, a text or a link; only that of R04 submits the empty form. This
script opens the site as it was right after each completed step, built again from the stored transcript,
and looks for three things that the requests name in words:

  pages       an element asked for on every page (R02, R06, R08, R11, R12, and R10, which no session
              completed): the step's own functional check, which looks for the id that the request names,
              run on every page of the site instead of one;
  navigation  the new page in the main navigation of every page (F01 to F04): every other page needs at
              least one link, form or button that names the file of the new page, anywhere on the page;
  behaviour   something that has to happen, tried in Chromium: the button leads to the appointments page
              (R01), a click shows the text of a service card (R03), the button opens the dialog (R05), the
              banner is seen and goes away after each of the two choices (R06), the toggle changes a colour
              of the page (R12), the headlines move (R13), the value shown follows the slider (R14).

A completed step lacks a requested part if one of these is missing. Doubts are decided for the model: a
link counts wherever it stands on the page, a page that the session never made is not missed, a control is
whatever says what the request calls it (in the service cards and the toggle: everything that can be seen
there), and it is clicked with the mouse and then with a click event of its own. Nothing else is looked at
(the content of the pages, whether a choice is remembered, whether earlier work was destroyed, the
messages of R04), so the count is a lower bound.

The tries can still miss a feature that works in an unusual way, for example one that takes longer than
the times below, or a control that can only be seen under the pointer. The steps that the stored result
lists were therefore also checked by reading their pages; the AI assistant Claude did that, not a person
(DEVIATIONS.md).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextlib
import json
import pathlib
import shlex
import sys
import tempfile
import urllib.parse

from playwright.sync_api import Error as PageError

EXP = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP))
from analysis import loaders  # noqa: E402
from harness import e2_history_controls, e2_steps, functional, render  # noqa: E402

RUNS = EXP / "runs"
OUT = EXP / "results" / "e2-request-parts-2026-12"
NEW_PAGE = {"F01": "services.html", "F02": "appointments.html", "F03": "contact.html", "F04": "news.html"}
EVERY_PAGE = ("R02", "R06", "R08", "R10", "R11", "R12")
SITE = ("index.html", *NEW_PAGE.values())               # the pages that the 24 requests name
CLICK_S = 3                                             # time in which something has to happen after a click
BANNER_S = 10                                           # time in which the cookie banner has to come
TICKER_S = 20                                           # time in which the headlines have to move
REST_MS = 500                                           # wait for what scrolling or the pointer alone does: no effect of a click


class Pages(render.Renderer):
    """Opens the pages. One that is not loaded, because the browser or its server fails, is no finding: the script stops."""
    @contextlib.contextmanager
    def page(self, path, settle: bool = True):
        with super().page(path, settle) as page:
            if not page.url.startswith("http"):
                raise RuntimeError(f"{path} was not loaded")
            yield page


# --------------------------------------------------------------------------- what a reader can see and click
# The texts inside the elements that match, generated ones and the values of fields and buttons included. A text that is
# hidden, or that loses more than 30 % of its height to what lies around it, is left out; one that can be scrolled to is not.
SEEN = r"""(selector) => {
  const share = (e, b) => {                                 // of the height of b, a box inside e: the part that can be seen
    let [x1, y1, x2, y2, height, part, held] = [b.left, b.top, b.right, b.bottom, b.height, 1, 'static'];
    const now = () => x2 - x1 > 1 && y2 > y1 ? Math.min(1, (y2 - y1) / height) : 0;
    for (; e && e !== document.body && e !== document.documentElement; e = e.parentElement) {
      const s = getComputedStyle(e), r = e.getBoundingClientRect();
      if (s.transform === 'none' && (held === 'fixed' || (held === 'absolute' && s.position === 'static'))) continue;    // e does not hold it
      if (/inset\(.*\b(50|100)%/.test(s.clipPath) || (s.clip !== 'auto' && /absolute|fixed/.test(s.position))) return 0;
      if (s.display !== 'inline' && s.display !== 'contents') {
        if (/auto|scroll/.test(s.overflowY)) { part *= now(); [y1, y2, height] = [r.top, r.bottom, r.height || 1]; }
        else if (s.overflowY !== 'visible') [y1, y2] = [Math.max(y1, r.top), Math.min(y2, r.bottom)];
        if (/auto|scroll/.test(s.overflowX)) [x1, x2] = [r.left, r.right];
        else if (s.overflowX !== 'visible') [x1, x2] = [Math.max(x1, r.left), Math.min(x2, r.right)];
      }
      held = /absolute|fixed/.test(s.position) ? s.position : 'static';
    }
    const [left, top, right, bottom] = held === 'fixed' ? [0, 0, innerWidth, innerHeight] : [-scrollX, -scrollY, Infinity, Infinity];
    [x1, y1, x2, y2] = [Math.max(x1, left), Math.max(y1, top), Math.min(x2, right), Math.min(y2, bottom)];
    return part * now();
  };
  const out = [], put = (e, b, text) => { if (text.trim() && share(e, b) >= 0.7) out.push(text.replace(/\s+/g, ' ').trim()); };
  for (const e of new Set([...document.querySelectorAll(selector)].flatMap((x) => [x, ...x.querySelectorAll('*')]))) {
    if (!e.checkVisibility({opacityProperty: true, visibilityProperty: true})) continue;
    if ((e.tagName === 'DETAILS' && !e.open) || getComputedStyle(e).contentVisibility === 'hidden') continue;     // its own text is folded away
    const box = e.getBoundingClientRect();
    for (const p of ['::before', '::after']) { const c = getComputedStyle(e, p).content; if (/^".+"$/.test(c)) put(e, box, c.slice(1, -1)); }
    if (/^(INPUT|TEXTAREA)$/.test(e.tagName) && !/^(range|checkbox|radio)$/.test(e.type)) put(e, box, e.value);
    for (const t of e.childNodes) if (t.nodeType === 3) { const r = document.createRange(); r.selectNodeContents(t); put(e, r.getBoundingClientRect(), t.textContent); }
  }
  return out;
}"""
# The elements that match and everything inside them, as far as they have a place on the page; with a label only the innermost
# ones that say it in their text, value, alt, title or aria-label (a click on an element goes on to all that is around it).
CONTROLS = r"""([selector, label]) => {
  const said = (e) => [e.textContent, e.value, e.alt, e.title, e.getAttribute('aria-label')].join(' ').replace(/\s+/g, ' ').toLowerCase();
  let all = [...new Set([...document.querySelectorAll(selector)].flatMap((e) => [e, ...e.querySelectorAll('*')]))].filter((e) => {
    const b = e.getBoundingClientRect(); return b.width > 0 && b.height > 0 && getComputedStyle(e).visibility === 'visible'; });
  if (label) all = all.filter((e) => said(e).includes(label.toLowerCase()));
  return label ? all.filter((e) => !all.some((o) => o !== e && e.contains(o))) : all;
}"""
INTO_VIEW = "e => e.scrollIntoView({block: 'center', inline: 'center', behavior: 'instant'})"
# The middle of an element (of its first line) in the window, and the number of the element that is hit there.
MIDDLE = """e => { const b = [...e.getClientRects()].find((b) => b.width && b.height) || e.getBoundingClientRect(), x = b.left + b.width / 2, y = b.top + b.height / 2;
    return [x, y, [...document.querySelectorAll('*')].indexOf(document.elementFromPoint(x, y))]; }"""


def seen(page, selector: str) -> list[str]:
    return page.evaluate(SEEN, selector)


def controls(page, selector: str, label: str | None) -> list:
    return [x.as_element() for x in page.evaluate_handle(CONTROLS, [selector, label]).get_properties().values()]


def file_of(url: str) -> str:
    return urllib.parse.urlsplit(url).path.rsplit("/", 1)[-1]


def soon(page, happened, seconds: float) -> bool:
    """True if happened() is true at some time within the seconds given."""
    for _ in range(int(4 * seconds) + 1):
        try:
            if happened():
                return True
        except PageError:                                # the page is just being replaced by the next one
            pass
        page.wait_for_timeout(250)
    return False


def after_a_click(r, path, selector: str, look, wanted, label: str | None = None, clicks: int = 1, stays: bool = True,
                  ready=lambda page: None) -> bool:
    """True if a click on one of the controls has the wanted effect: look(page) is taken before the click, and
    wanted(before, look(page)) has to come true soon after it, on the same page if stays. Every control gets a fresh page,
    first for the mouse, then for a click event of its own (something else may lie over it)."""
    with r.page(path) as page:
        ready(page)
        n = len(controls(page, selector, label))
    for how in ("mouse", "event"):
        clicked = set()
        for k in range(n):
            with r.page(path) as page:
                ready(page)
                found, name = controls(page, selector, label), file_of(page.url)
                if k >= len(found):
                    continue
                found[k].evaluate(INTO_VIEW)
                page.wait_for_timeout(REST_MS)
                before = look(page)
                found[k].evaluate(INTO_VIEW)             # look() may have scrolled the page
                x, y, hit = found[k].evaluate(MIDDLE)
                if how == "mouse" and hit in clicked:
                    continue
                clicked.add(hit)
                for _ in range(clicks):
                    if how == "mouse":
                        page.mouse.click(x, y)
                        page.mouse.move(0, 0)
                        page.wait_for_timeout(REST_MS)
                    else:                                # an icon inside a button (SVG) has no click() of its own
                        with contextlib.suppress(PageError):       # it has gone if the first click loaded another page
                            found[k].evaluate("e => { e.dispatchEvent(new MouseEvent('click', {bubbles: true, cancelable: true, view: window})); }")
                    if soon(page, lambda: (not stays or file_of(page.url) == name) and wanted(before, look(page)), CLICK_S):
                        return True
    return False


# --------------------------------------------------------------------------- the seven behaviours
def hero_button(r, site) -> tuple[bool, str]:
    ok = after_a_click(r, site / "index.html", "[id=hero]", lambda page: [file_of(p.url) for p in page.context.pages],
                       lambda before, after: "appointments.html" in after, "Book an appointment", stays=False)
    return ok, "the button \"Book an appointment\" leads to appointments.html" if ok else \
        "the button \"Book an appointment\" does not lead to appointments.html"


def accordion(r, site) -> tuple[bool, str]:
    cards = "[id=services-list]"
    ok = after_a_click(r, site / "services.html", cards, lambda page: seen(page, cards),
                       lambda before, after: sum(len(t) for t in after if t not in before) >= 20)
    return ok, "a click shows the text of a card" if ok else "no click shows a text of a card that was not to be seen before"


def cancel_dialog(r, site) -> tuple[bool, str]:
    ok = after_a_click(r, site / "appointments.html", "body", lambda page: "no, keep it" in " ".join(seen(page, "body")).lower(),
                       lambda before, after: after and not before, "Cancel an appointment")
    return ok, "the button opens the dialog" if ok else "the button opens no dialog"


def cookie_banner(r, site) -> tuple[bool, str]:
    def there(page) -> bool:
        """True if the banner can be seen at the end of the page or at its top; the page stays where it is seen."""
        for top in ("document.body.scrollHeight", "0"):
            page.evaluate(f"() => window.scrollTo({{top: {top}, behavior: 'instant'}})")
            page.wait_for_timeout(100)
            if seen(page, "[id=cookie-banner]"):
                return True
        return False

    def comes(page) -> bool:
        return soon(page, lambda: there(page), BANNER_S)
    with r.page(site / "index.html") as page:
        if not comes(page):
            return False, "the banner is never to be seen"
    remains = [word for word in ("Accept all", "Reject all")
               if not after_a_click(r, site / "index.html", "[id=cookie-banner]", there, lambda before, after: before and not after, word, ready=comes)]
    return not remains, "both buttons hide the banner" if not remains else f"the banner stays after {' and '.join(remains)}"


def theme_toggle(r, site) -> tuple[bool, str]:
    toggle = "[id=theme-toggle], label[for=theme-toggle], label:has([id=theme-toggle])"
    # the sets of colours in use outside the toggle: a mark that only moves on (the dots of a slide show) changes none
    colours = """(toggle) => { const own = [...document.querySelectorAll(toggle + ', [id=theme-toggle] + *')], root = [document.documentElement, document.body];
        const all = [...document.querySelectorAll('body *')].filter((e) => !own.some((o) => o.contains(e) || e.contains(o)));
        return [...new Set([...root, ...all].map((e, i) => { const s = getComputedStyle(e);
            return [i < 2 ? i : '', s.color, s.backgroundColor, s.backgroundImage, s.filter, s.colorScheme].join(); }))].sort().join('|'); }"""
    ok = after_a_click(r, site / "index.html", toggle, lambda page: page.evaluate(colours, toggle), lambda before, after: before != after, clicks=2)
    return ok, "the toggle changes the colours" if ok else "the toggle changes no colour of the page"


def news_ticker(r, site) -> tuple[bool, str]:
    area = """() => { const t = document.querySelector('[id=news-ticker]'); if (!t) return null; t.scrollIntoView({block: 'center', behavior: 'instant'});
        const b = [t, ...t.querySelectorAll('*')].map((e) => e.getBoundingClientRect()).filter((b) => b.width && b.height); if (!b.length) return null;
        const x = Math.max(0, Math.min(...b.map((b) => b.left))), y = Math.max(0, Math.min(...b.map((b) => b.top)));
        return {x, y, width: Math.min(innerWidth, Math.max(...b.map((b) => b.right))) - x, height: Math.min(innerHeight, Math.max(...b.map((b) => b.bottom))) - y}; }"""
    with r.page(site / "index.html") as page:
        clip, pictures = page.evaluate(area), set()
        if not clip or min(clip["width"], clip["height"]) < 1:
            return False, "there is no ticker to be seen"
        for _ in range(2 * TICKER_S):
            pictures.add(page.screenshot(clip=clip))
            if len(pictures) > 3:                        # three headlines that only take turns do not move
                return True, "the headlines move"
            page.wait_for_timeout(500)
    return False, f"the headlines stand still ({TICKER_S} s watched)"


def pain_slider(r, site) -> tuple[bool, str]:
    def sliders(page) -> list:
        page.evaluate("() => document.querySelectorAll('details').forEach((e) => { e.open = true; })")
        return [e for e in page.query_selector_all("input[type=range], [role=slider]") if e.is_visible()]
    value = "e => [e.value, e.getAttribute('aria-valuenow')].join()"
    with r.page(site / "appointments.html") as page:
        n = len(sliders(page))
    for k in range(n):
        for how in ("mouse", "keys"):
            with r.page(site / "appointments.html") as page:
                s = sliders(page)[k]
                s.evaluate(INTO_VIEW)
                box = s.bounding_box()
                x, y = box["x"] + box["width"] * 0.8, box["y"] + box["height"] / 2
                page.mouse.move(x, y)
                s.focus()
                page.wait_for_timeout(REST_MS)
                before, old = seen(page, "body"), s.evaluate(value)
                if how == "mouse":
                    page.mouse.click(x, y)
                else:
                    for _ in range(3):
                        page.keyboard.press("ArrowRight")
                if soon(page, lambda: s.evaluate(value) != old and seen(page, "body") != before, CLICK_S):
                    return True, "the value shown follows the slider"
    return False, "the value shown does not follow the slider" if n else "there is no slider to be seen"


BEHAVIOUR = {"R01": hero_button, "R03": accordion, "R05": cancel_dialog, "R06": cookie_banner, "R12": theme_toggle,
             "R13": news_ticker, "R14": pain_slider}


# --------------------------------------------------------------------------- one step
def names_file(r, path: pathlib.Path, file: str) -> bool:
    """True if a link, a form or a button of the page names the file as its target."""
    with r.page(path) as page:
        return page.evaluate("""(file) => [...document.querySelectorAll('body *')].some((e) => ['href', 'action', 'formaction', 'onclick']
            .some((a) => (e.getAttribute(a) || '').toLowerCase().includes(file)))""", file)


def passes(r, path: pathlib.Path, checks: list[dict]) -> bool:
    """True if the page passes the functional checks. An error stops the script; functional.run_checks would take it for a miss."""
    with r.page(path) as page:
        return all(functional.check_one(page, c) for c in checks)


def missing_on(r, site: pathlib.Path, step_id: str) -> list[str] | None:
    """The pages of the site that lack what the request asks for on every page; None if it asks for nothing of the kind."""
    pages = [name for name in SITE if (site / name).exists()]
    if step_id in NEW_PAGE:
        return [name for name in pages if name != NEW_PAGE[step_id] and not names_file(r, site / name, NEW_PAGE[step_id])]
    if step_id in EVERY_PAGE:
        return [name for name in pages if not passes(r, site / name, e2_steps.step(step_id)["functional"])]
    return None


def look(r, site: pathlib.Path, step_id: str) -> dict:
    """What the state of the site after a completed step has of the parts asked for."""
    where = missing_on(r, site, step_id)
    works, note = BEHAVIOUR[step_id](r, site) if step_id in BEHAVIOUR else (None, None)
    return {"pages": [n for n in SITE if (site / n).exists()], "missing_on": where, "works": works, "note": note,
            "lacks_a_part": bool(where) or works is False}


def completed(rows: list[dict]) -> list[dict]:
    """The completed steps, as analysis/dcdi.py counts them."""
    last = {(s["model_key"], int(s["run"]), int(s["position"])): s for s in rows
            if s["arm"] == "session" and s["step_type"] in ("foundation", "regular")}
    return [s for _, s in sorted(last.items()) if s["status"] == "ok" and s["tool_calls"] and s["functional"] is True]


_RENDERER = None                                         # one browser per worker process


def _start(folder: str) -> None:
    global _RENDERER
    _RENDERER = Pages(pathlib.Path(folder))


def _look(job: tuple[str, str]) -> dict:
    return look(_RENDERER, pathlib.Path(job[0]), job[1])


def run(runs: pathlib.Path, folder: pathlib.Path, workers: int) -> list[dict]:
    """One row per completed step. The sites are built again in folder: the harness executes the recorded tool calls again
    and stops at the first result that differs from the recorded one (harness/e2_history_controls.py)."""
    steps, jobs, transcripts = completed(loaders.read_jsonl(runs / "e2" / "scores" / "steps.jsonl") or []), [], {}
    for s in steps:
        m, session, position = s["model_key"], int(s["run"]), int(s["position"])
        if (m, session) not in transcripts:
            path = runs / "e2" / "transcripts" / m / f"run{session}.json"
            transcripts[m, session] = json.loads(path.read_text(encoding="utf-8"))
        site = folder / f"{m}-{session}-{position}"
        e2_history_controls.rebuild_prev(transcripts[m, session], position + 1, site)
        jobs.append((str(site), s["step_id"]))
    out = []
    with cf.ProcessPoolExecutor(max_workers=workers, initializer=_start, initargs=(str(folder),)) as ex:
        for s, x in zip(steps, ex.map(_look, jobs)):
            out.append({"model_key": s["model_key"], "run": int(s["run"]), "position": int(s["position"]), "step_id": s["step_id"], **x})
            print(f"{s['model_key']} session {int(s['run']) + 1} step {s['position']} {s['step_id']}: "
                  f"{'lacks a part' if x['lacks_a_part'] else 'nothing found'}", file=sys.stderr, flush=True)
    return out


def site_of(runs: pathlib.Path, model: str, session: int, position: int, dest: pathlib.Path) -> str:
    """Builds in dest the site as it was right after one step, for a reader, and says what the step asked for. Sessions count
    from 1, as in the report."""
    path = runs / "e2" / "transcripts" / model / f"run{session - 1}.json"
    transcript = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table = e2_history_controls.step_table(transcript) if transcript else []
    step_id = {s["position"]: s["step_id"] for s in table}.get(position)
    if step_id is None:
        raise ValueError(f"there is no step {position} in session {session} of {model}")
    if dest.exists():                                    # rebuild_prev would replace it
        raise ValueError(f"{dest} exists already; name a new folder with --out")
    e2_history_controls.rebuild_prev(transcript, position + 1, dest, table)
    return (f"{model}, session {session}, step {position}, request {step_id}:\n\n{e2_steps.step(step_id)['message'].strip()}\n\n"
            f"The site as it was right after this step is in {dest}")


# --------------------------------------------------------------------------- report
def counts(rows: list[dict]) -> dict:
    return {"completed": len(rows), "lacks": sum(x["lacks_a_part"] for x in rows),
            "every": sum(x["step_id"] in EVERY_PAGE for x in rows), "not_every": sum(x["step_id"] in EVERY_PAGE and bool(x["missing_on"]) for x in rows),
            "nav": sum(x["step_id"] in NEW_PAGE for x in rows), "not_nav": sum(x["step_id"] in NEW_PAGE and bool(x["missing_on"]) for x in rows),
            "tried": sum(x["works"] is not None for x in rows), "dead": sum(x["works"] is False for x in rows)}


def report(rows: list[dict], chromium: str, runs: pathlib.Path = RUNS) -> str:
    runs = runs.absolute()                               # as seen from experiments/, where the command below is run
    folder = str(runs.relative_to(EXP) if runs.is_relative_to(EXP) else runs)
    option = "" if folder == "runs" else f"--runs {shlex.quote(folder)} "
    lines = ["# Completed steps of the long sessions that lack a requested part", "",
             "Exploratory; the count was chosen after the results had been seen (DEVIATIONS.md, 2026-12-24). Written by `local/e2_request_parts.py`, "
             f"which says what is looked at. The sites are built again from the stored transcripts, as they were right after the step, "
             f"and opened in headless Chromium {chromium}. "
             "A lower bound: other parts of the requests are not looked at. A step can lack more than one part.", "",
             "| Model | Completed steps | Lack a requested part | Without a finding | Element not on every page (of the steps that ask for one) "
             "| New page not linked from every other page (of the steps that ask for it) | Does not do what was asked (of the steps tried) |",
             "|---|---|---|---|---|---|---|"]
    for name, sel in [(m, [x for x in rows if x["model_key"] == m]) for m in sorted({x["model_key"] for x in rows})] + [("all", rows)]:
        c = counts(sel)
        lines.append(f"| {name} | {c['completed']} | {c['lacks']} | {c['completed'] - c['lacks']} | {c['not_every']} of {c['every']} "
                     f"| {c['not_nav']} of {c['nav']} | {c['dead']} of {c['tried']} |")
    lines += ["", "## The steps", "",
              "To look at one of them, run this in `experiments/`, with the first three columns of its row and a folder that does not exist yet. "
              "It prints the request and builds the site as it was right after the step; then open the pages in a browser.", "",
              "```", f".venv/bin/python local/e2_request_parts.py {option}--site MODEL SESSION STEP --out NEW_FOLDER", "```", "",
              f"Sessions 1, 2 and 3 are the files `run0.json`, `run1.json` and `run2.json` in `{folder}/e2/transcripts/MODEL/`.", "",
              "| Model | Session | Step | Request | What is missing |", "|---|---|---|---|---|"]
    for x in (x for x in rows if x["lacks_a_part"]):
        what = [f"{'no link to ' + NEW_PAGE[x['step_id']] if x['step_id'] in NEW_PAGE else 'the element is not'} on {', '.join(x['missing_on'])}"] if x["missing_on"] else []
        lines.append(f"| {x['model_key']} | {x['run'] + 1} | {x['position']} | {x['step_id']} | {'; '.join(what + ([x['note']] if x['works'] is False else []))} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", type=pathlib.Path, default=RUNS, help="runs folder with e2/scores/steps.jsonl and e2/transcripts")
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--workers", type=int, default=4, help="browsers at the same time")
    ap.add_argument("--site", nargs=3, metavar=("MODEL", "SESSION", "STEP"),
                    help="count nothing: build the site as it was right after this step in the new folder --out, to look at it")
    args = ap.parse_args(argv)
    if args.site:
        try:
            print(site_of(args.runs, args.site[0], int(args.site[1]), int(args.site[2]), args.out))
        except ValueError as e:
            ap.error(str(e))
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        folder = pathlib.Path(tmp).resolve()
        rows = run(args.runs.resolve(), folder, args.workers)
        with Pages(folder) as r:
            chromium = r.chromium_version
    if not rows:
        print(f"no completed steps in {args.runs}", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "steps.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    text = report(rows, chromium, args.runs)
    (args.out / "report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
