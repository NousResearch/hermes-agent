"""Does a finished turn read as one "Worked for" line and its final message, live and after a reload?

Sends one scripted turn per shape (``[[steps: ...]]`` in the fake model), then reads the reply top to
bottom while it runs, once it settles, with its work lines opened, after a reload with them still
open, and closed again. ``W`` is a "Worked for" line, ``t`` a thought row, ``c`` a tool row, and prose is its first word:

    just desktop-rig shoot --run "$RUN" scripts/desktop_rig/scenarios/work_fold_in_place.py \\
        --expect "head.long_settled=W Build" --expect "head.long_reloaded=W Build"

``RIG_SHAPES=note,late`` runs only those shapes. After several reloads the rig's renderer can stop
answering, on any commit: bring up a fresh rig for every couple of shapes.
"""

import json
import os
import time

SHAPES = {
    # A long turn: a note before every pair of calls, then the answer.
    "long": "Checking the build first. > sleep 2 ; sleep 1 | The compile step is clean. Running the linter next."
            " > sleep 1 ; echo lint | Lint passes. Starting the unit tests. > sleep 2 ; echo unit"
            " | All 214 unit tests pass. Now the docs links. > sleep 1 ; echo links"
            " | One stale link, fixed. Checking the package size. > sleep 1 ; echo size"
            " | Size is unchanged. One last full build to be sure. > sleep 3 ; echo done"
            " | Build is green: it compiles, lint and all 214 tests pass, and I fixed one stale docs link.",
    # A thought and a note before each of seven commands, then an answer with a heading and a table.
    "table": "{The build has seven parts to check.} I will check the build one part at a time and sum up at the end. > echo versions"
             " | Versions match. Compiling next. > sleep 2 | It compiles in two seconds. Running the linter. > echo lint"
             " | {Lint is clean, so tests come next.} Lint has no warnings. Starting the unit tests, the longest step. > sleep 3"
             " | All 214 tests pass. Checking the docs links for anything stale. > echo links"
             " | One stale link, now fixed. Comparing the package size with the last release. > echo size"
             " | The size is unchanged. One last full build to be sure. > sleep 1"
             " | All **7 checks** passed, with one small fix on the way.\n\n## Build results\n\n|Check|Result|\n|---|---|\n"
             "|Versions|match|\n|Compile|2 seconds|\n|Lint|0 warnings|\n|Unit tests|214 passed|\n|Docs links|1 fixed|\n"
             "|Package size|unchanged|\n\n**Conclusion:** the build is ready to release.",
    # Stopped in its last call, with no final message.
    "stopped": "Checking the build first. > sleep 1 ; echo built | Lint passes. Starting the slow tests. > sleep 1 ; sleep 60 | Never said.",
    # A long answer, one more check, a short closer: the answer stays in view, with a line on each side.
    "answer": "Checking the build first. > sleep 1 ; echo built | ## Build report\n\nThe build is ready to publish. Nothing in it"
              " blocks the release, and one small problem is already fixed.\n\n|Check|Result|\n|---|---|\n|Compile|42 seconds, no errors|\n"
              "|Lint|0 warnings in 318 files|\n|Unit tests|214 passed, none skipped|\n|Docs links|1 stale link, fixed|\n"
              "|Package size|8.1 MB, unchanged|\n\n**What changed:** the install guide pointed at a page that moved last month. It now"
              " points at the new page, and every other link in the docs still resolves.\n\n**Worth doing later:** the archive round trip"
              " is still the slowest test at 6 seconds, a third of the whole run. Splitting it in two would bring the suite under 15"
              " seconds.\n\n**Next step:** publish when you are ready. The release notes are written and the version number is already set."
              " > sleep 1 ; echo ok | Done.",
    # The same with a report of a few sentences: it reads as one more note, so it folds.
    "report": "Checking the build first. > sleep 1 ; echo built | Here is the full build report. The compile step finished clean in 42 seconds."
              " Lint reported 0 warnings across 318 files. All 214 unit tests passed and none were skipped. The docs build found one stale"
              " link, which I fixed. The package size is unchanged at 8.1 MB. The slowest test is still the archive round trip at 6 seconds,"
              " so it is worth splitting later. Nothing here blocks the release. I will run one last check before you publish."
              " > sleep 1 ; echo ok | Done.",
    # A note that hands over a file stays in view, with a line on each side of it.
    "file": "Checking the build first. > sleep 1 ; echo built | The system details are in MEDIA:/etc/os-release > sleep 1 ; echo ok"
            " | Tests are next. > sleep 1 ; echo unit | Build is green.",
    # One call and a thought.
    "single": "{The build log will tell.} > sleep 2 | Build is green.",
    # A first note, two calls, the answer.
    "note": "Checking the build first. > sleep 2 ; sleep 1 | Build is green, nothing left to do.",
    "calls": " > sleep 1 ; sleep 2 | Build is green.",
    "twice": "Linting first. > sleep 2 ; sleep 1 | Now the tests. > sleep 3 ; sleep 2 | Everything passes.",
    # Stopped in its last call, so the turn ends on work after the answer.
    "late": "Build is green. > sleep 1 ; sleep 60 | Never said.",
    "thoughts": "{The lint config moved.} Linting first. > sleep 2 ; sleep 1 | {Lint is clean.} Now the tests. > sleep 3 ; sleep 1"
                " | {All of it passed.} Everything passes.",
}

ORDER = """(() => {
  const groups = [...document.querySelectorAll('[data-slot="aui_response-group"]')];
  const line = '[data-slot="aui_turn-work-summary"]', thought = '[data-slot="aui_thinking-disclosure"]', row = '[data-tool-row]';
  return [...(groups.at(-1)?.querySelectorAll(`[data-reply-content], ${line}, ${thought}, ${row}`) ?? [])]
    .filter(e => e.getClientRects().length > 0)
    .map(e => e.matches(line) ? 'W' : e.matches(thought) ? 't' : e.matches(row) ? 'c' : e.innerText.trim().split(/\\s/)[0]).join(' ') })()"""
LINES = """[...document.querySelectorAll('[data-slot="aui_turn-work-summary"]')].map(e => e.innerText.trim())"""
BUSY = "(async () => (await import('/src/store/session.ts')).$busy.get())()"
STOP = '[data-slot="composer-root"] button[aria-label="Stop"]'
GAPS = """(() => {
  const group = [...document.querySelectorAll('[data-slot="aui_response-group"]')].at(-1);
  const rows = [...group.querySelectorAll('[data-reply-content], [data-slot="aui_turn-work-summary"], [data-slot="aui_thinking-disclosure"], [data-tool-row]')]
    .filter(e => e.getClientRects().length > 0).map(e => e.getBoundingClientRect());
  return rows.slice(1).map((r, i) => Math.round(r.top - rows[i].bottom)).join(' ') })()"""
LINE = '[data-slot="aui_turn-work-summary"]'
LINE_TOP = f"document.querySelector('{LINE}').getBoundingClientRect().top"
CARET = """(() => { const c = document.querySelector('[data-slot="aui_turn-work-summary"] button > span:last-child');
  return c ? getComputedStyle(c).opacity : null })()"""
UNCOVERED = """(() => { const e = document.querySelector('[data-rig-toggle]'), r = e.getBoundingClientRect();
  return e.contains(document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2)) })()"""
LAST_TOGGLE = "[...document.querySelectorAll('[data-slot=\"aui_turn-work-summary\"] [aria-expanded]')].at(-1)"


def _reload(leg) -> None:
    leg.eval("window.__before = true; setTimeout(() => location.reload(), 300); 0")
    time.sleep(4)
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        try:
            if leg.eval(f"!window.__before && !!document.querySelector('[data-reply-content]') && !!{LAST_TOGGLE}"):
                break
        except RuntimeError:  # the old page's context went away mid-read
            pass
        time.sleep(0.5)
    else:
        raise TimeoutError(f"[{leg.name}] the chat never came back after the reload")
    time.sleep(5)  # the boot splash fades out over the already-rendered shell


def _toggle_all(leg, open_: bool) -> None:
    """Open (or close) every line with real clicks, last first, and record how far the first one moved on screen."""
    before = leg.eval(LINE_TOP)
    for _ in range(12):
        closed = leg.eval(f"""(() => {{ const e = [...document.querySelectorAll('{LINE} [aria-expanded="{str(not open_).lower()}"]')].at(-1);
          if (!e) return false; document.querySelectorAll('[data-rig-toggle]').forEach(x => x.removeAttribute('data-rig-toggle'));
          e.dataset.rigToggle = ''; return true }})()""")
        if not closed:
            break
        top = leg.eval(LINE_TOP)
        for _ in range(8):  # under the pinned prompt or off screen: scroll up to it, as a reader would
            if leg.eval(UNCOVERED):
                break
            leg.cdp("Input.dispatchMouseEvent", type="mouseWheel", x=980, y=450, deltaX=0, deltaY=-120)
            time.sleep(0.4)
        before += leg.eval(LINE_TOP) - top
        leg.click(selector="[data-rig-toggle]")
        time.sleep(0.5)
    time.sleep(1)
    leg.record("line_moved_open" if open_ else "line_moved_close", round(leg.eval(LINE_TOP) - before))


def _run_shape(leg, name: str, steps: str) -> None:
    leg.goto("/")
    leg.dismiss_first_run()
    leg.click(selector='[data-slot="composer-rich-input"]', timeout=60)
    prompt = f"Is the build ok? ({name})"
    script = leg.out_dir.parent / "steps.json"
    known = json.loads(script.read_text(encoding="utf-8-sig")) if script.exists() else {}
    script.write_text(json.dumps({**known, prompt: steps}), encoding="utf-8")
    # A prompt an earlier attempt left unsent is replaced, not added to.
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="a", code="KeyA", modifiers=2, commands=["selectAll"])
    leg.cdp("Input.insertText", text=prompt)
    time.sleep(1)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)

    leg.wait_for(f"/c/.test({ORDER})", 120, "the first tool row")
    running, shot = [], False
    while leg.eval(BUSY):
        order = leg.eval(ORDER)
        if not running or running[-1] != order:
            running.append(order)
        if not shot and running[-1].count("c") >= {"long": 9, "table": 5, "single": 1, "stopped": 4, "report": 3, "twice": 3}.get(name, 2):
            leg.shot(f"{name}-1-running")
            shot = True
            if name in ("late", "stopped"):
                leg.click(selector=STOP)
        time.sleep(0.2)
    leg.record(f"{name}_running", running)
    time.sleep(2)
    leg.record(f"{name}_settled", leg.eval(ORDER))
    leg.record(f"{name}_settled_lines", leg.eval(LINES))
    leg.shot(f"{name}-2-settled")

    leg.record(f"{name}_caret", leg.eval(CARET))
    _toggle_all(leg, open_=True)
    leg.record(f"{name}_opened", leg.eval(ORDER))
    leg.record(f"{name}_opened_gaps", leg.eval(GAPS))
    leg.shot(f"{name}-3-opened")
    _toggle_all(leg, open_=False)
    leg.record(f"{name}_closed", leg.eval(ORDER))
    leg.shot(f"{name}-3b-closed")

    _reload(leg)
    leg.record(f"{name}_reloaded", leg.eval(ORDER))
    leg.record(f"{name}_reloaded_lines", leg.eval(LINES))
    leg.shot(f"{name}-4-reloaded")

    _toggle_all(leg, open_=True)
    leg.record(f"{name}_opened_reloaded", leg.eval(ORDER))
    leg.record(f"{name}_opened_reloaded_gaps", leg.eval(GAPS))
    leg.shot(f"{name}-5-opened-reloaded")


def run(leg) -> None:
    only = [shape for shape in os.environ.get("RIG_SHAPES", "").split(",") if shape]
    for name in only or SHAPES:
        _run_shape(leg, name, SHAPES[name])
