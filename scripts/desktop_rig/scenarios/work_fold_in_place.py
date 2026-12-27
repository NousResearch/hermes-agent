"""Does finished work fold where it happened, live and after a reload?

Sends one scripted turn per shape (``[[steps: ...]]`` in the fake model), then reads the reply top to
bottom while it runs, once it settles, after a reload, with its last work line opened, and after one
more reload with that line still open. ``W`` is a
"Worked for" line, ``t`` a thought row, ``c`` a tool row, and prose is its first word:

    just desktop-rig shoot --run "$RUN" scripts/desktop_rig/scenarios/work_fold_in_place.py \\
        --expect "head.note_settled=Checking W Build" --expect "head.note_reloaded=Checking W Build"

``RIG_SHAPES=note,late`` runs only those shapes. After several reloads the rig's renderer can stop
answering, on any commit: bring up a fresh rig for every couple of shapes.
"""

import os
import time

SHAPES = {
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


def _run_shape(leg, name: str, steps: str) -> None:
    leg.goto("/")
    leg.dismiss_first_run()
    leg.click(selector='[data-slot="composer-rich-input"]', timeout=60)
    leg.cdp("Input.insertText", text=f"Is the build ok? [[steps: {steps}]]")
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)

    leg.wait_for(f"/c/.test({ORDER})", 60, "the first tool row")
    running, shot = [], False
    while leg.eval(BUSY):
        order = leg.eval(ORDER)
        if not running or running[-1] != order:
            running.append(order)
        if not shot and running[-1].count("c") >= (3 if name == "twice" else 2):
            leg.shot(f"{name}-1-running")
            shot = True
            if name == "late":
                leg.click(selector=STOP)
        time.sleep(0.2)
    leg.record(f"{name}_running", running)
    time.sleep(2)
    leg.record(f"{name}_settled", leg.eval(ORDER))
    leg.record(f"{name}_settled_lines", leg.eval(LINES))
    leg.shot(f"{name}-2-settled")

    _reload(leg)
    leg.record(f"{name}_reloaded", leg.eval(ORDER))
    leg.record(f"{name}_reloaded_lines", leg.eval(LINES))
    leg.shot(f"{name}-3-reloaded")

    leg.eval(f"{LAST_TOGGLE}.click()")
    time.sleep(1)
    leg.record(f"{name}_opened", leg.eval(ORDER))
    leg.shot(f"{name}-4-opened")

    _reload(leg)
    leg.record(f"{name}_opened_reloaded", leg.eval(ORDER))


def run(leg) -> None:
    only = [shape for shape in os.environ.get("RIG_SHAPES", "").split(",") if shape]
    for name in only or SHAPES:
        _run_shape(leg, name, SHAPES[name])
