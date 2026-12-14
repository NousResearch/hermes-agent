"""A /goal that used its whole turn budget, and the way to give it another round from the goal card.

Each leg sets a real goal against the rig's fake model, waits for it to pause, then rewrites the stored
row to the exact budget-spent state a real 50-turn goal ends in (``turn budget exhausted (50/50)``) and
reloads. It shoots the collapsed card and its actions menu, then, where the card offers it, clicks
Continue and reads the goal row back from the leg's state.db:

    just desktop-rig shoot scripts/desktop_rig/scenarios/goal_budget_continue.py \\
        --expect "gchead.has_continue=True" --expect "gchead.typed_continue_budget=30"
"""

import json
import sqlite3
import time

CARD = "document.querySelector('[data-slot=\"session-control-goal\"]')"
CARD_TEXT = f"{CARD}?.innerText ?? null"
MENU_ITEMS = """[...document.querySelectorAll('[role="menuitem"]')].map(e => e.innerText.trim())"""


def _db(leg):
    return leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes" / "state.db"


def _key(leg) -> str:
    return "goal:" + leg.eval("location.hash.slice(2).split('?')[0]")


def _goal(leg) -> dict:
    with sqlite3.connect(_db(leg), timeout=10) as conn:
        row = conn.execute("select value from state_meta where key = ?", (_key(leg),)).fetchone()
    return json.loads(row[0])


def _spend_budget(leg) -> None:
    state = _goal(leg)
    # A working judge's streak is 0; the rig's fake model never answers in judge JSON, so clear the
    # streak its pause left, or the first new turn re-pauses on "unparseable output" instead.
    state.update(status="paused", turns_used=50, max_turns=50, paused_reason="turn budget exhausted (50/50)",
                 last_turn_at=time.time() - 120, consecutive_parse_failures=0)
    with sqlite3.connect(_db(leg), timeout=10) as conn:
        conn.execute("update state_meta set value = ? where key = ?", (json.dumps(state), _key(leg)))


def _send(leg, text: str) -> None:
    leg.wait_for("!!document.querySelector('[contenteditable=true], textarea')", 30, "composer")
    leg.eval("(() => { const e = document.querySelector('[contenteditable=true]') || document.querySelector('textarea');"
             " e.focus(); return true })()")
    leg.cdp("Input.insertText", text=text)
    time.sleep(0.5)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)


def _escape(leg) -> None:
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Escape", code="Escape", windowsVirtualKeyCode=27)
    time.sleep(0.5)


def run(leg):
    leg.goto("/")
    leg.wait_for(f"{CARD} === null", 20, "a chat with no goal")
    _send(leg, "/goal write a haiku about rain")
    leg.wait_for(f"({CARD_TEXT} ?? '').includes('Goal paused')", 180, "the goal to pause")
    _spend_budget(leg)
    leg.cdp("Page.reload")
    time.sleep(3)
    leg.assert_redesign_shell(timeout=120)
    leg.wait_for(f"({CARD_TEXT} ?? '').includes('50/50')", 60, "the budget-spent goal card after reload")
    time.sleep(4)  # the boot splash fades out over the already-rendered shell
    leg.record("card", leg.eval(CARD_TEXT).split("\n")[0])
    leg.shot("budget-spent")

    leg.eval("document.querySelector('button[aria-label=\"Goal actions\"]').click()")
    leg.wait_for(f"{MENU_ITEMS}.length > 0", 10, "goal actions menu")
    leg.record("menu_items", leg.eval(MENU_ITEMS))
    leg.shot("budget-spent-menu")
    _escape(leg)

    has_continue = bool(leg.eval("!!document.querySelector('[data-slot=\"goal-continue\"]')"))
    leg.record("has_continue", has_continue)
    if has_continue:
        leg.record("continue_label", leg.eval("document.querySelector('[data-slot=\"goal-continue\"]').getAttribute('aria-label')"))
        leg.click(selector='[data-slot="goal-continue"]')
        leg.wait_for(f"({CARD_TEXT} ?? '').includes('Goal active')", 30, "the goal to start a new round")
        leg.wait_for(f"/Turn [1-9]\\/50/.test({CARD_TEXT} ?? '')", 60, "a turn of the new round to finish")
        leg.record("card_after", leg.eval(CARD_TEXT).split("\n")[0])
        state = _goal(leg)
        leg.record("goal_after", f"{state['status']} {state['turns_used']}/{state['max_turns']}")
        leg.shot("continued")

    # The typed form with a turn count, on a budget-spent goal again (both legs).
    leg.wait_for(f"({CARD_TEXT} ?? '').includes('Goal paused')", 180, "the goal to pause again")
    _spend_budget(leg)
    _send(leg, "/goal continue 30")
    leg.wait_for(f"({CARD_TEXT} ?? '').includes('Goal active')", 60, "the typed continue to resume the goal")
    time.sleep(1)
    state = _goal(leg)
    leg.record("typed_continue_budget", state["max_turns"])
    leg.shot("typed-continue")
