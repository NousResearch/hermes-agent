"""A /goal that died off (the judge paused it, then nothing touched it for two days) on the goal card.

Each leg sets a real goal against the rig's fake model (every reply is ``done``, which the goal judge
cannot parse, so the goal pauses itself after three turns, the same dead state real installs carry),
then ages the stored goal two days and reloads. It shoots the card and its actions menu, then, where
the card offers it, clicks the one-click dismiss and reads the goal row back from the leg's state.db:

    just desktop-rig shoot scripts/desktop_rig/scenarios/stale_goal_dismiss.py \\
        --expect "head.has_dismiss=True" --expect "head.goal_status_after=cleared"
"""

import json
import sqlite3
import time

CARD = "document.querySelector('[data-slot=\"session-control-goal\"]')"
CARD_TEXT = f"{CARD}?.innerText ?? null"
MENU_ITEMS = """[...document.querySelectorAll('[role="menuitem"]')].map(e => e.innerText.trim())"""


def _goal_rows(leg) -> list[tuple[str, dict]]:
    db = leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes" / "state.db"
    with sqlite3.connect(db, timeout=10) as conn:
        rows = conn.execute("select key, value from state_meta where key like 'goal:%'").fetchall()
    return [(key, json.loads(value)) for key, value in rows]


def _session_key(leg) -> str:
    return "goal:" + leg.eval("location.hash.slice(2).split('?')[0]")


def _age_goal(leg, seconds: float) -> None:
    """Backdate only this chat's goal: earlier shoots leave other goals in the leg's home."""
    db = leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes" / "state.db"
    key = _session_key(leg)
    state = dict(_goal_rows(leg))[key]
    state["last_turn_at"] = time.time() - seconds
    state["created_at"] = state["last_turn_at"] - 600
    with sqlite3.connect(db, timeout=10) as conn:
        conn.execute("update state_meta set value = ? where key = ?", (json.dumps(state), key))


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
    # A fresh chat: a goal left on the landing chat by an earlier shoot would satisfy the waits below.
    leg.goto("/")
    leg.wait_for(f"{CARD} === null", 20, "a chat with no goal")
    _send(leg, "/goal write a haiku about rain")
    leg.wait_for(f"({CARD_TEXT} ?? '').includes('Goal paused')", 180, "the judge to pause the goal")
    _age_goal(leg, 2 * 86_400 + 3_600)
    leg.cdp("Page.reload")
    time.sleep(3)
    leg.assert_redesign_shell(timeout=120)
    leg.wait_for(f"({CARD_TEXT} ?? '').includes('Goal paused')", 60, "the goal card after reload")
    time.sleep(4)  # the boot splash fades out over the already-rendered shell
    leg.record("stale_card", leg.eval(CARD_TEXT).split("\n")[0])
    leg.shot("stale-goal")

    # The keyboard/assistive path (a click with no pointer sequence) opens the menu; Radix opens pointer
    # interactions on pointerdown, which a synthetic CDP press does not always land on this small button.
    leg.eval("document.querySelector('button[aria-label=\"Goal actions\"]').click()")
    leg.wait_for(f"{MENU_ITEMS}.length > 0", 10, "goal actions menu")
    leg.record("menu_items", leg.eval(MENU_ITEMS))
    leg.shot("stale-goal-menu")
    _escape(leg)

    has_dismiss = bool(leg.eval("!!document.querySelector('[data-slot=\"goal-dismiss\"]')"))
    leg.record("has_dismiss", has_dismiss)
    if has_dismiss:
        leg.click(selector='[data-slot="goal-dismiss"]')
        leg.wait_for(f"{CARD} === null", 20, "the goal card to leave")
        leg.record("card_after", leg.eval(CARD_TEXT))
        leg.record("confirm_dialog", leg.eval("!!document.querySelector('[role=\"alertdialog\"]')"))
        leg.shot("dismissed")
    leg.record("goal_status_after", dict(_goal_rows(leg))[_session_key(leg)]["status"])
