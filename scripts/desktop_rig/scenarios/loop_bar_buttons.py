"""Pause, resume and stop a /loop (and a heartbeat) from the buttons in its bar above the composer.

Each leg sets a real loop, seeds a heartbeat saved by an older version (``/heartbeat`` now makes a
loop, but a saved one keeps its bar), records the controls each bar shows, then, where the
bar has them, presses Pause, Resume and Stop with the mouse and reads the loop row back from state.db:

    just desktop-rig shoot scripts/desktop_rig/scenarios/loop_bar_buttons.py \\
        --expect "head.loop_buttons=Pause loop, Stop loop" --expect "head.loop_after_pause=paused"
"""

import json
import sqlite3
import time

LOOP = '[data-slot="session-control-loop"]'
HEARTBEAT = '[data-slot="session-control-heartbeat"]'


def _buttons(leg, card: str) -> str:
    return leg.eval(f"[...document.querySelectorAll('{card} button[aria-label]')]"
                    ".map(e => e.getAttribute('aria-label')).join(', ')")


def _wait_button(leg, card: str, label: str) -> None:
    leg.wait_for(f"!!document.querySelector('{card} button[aria-label=\"{label}\"]:not([disabled])')", 30, label)


def _db(leg):
    return leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes" / "state.db"


def _session_id(leg) -> str:
    return leg.eval("location.hash.slice(2).split('?')[0]")


def _save_old_heartbeat(leg) -> None:
    state = {"prompt": "look for new review comments", "interval_seconds": 1800, "status": "active",
             "created_at": time.time(), "last_fired_at": time.time(), "fire_count": 4}
    with sqlite3.connect(_db(leg), timeout=10) as conn:
        conn.execute("insert or replace into state_meta (key, value) values (?, ?)",
                     ("heartbeat:" + _session_id(leg), json.dumps(state)))


def _loop_status(leg) -> str:
    key = "loop:" + _session_id(leg)
    with sqlite3.connect(_db(leg), timeout=10) as conn:
        row = conn.execute("select value from state_meta where key = ?", (key,)).fetchone()
    return json.loads(row[0])["status"] if row else "none"


def _send(leg, text: str) -> None:
    leg.wait_for("!!document.querySelector('[contenteditable=true], textarea')", 30, "composer")
    leg.eval("(() => { const e = document.querySelector('[contenteditable=true]') || document.querySelector('textarea');"
             " e.focus(); return true })()")
    leg.cdp("Input.insertText", text=text)
    time.sleep(0.5)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)


def _press(leg, card: str, label: str) -> None:
    leg.click(selector=f'{card} button[aria-label="{label}"]')


def run(leg):
    time.sleep(3)
    leg.dismiss_first_run()
    leg.goto("/")
    leg.wait_for(f"!document.querySelector('{LOOP}')", 20, "a chat with no loop")
    _send(leg, "Keep an eye on the release build")
    leg.wait_for("location.hash.length > 10", 60, "the chat to be saved")
    time.sleep(4)
    _send(leg, "/loop 2h check the release build and report what changed --later")
    leg.wait_for(f"!!document.querySelector('{LOOP}')", 60, "the loop bar")
    time.sleep(2)
    _save_old_heartbeat(leg)
    leg.cdp("Page.reload")
    time.sleep(3)
    leg.assert_redesign_shell(timeout=120)
    leg.wait_for(f"!!document.querySelector('{HEARTBEAT}')", 60, "the heartbeat bar")
    time.sleep(4)  # the boot splash fades out over the already-rendered shell
    loop_buttons = _buttons(leg, LOOP)
    leg.record("loop_buttons", loop_buttons)
    leg.record("heartbeat_buttons", _buttons(leg, HEARTBEAT))
    leg.shot("active")

    if "Pause loop" not in loop_buttons:
        return

    _press(leg, LOOP, "Pause loop")
    _wait_button(leg, LOOP, "Resume loop")
    leg.record("loop_after_pause", _loop_status(leg))
    _press(leg, HEARTBEAT, "Pause heartbeat")
    _wait_button(leg, HEARTBEAT, "Resume heartbeat")
    leg.shot("paused")

    _press(leg, LOOP, "Resume loop")
    _wait_button(leg, LOOP, "Pause loop")
    leg.record("loop_after_resume", _loop_status(leg))

    _press(leg, LOOP, "Stop loop")
    leg.wait_for("!!document.querySelector('[role=dialog], [role=alertdialog]')", 10, "the stop question")
    time.sleep(0.5)
    leg.record("loop_while_asking", _loop_status(leg))
    leg.shot("stop-question")
    leg.eval("[...document.querySelectorAll('[role=dialog] button, [role=alertdialog] button')]"
             ".find(e => e.innerText.trim() === 'Stop loop').click()")
    leg.wait_for(f"!document.querySelector('{LOOP}')", 20, "the loop bar to leave")
    leg.record("loop_after_stop", _loop_status(leg))
