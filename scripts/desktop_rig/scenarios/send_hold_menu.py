"""The round composer button while the agent works: Stop, or Send with a press-and-hold menu?

Starts slow scripted turns (``steps.json``) and drives the button with real mouse presses: what it is with
an empty box and with text typed, what a hold opens, what each row does to the message (read from the
backend's own state.db and the queue), whether a hold also sends, and where the keyboard is afterwards.
Each shoot needs a fresh ``up``: the prompts are fixed so the pictures read like a real chat.

    just desktop-rig shoot --run "$RUN" scripts/desktop_rig/scenarios/send_hold_menu.py \\
        --expect "main.typed_button=Stop" --expect "head.typed_button=Redirect the current run" \\
        --expect "head.hold_rows=Steer the current run|Queue message|Stop" --expect "head.steer_landed=running turn"
"""

import glob
import json
import sqlite3
import time

EDITOR = '[data-slot="composer-rich-input"]'
PRIMARY = ".portal-composer-send, .portal-composer-stop, .portal-composer-talk"
VISIBLE = "e => e.checkVisibility({visibilityProperty: true}) && e.getBoundingClientRect().width > 0"
BUTTON = f"[...document.querySelectorAll('{PRIMARY}')].find({VISIBLE})"
MENU = "document.querySelector('[data-testid=\"composer-send-menu\"][data-state=\"open\"]')"
DRAFT = f"([...document.querySelectorAll('{EDITOR}')].find({VISIBLE})?.innerText ?? '').trim()"


def _rows(leg, words: str) -> list[tuple]:
    root = leg.out_dir.parent / "legs" / leg.name
    for db in glob.glob(str(root / "**" / ".hermes" / "state.db"), recursive=True):
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
            found = conn.execute(
                "SELECT id, session_id, role, display_kind FROM messages WHERE content LIKE ? ORDER BY id",
                (f"%{words}%",),
            ).fetchall()
            if found:
                return found
    return []


def _steps(leg, token: str) -> int:
    root = leg.out_dir.parent / "legs" / leg.name
    total = 0
    for db in glob.glob(str(root / "**" / ".hermes" / "state.db"), recursive=True):
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
            total += conn.execute(
                "SELECT COUNT(*) FROM messages WHERE role = 'tool' AND session_id IN "
                "(SELECT session_id FROM messages WHERE content LIKE ?)",
                (f"%{token}%",),
            ).fetchone()[0]
    return total


def _key(leg, key: str, code: int, **extra) -> None:
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=key, code=key, windowsVirtualKeyCode=code, **extra)


def _type(leg, text: str) -> None:
    leg.click(selector=EDITOR, timeout=60)
    leg.eval("document.execCommand('selectAll')")
    leg.cdp("Input.insertText", text=text)
    time.sleep(0.6)


def _center(leg) -> list[float]:
    return leg.eval(f"(() => {{ const r = {BUTTON}.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2] }})()")


def _press(leg, seconds: float, button: str = "left") -> None:
    x, y = _center(leg)
    leg.cdp("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y)
    leg.cdp("Input.dispatchMouseEvent", type="mousePressed", x=x, y=y, button=button, clickCount=1)
    time.sleep(seconds)
    leg.cdp("Input.dispatchMouseEvent", type="mouseReleased", x=x, y=y, button=button, clickCount=1)
    time.sleep(0.4)


def _touch_hold(leg, seconds: float) -> None:
    x, y = _center(leg)
    leg.cdp("Input.dispatchTouchEvent", type="touchStart", touchPoints=[{"x": x, "y": y}])
    time.sleep(seconds)
    leg.cdp("Input.dispatchTouchEvent", type="touchEnd", touchPoints=[])
    time.sleep(0.4)


def _label(leg):
    return leg.eval(f"{BUTTON}?.getAttribute('aria-label') ?? null")


def _menu_rows(leg) -> str:
    return leg.eval(f"[...({MENU}?.querySelectorAll('[role=menuitem]') ?? [])].map(e => e.innerText.trim()).join('|')")


def _pick(leg, row: str) -> None:
    """A real click on a menu row, by coordinates."""
    point = leg.eval(
        f"(() => {{ const e = [...{MENU}.querySelectorAll('[role=menuitem]')].find(e => e.innerText.trim() === {json.dumps(row)});"
        " const r = e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2] })()"
    )
    leg.cdp("Input.dispatchMouseEvent", type="mouseMoved", x=point[0], y=point[1])
    for kind in ("mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=point[0], y=point[1], button="left", clickCount=1)
    time.sleep(0.8)


def _busy(leg) -> bool:
    return bool(leg.eval("(async () => (await import('/src/store/session.ts')).$busy.get())()"))


WORK = " | ".join(f"{text} > sleep 9 && echo {i}" for i, text in enumerate((
    "Reading the release notes.", "Comparing them with the merged changes.", "Checking the version numbers.",
    "Looking for broken links.", "Checking the upgrade steps.", "Reading the known issues.",
))) + " | The release notes look good."


def _start_turn(leg, prompt: str) -> None:
    script = leg.out_dir.parent / "steps.json"
    known = json.loads(script.read_text(encoding="utf-8-sig")) if script.exists() else {}
    script.write_text(json.dumps({**known, prompt: WORK}), encoding="utf-8")
    leg.goto("/")
    leg.dismiss_first_run()
    _type(leg, prompt)
    _key(leg, "Enter", 13)
    deadline = time.monotonic() + 120
    while _steps(leg, prompt) < 1:
        if time.monotonic() > deadline:
            raise TimeoutError(f"[{leg.name}] the turn never finished a step")
        time.sleep(0.2)


def _wait(check, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while not check():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.2)
    return True


FOCUS = "document.activeElement?.dataset?.slot ?? document.activeElement?.tagName"


def run(leg) -> None:
    _start_turn(leg, "Check the release notes for mistakes")
    leg.record("empty_button", _label(leg))
    leg.shot("1-working-empty")
    _type(leg, "Also check the dates")
    leg.record("typed_button", _label(leg))
    leg.shot("2-working-typed")

    if _label(leg) == "Stop":  # main: nothing to hold
        _press(leg, 0.7)
        leg.record("hold_rows", _menu_rows(leg))
        leg.record("busy_after_press", not _wait(lambda: not _busy(leg), 10))
        return

    # Hold: the menu opens while the button is still down, and letting go sends nothing.
    _press(leg, 0.7)
    leg.record("hold_rows", _menu_rows(leg))
    leg.record("draft_after_hold", leg.eval(DRAFT))
    leg.shot("4-hold-menu")
    leg.cdp("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": "dark"}])
    time.sleep(1.5)
    leg.shot("4-hold-menu-dark")
    leg.cdp("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": "light"}])
    time.sleep(1)

    # Escape closes the menu only.
    _key(leg, "Escape", 27)
    time.sleep(0.5)
    leg.record("esc_closed_menu", _menu_rows(leg) == "")
    leg.record("esc_kept_turn", _busy(leg))
    leg.record("focus_after_esc", leg.eval(FOCUS))

    # Right-click opens the same menu; Steer puts the words into the running turn.
    _press(leg, 0.05, button="right")
    leg.record("right_click_rows", _menu_rows(leg))
    _pick(leg, "Steer the current run")
    leg.record("draft_after_steer", leg.eval(DRAFT))
    leg.record("focus_after_steer", leg.eval(FOCUS))
    _wait(lambda: _rows(leg, "Also check the dates"), 30)
    leg.shot("5-steered")
    leg.record("steer_landed", _where(leg, "Check the release notes for mistakes", "Also check the dates"))

    # The first press on Stop after a hold and Steer stops the turn; a command reads Send, not Queue.
    _start_turn(leg, "Check the glossary for mistakes")
    _type(leg, "/status")
    leg.record("slash_button", _label(leg))
    _type(leg, "Also check the spelling")
    _press(leg, 0.7)
    _pick(leg, "Steer the current run")
    leg.record("button_after_steer", _label(leg))
    _press(leg, 0.05)
    leg.record("first_stop_worked", _wait(lambda: not _busy(leg), 4))

    # Queue by a touch hold: parked for the next turn, the current one keeps going.
    _start_turn(leg, "Check the upgrade guide for mistakes")
    _type(leg, "Then draft the announcement")
    _touch_hold(leg, 0.5)
    leg.record("touch_hold_rows", _menu_rows(leg))
    leg.record("draft_after_touch_hold", leg.eval(DRAFT))
    _pick(leg, "Queue message")
    leg.record("queued_label", leg.eval("(document.body.innerText.match(/\\d+ Queued|Queued ·[^\\n]*/i) || [''])[0]"))
    leg.record("busy_after_queue", _busy(leg))
    leg.shot("6-queued")

    # Stop from the menu keeps the typed words.
    _start_turn(leg, "Check the install page for mistakes")
    _type(leg, "One more thought")
    _press(leg, 0.7)
    _pick(leg, "Stop")
    leg.record("stopped", _wait(lambda: not _busy(leg), 20))
    leg.record("draft_after_stop", leg.eval(DRAFT))
    leg.shot("7-stopped")

    # A plain click sends right away, like Enter (Interrupt is the default setting), with no menu.
    _start_turn(leg, "Check the changelog for mistakes")
    _type(leg, "Only the newest entry")
    _press(leg, 0.05)
    leg.record("click_opened_menu", _menu_rows(leg) != "")
    leg.record("draft_after_click", leg.eval(DRAFT))
    _wait(lambda: _rows(leg, "Only the newest entry"), 30)
    leg.record("click_sent", sum(row[2] == "user" for row in _rows(leg, "Only the newest entry")))

    # Holding Send with no turn running opens nothing: it sends once on release.
    leg.goto("/")
    _type(leg, "Say hello to the team")
    _press(leg, 0.7)
    leg.record("idle_hold_menu", _menu_rows(leg) != "")
    _wait(lambda: _rows(leg, "Say hello to the team"), 20)
    time.sleep(3)
    leg.record("idle_hold_sent", sum(row[2] == "user" for row in _rows(leg, "Say hello to the team")))


def _where(leg, prompt: str, words: str) -> str:
    """'running turn' when the words were stored in the prompt's own chat before that turn's final answer."""
    first = _rows(leg, prompt)
    mine = _rows(leg, words)
    if not first or not mine or first[0][1] != mine[0][1]:
        return "not seen"
    root = leg.out_dir.parent / "legs" / leg.name
    for db in glob.glob(str(root / "**" / ".hermes" / "state.db"), recursive=True):
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
            ended = conn.execute(
                "SELECT COUNT(*) FROM messages WHERE session_id = ? AND id < ? AND role = 'assistant' "
                "AND (tool_calls IS NULL OR tool_calls IN ('', '[]'))",
                (mine[0][1], mine[0][0]),
            ).fetchone()[0]
            if first[0][1]:
                return "next turn" if ended else "running turn"
    return "not seen"
