"""An image sent in Steer mode while the agent works: does the running turn get it, or the next one?

The fake model runs ``[[tool-loop: <n>]]``. After two steps the scenario drops a generated PNG on the
composer, types a line and presses Enter, then reads the backend's own state.db: where the words and the
image path landed, how many rows hold the words, and what the bubble shows before and after a reload.
``RIG_MACHINE=<label>`` runs the chat on a remote machine (``up --machine "<label>=REF"``);
``RIG_STEER_BUTTON=1`` stays in Interrupt mode and presses the Steer button instead of Enter;
``RIG_TILE=1`` sends from a split pane; ``RIG_TEXT=1`` sends the words without the picture.
``RIG_CASE`` picks what happens next: ``stop`` presses Stop before the model read the message, reloads and then
presses Resume; ``final`` sends while a plain answer is written; ``undo`` takes the message back and resends it.

    just desktop-rig shoot --run "$RUN" scripts/desktop_rig/scenarios/steer_image.py \\
        --expect "head.landed_in=running turn" --expect "head.rows_with_words=1"
"""

import glob
import json
import os
import sqlite3
import struct
import time
import zlib
from pathlib import Path

EDITOR = '[data-slot="composer-rich-input"]'
EDITORS = (f"[...document.querySelectorAll('{EDITOR}')].filter(e => e.getBoundingClientRect().width > 0)"
           ".sort((a, b) => a.getBoundingClientRect().x - b.getBoundingClientRect().x)")
VISIBLE = f"{EDITORS}.at(-1)"  # with a split open: the right pane's
CHIPS = '[data-slot="composer-attachment"]'
STEER = 'button[aria-label="Steer the current run"]'
RESUME = "[...document.querySelectorAll('button')].find(b => b.innerText.trim() === 'Resume')"
QUEUE = "(document.body.innerText.match(/\\d+ Queued[^\\n]*/) || [''])[0]"
SHOWS_NOTE = "/OUT-OF-BAND USER MESSAGE|look at it yourself with vision_analyze/.test(document.body.innerText)"
STEPS = 8


def _png(path: Path) -> None:
    """A 320 x 200 test picture: four colored quarters."""
    colors = ((214, 69, 65), (38, 166, 91), (52, 152, 219), (244, 208, 63))
    rows = b"".join(b"\0" + b"".join(bytes(colors[(y >= 100) * 2 + (x >= 160)]) for x in range(320)) for y in range(200))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 320, 200, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def _rows(leg, token: str) -> list[dict]:
    """This run's chat from the backend's own state.db (local or machine), in transcript order."""
    root = leg.out_dir.parent / "legs" / leg.name
    for db in glob.glob(str(root / "**" / ".hermes" / "state.db"), recursive=True):
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
            conn.row_factory = sqlite3.Row
            found = conn.execute("SELECT session_id FROM messages WHERE content LIKE ? LIMIT 1", (f"%{token}%",)).fetchone()
            if found:
                return [dict(row) for row in conn.execute(
                    "SELECT role, content, display_kind, tool_calls FROM messages WHERE session_id = ? ORDER BY id",
                    (found[0],))]
    return []


def _steps(rows: list[dict]) -> int:
    return sum(row["role"] == "tool" and "step " in (row["content"] or "") for row in rows)


def _type(leg, text: str) -> None:
    # A real click: in a split it also makes the pane the active one.
    x, y = leg.eval(f"(() => {{ const r = {VISIBLE}.getBoundingClientRect(); return [r.x + 20, r.y + r.height / 2] }})()")
    for kind in ("mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="left", clickCount=1)
    time.sleep(0.3)
    leg.cdp("Input.insertText", text=text)
    time.sleep(0.4)


def _enter(leg) -> None:
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)


def _drop(leg, file: Path) -> None:
    x, y = leg.eval(f"(() => {{ const r = {VISIBLE}.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2] }})()")
    data = {"items": [], "files": [str(file)], "dragOperationsMask": 1}
    for kind in ("dragEnter", "dragOver", "drop"):
        leg.cdp("Input.dispatchDragEvent", type=kind, x=x, y=y, data=data)
        time.sleep(0.3)
    leg.wait_for(f"document.querySelectorAll('{CHIPS}').length >= 1", 20, "the image chip")


def _bubble(leg, words: str) -> dict:
    """The bubble holding *words*: its text and the pictures drawn in its attachments row."""
    return leg.eval(f"""(() => {{ const roots = [...document.querySelectorAll('[data-slot="aui_user-message-root"]')]
        .filter(e => e.innerText.includes({json.dumps(words)}));
      return {{ count: roots.length, text: roots.map(e => e.innerText.trim()).join(' || ').slice(0, 400),
        images: [...document.querySelectorAll('[data-slot="aui_user-message-attachments"] img')]
          .filter(i => i.naturalWidth > 0).length }} }})()""")


def _busy(leg) -> bool:
    return bool(leg.eval("(async () => Object.values((await import('/src/store/session-states.ts')).$sessionStates.get())"
                         ".some(s => s.busy))()"))


def _settle(leg) -> None:
    deadline = time.monotonic() + 120
    quiet = 0
    while quiet < 4 and time.monotonic() < deadline:
        time.sleep(1)
        quiet = 0 if _busy(leg) else quiet + 1


def _reload(leg) -> None:
    leg.eval("location.reload()")
    time.sleep(4)
    leg.assert_redesign_shell(timeout=120)
    leg.wait_for(f"!!{VISIBLE}", 60, "the composer")


def _words_in(leg, token: str, words: str) -> int:
    return sum(row["role"] == "user" and words in (row["content"] or "") for row in _rows(leg, token))


def _stop(leg, token: str, words: str) -> None:
    time.sleep(1.5)
    leg.click(selector='button[aria-label="Stop"]')
    _settle(leg)
    leg.record("after_stop", {"rows": _words_in(leg, token, words), "bubble": _bubble(leg, words), "queue": leg.eval(QUEUE)})
    leg.shot("3-stopped")
    _reload(leg)
    time.sleep(8)  # long enough for an unasked send to show
    leg.record("after_reload", {"rows": _words_in(leg, token, words), "bubble": _bubble(leg, words), "queue": leg.eval(QUEUE)})
    leg.shot("4-reloaded")
    if leg.eval(f"!!{RESUME}"):
        leg.eval(f"{RESUME}.click()")
        time.sleep(3)
        _settle(leg)
    leg.record("after_resume", {"rows": _words_in(leg, token, words), "bubble": _bubble(leg, words), "queue": leg.eval(QUEUE)})
    leg.shot("5-resumed")


def _undo(leg, words: str) -> None:
    _type(leg, "/undo 1")
    _enter(leg)
    leg.wait_for(f"{VISIBLE}.innerText.includes({json.dumps(words)})", 30, "the message back in the composer")
    time.sleep(1)
    leg.record("draft", leg.eval(f"{VISIBLE}.innerText")[:400])
    leg.shot("2b-undone")
    _type(leg, " ")
    _enter(leg)
    time.sleep(3)
    _settle(leg)


def run(leg) -> None:
    token = f"r{int(time.time())}"
    words = f"use these colors {token}"
    button = os.environ.get("RIG_STEER_BUTTON", "") != ""
    case = os.environ.get("RIG_CASE", "")
    text_only = os.environ.get("RIG_TEXT", "") != ""
    # The homes start without a busy mode; every backend of this leg reads Steer from here on.
    for config in glob.glob(str(leg.out_dir.parent / "legs" / leg.name / "**" / ".hermes" / "config.yaml"), recursive=True):
        path = Path(config)
        text = path.read_text(encoding="utf-8-sig")
        path.write_text(text.split("display:\n")[0] + "display:\n  busy_input_mode: "
                        + ("interrupt" if button else "steer") + "\n", encoding="utf-8")
    leg.eval("location.reload()")
    time.sleep(4)
    leg.assert_redesign_shell(timeout=120)
    leg.switch_machine(os.environ.get("RIG_MACHINE") or None)
    leg.goto("/")
    leg.dismiss_first_run()
    leg.wait_for(f"!!{VISIBLE}", 60, "the composer")

    picture = leg.out_dir / f"{leg.name}-palette.png"
    _png(picture)
    work = {"stop": "[[slow: 25]]", "final": "[[slow: 10]]"}.get(case, f"[[tool-loop: {STEPS}]]")
    _type(leg, f"restyle the page {token} {work}")
    _enter(leg)
    deadline = time.monotonic() + 120
    while _steps(_rows(leg, token)) < (0 if "slow" in work else 2) or not _busy(leg):
        if time.monotonic() > deadline:
            raise TimeoutError(f"[{leg.name}] the turn never finished two steps")
        time.sleep(0.2)

    if os.environ.get("RIG_TILE"):
        # The chat moves to a split pane beside a new, empty one.
        stored = leg.eval("(async () => (await import('/src/store/session.ts')).$selectedStoredSessionId.get())()")
        leg.goto("/")
        leg.eval(f"(async () => (await import('/src/store/session-states.ts')).openSessionTile({json.dumps(stored)}, 'right', 'workspace'))()")
        time.sleep(2)
        leg.wait_for(f"{EDITORS}.length >= 2", 20, "the split pane's composer")
    time.sleep(1)
    if not text_only:
        _drop(leg, picture)
    # The fake model loops on the newest message: two more steps show the turn going on after it.
    _type(leg, words if case else f"{words} [[tool-loop: 2]]")
    leg.shot("1-attached")
    if button:
        offered = leg.eval(f"!!document.querySelector('{STEER}')")
        leg.record("steer_button", "offered" if offered else "not offered")
        if not offered:
            return
        leg.click(selector=STEER)
    else:
        _enter(leg)
    time.sleep(1.5)
    leg.record("bubble_after_send", _bubble(leg, words))
    leg.shot("2-just-after-send")
    if case == "stop":
        _stop(leg, token, words)
        return
    _settle(leg)
    if case == "undo":
        _undo(leg, words)

    rows = _rows(leg, token)
    at = [i for i, row in enumerate(rows) if row["role"] == "user" and words in (row["content"] or "")]
    leg.record("rows_with_words", len(at))
    if at:
        row = rows[at[0]]
        before = _steps(rows[:at[0]])
        leg.record("tool_steps_before_and_after", [before, _steps(rows[at[0]:])])
        # The first turn runs all its steps unless the message reached it on the way.
        leg.record("landed_in", "running turn" if before < STEPS and row["display_kind"] == "steer" else "next turn")
        leg.record("display_kind", row["display_kind"])
        leg.record("stored", (row["content"] or "")[:900])
    leg.record("bubble_settled", _bubble(leg, words))
    leg.record("shows_the_model_note", leg.eval(SHOWS_NOTE))
    leg.shot("3-settled")

    _reload(leg)
    leg.wait_for(f"document.body.innerText.includes({json.dumps(words)})", 60, "the chat after a reload")
    time.sleep(3)
    leg.record("bubble_reloaded", _bubble(leg, words))
    leg.shot("4-reloaded")
