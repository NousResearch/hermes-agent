"""Rank a chat's tracked goal among its siblings: keyboard move to first, then a stale move after an edit elsewhere.

Each leg makes one real chat against the rig's fake model, tracks three top-level goals with the tree's own
``hermes_cli.goals.portfolio`` and links the last (least active) one, "File taxes", to the chat. On head the
Priority section lists them; Alt+Home on "File taxes" must move it first on screen and in the store. Then a
second process renames "Write docs" and reorders the store behind the window's back (no refocus, so the
section still shows the old order); Alt+End on "File taxes" must be refused unwritten, and the section must
reload to the stored order with the new title and say so. The base leg shows the same chat without a Priority
section. A second CDP session records the window continuously (about 8 fps) for the whole leg.

    just desktop-rig shoot scripts/desktop_rig/scenarios/goal_priority_rank.py \\
        --expect "head.section=True" --expect "head.moved_first=True" --expect "head.conflict_refused=True" \\
        --expect "head.reloaded_with_rename=True" --expect "head.titles_clipped=False" --expect "base.section=False"
"""

import base64
import json
import threading
import time

import importlib.util
from pathlib import Path

from websockets.sync.client import connect

_spec = importlib.util.spec_from_file_location("goal_related_chats", Path(__file__).with_name("goal_related_chats.py"))
_related = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_related)
_hermes_py, _new_chat, _open, _refocus = _related._hermes_py, _related._new_chat, _related._open, _related._refocus

SECTION = "[...document.querySelectorAll('[data-slot=\"status-section\"]')].find(e => e.innerText.startsWith('Priority'))"
ROWS = "[...document.querySelectorAll('[data-goal-rank] [data-goal-title]')].map(e => e.textContent)"


class _Recorder:
    """Continuous capture on its own CDP socket: frames land at wall-clock pace, not per step."""

    def __init__(self, leg, fps: float = 8.0):
        host, port = leg._ws.remote_address[:2]
        self._ws = connect(f"ws://{host}:{port}{leg._ws.request.path}", max_size=128 * 1024 * 1024)
        self._dir = leg.out_dir / f"{leg.name}-video"
        self._dir.mkdir(exist_ok=True)
        self._gap = 1.0 / fps
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        n = 0
        while not self._stop.is_set():
            started = time.time()
            n += 1
            self._ws.send(json.dumps({"id": n, "method": "Page.captureScreenshot", "params": {"format": "jpeg", "quality": 85}}))
            while True:
                msg = json.loads(self._ws.recv(timeout=30))
                if msg.get("id") == n:
                    break
            data = msg.get("result", {}).get("data")
            if data:
                (self._dir / f"{time.time():.3f}.jpg").write_bytes(base64.b64decode(data))
            time.sleep(max(0.0, self._gap - (time.time() - started)))

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=40)
        self._ws.close()


def _key(leg, goal_id: str, key: str, code: str, vk: int) -> None:
    leg.eval(f"document.querySelector('[data-goal-rank=\"{goal_id}\"]').focus()")
    for kind in ("rawKeyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=key, code=code, windowsVirtualKeyCode=vk, modifiers=1)
    time.sleep(1.5)


def _stored(leg, goal_id: str) -> list:
    return json.loads(_hermes_py(leg, f"""
import json
from hermes_cli.goals import portfolio
print(json.dumps([g.title for g in portfolio.siblings({goal_id!r})[1]]))
"""))


def run(leg):
    recorder = _Recorder(leg)
    try:
        _run(leg)
    finally:
        time.sleep(1.5)
        recorder.stop()


def _run(leg):
    is_head = not leg.name.endswith("base")
    chat = _new_chat(leg, f"taxes {int(time.time())}")
    ids = json.loads(_hermes_py(leg, f"""
import json
from hermes_state import SessionDB
from hermes_cli.goals import portfolio
db = SessionDB(); db.set_session_title({chat!r}, 'Gather tax documents'); db.close()
goals = [portfolio.track(t) for t in ('Ship v2', 'Write docs', 'File taxes')]
portfolio.link_session(goals[2].id, {chat!r})
print(json.dumps([g.id for g in goals]))
"""))
    _ship, docs, taxes = ids
    leg.record("goal_ids", ids)
    _open(leg, chat)
    _refocus(leg)
    if is_head:
        leg.wait_for(f"({ROWS}).length === 3", 30, "the priority section")
    time.sleep(2)
    leg.record("section", bool(leg.eval(f"!!({SECTION})")))
    leg.record("rows_before", leg.eval(ROWS))
    leg.shot("priority-before")
    if not is_head:
        return

    _key(leg, taxes, "Home", "Home", 36)
    leg.wait_for(f"({ROWS})[0] === 'File taxes'", 10, "File taxes first on screen")
    time.sleep(1)
    leg.record("rows_after_move", leg.eval(ROWS))
    leg.record("stored_after_move", _stored(leg, taxes))
    leg.record("moved_first", _stored(leg, taxes) == ["File taxes", "Ship v2", "Write docs"])
    # Titles must be readable, not clipped by the row layout (a short title fits a 1440 px window whole).
    leg.record("titles_clipped", leg.eval("[...document.querySelectorAll('[data-goal-title]')]"
                                          ".some(e => e.scrollWidth > e.clientWidth || e.clientWidth < 40)"))
    leg.shot("priority-moved-first")

    # Another process: rename a goal and move it first. The window is not refocused, so it keeps the old view.
    _hermes_py(leg, f"""
from hermes_cli.goals import portfolio
portfolio.edit({docs!r}, title='Write the v2 docs')
portfolio.reorder({docs!r}, 'first')
print('ok')
""")
    time.sleep(1)
    leg.record("rows_before_stale_move", leg.eval(ROWS))
    _key(leg, taxes, "End", "End", 35)
    leg.wait_for("!!document.querySelector('[data-goal-priority-notice=\"reloaded\"]')", 15, "the reload notice")
    time.sleep(1)
    stored = _stored(leg, taxes)
    rows = leg.eval(ROWS)
    leg.record("stored_after_stale_move", stored)
    leg.record("rows_after_stale_move", rows)
    leg.record("conflict_refused", stored == ["Write the v2 docs", "File taxes", "Ship v2"])
    leg.record("reloaded_with_rename", rows == stored)
    leg.record("notice", leg.eval("document.querySelector('[data-goal-priority-notice]')?.textContent"))
    leg.shot("priority-conflict-reloaded")
