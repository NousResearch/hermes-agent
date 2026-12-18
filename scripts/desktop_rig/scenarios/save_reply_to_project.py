"""Save to project on an assistant reply: the reply bar's button, the toast, the stored snapshot.

Seeds the leg's ``projects.db`` with a project over the rig home (a rig chat's workspace), sends a
turn, hovers the reply and records whether the bar offers Save to project; where it does, clicks it,
records the toast and the saved source, then sends a later turn and edits the snapshot to show the
saved copy keeps its origin. A second CDP session grabs frames for a continuous video:

    just desktop-rig shoot scripts/desktop_rig/scenarios/save_reply_to_project.py \\
        --expect "head.has_button=True" --expect "main.has_button=False"
"""

import json
import threading
import time

from websockets.sync.client import connect

from hermes_cli import projects_db as pdb

EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"
BUTTON = '[data-slot="aui_save-to-project"]'


def _key(leg, key, code, vk, text=None):
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=key, code=code, windowsVirtualKeyCode=vk,
                **({"text": text} if text and kind == "keyDown" else {}))
    time.sleep(0.3)


def _send(leg, text):
    leg.eval(f"{VISIBLE}.focus()")
    leg.cdp("Input.insertText", text=text)
    _key(leg, "Enter", "Enter", 13, "\r")


class _Frames(threading.Thread):
    """Grab a JPEG every ~0.2 s on its own CDP session (the scenario's socket stays request/reply)."""

    def __init__(self, leg):
        super().__init__(daemon=True)
        host, port = leg._ws.remote_address[:2]
        self._ws = connect(f"ws://{host}:{port}{leg._ws.request.path}", max_size=64 * 1024 * 1024)
        self.dir = leg.out_dir / f"frames-{leg.name}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.stop = threading.Event()
        self.count = 0

    def run(self):
        import base64
        n = 0
        while not self.stop.is_set():
            n += 1
            self._ws.send(json.dumps({"id": n, "method": "Page.captureScreenshot",
                                      "params": {"format": "jpeg", "quality": 70}}))
            while True:
                msg = json.loads(self._ws.recv(timeout=30))
                if msg.get("id") == n:
                    break
            data = msg.get("result", {}).get("data")
            if data:
                self.count += 1
                (self.dir / f"{self.count:05}.jpg").write_bytes(base64.b64decode(data))
            time.sleep(0.15)
        self._ws.close()


def _seed(leg):
    home = leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes"
    with pdb.connect_closing(home / "projects.db") as conn:
        proj = pdb.project_for_path(conn, str(home.parent))
        pid = proj.id if proj else pdb.create_project(conn, name="Tracker", folders=[str(home.parent)])
    return home / "projects.db", pid


def _hover_reply(leg):
    point = leg.eval("""(() => { const m = [...document.querySelectorAll('[data-message-role="assistant"], [data-role="assistant"]')]
        .filter(e => e.getBoundingClientRect().width > 0).pop(); if (!m) return null; m.scrollIntoView({block: 'center'});
        const r = m.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height - 8] })()""")
    if point:
        leg.cdp("Input.dispatchMouseEvent", type="mouseMoved", x=point[0], y=point[1])
    time.sleep(1.0)


def run(leg):
    leg.assert_redesign_shell(timeout=120)
    db_path, pid = _seed(leg)
    frames = _Frames(leg)
    frames.start()
    try:
        leg.goto("/")
        time.sleep(1.5)
        leg.dismiss_first_run()
        leg.wait_for(f"!!{VISIBLE}", 60, "the composer")
        _send(leg, f"Summarize the release status r{int(time.time())}")
        leg.wait_for("location.hash.length > 3", 60, "the new chat")
        leg.wait_for("""[...document.querySelectorAll('[data-message-role="assistant"], [data-role="assistant"]')]
            .some(e => e.innerText.includes('done'))""", 60, "the reply")
        time.sleep(2)
        _hover_reply(leg)
        has = bool(leg.eval(f"[...document.querySelectorAll('{BUTTON}')].some(e => e.getBoundingClientRect().width > 0)"))
        leg.record("has_button", has)
        leg.shot("reply-bar")
        if not has:
            return
        leg.click(selector=BUTTON)
        leg.wait_text("Saved to Tracker", 20)
        leg.record("toast", leg.eval("(document.body.innerText.match(/Saved to Tracker[^\\n]*/) || [''])[0]"))
        leg.shot("saved-toast")
        with pdb.connect_closing(db_path) as conn:
            saved = [s for s in pdb.list_sources(conn, pid) if s.kind == pdb.SOURCE_KIND_REPLY][-1]
        leg.record("saved_body", saved.body)
        leg.record("saved_origin", f"{bool(saved.origin_session_id)}:{bool(saved.origin_message_id)}")

        # The chat moves on and the snapshot is edited: the saved copy keeps its text and origin.
        time.sleep(3)
        _send(leg, "And the follow-up?")
        leg.wait_text("And the follow-up?", 30)
        time.sleep(5)
        with pdb.connect_closing(db_path) as conn:
            pdb.update_source(conn, pid, saved.id, body="done (edited: release is go)")
            after = pdb.get_source(conn, pid, saved.id)
        leg.record("after_body", after.body if after else None)
        leg.record("after_origin_same", bool(after) and after.origin_message_id == saved.origin_message_id)
        leg.shot("after-followup")
    finally:
        time.sleep(1)
        frames.stop.set()
        frames.join(10)
        leg.record("frames", frames.count)
