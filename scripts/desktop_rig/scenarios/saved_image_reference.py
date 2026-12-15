"""Saved image references: save a photo by name, attach it as ``@ref:<name>`` in two chats, revoke it.

Seeds a synthetic product photo into the leg's own home with ``hermes images save`` (run by this
tree's interpreter with an isolated env), then in the Desktop app: sends a message naming the photo
in a first chat, types ``@ref:`` in that chat to open the completion popover, names it again in a
second chat, removes it with ``hermes images remove`` and sends a third message. Records the sent
bubble's chip, whether the popover offered the name, and what each stored user turn carried to the
model (read from the leg's ``state.db``, read-only). ``RIG_REF_FRAMES=1`` also saves a frame per step for a video.

    just desktop-rig shoot scripts/desktop_rig/scenarios/saved_image_reference.py --run <id> \\
        --expect "refhead.chip_kind=ref" --expect "refhead.chat2_attached=True" \\
        --expect "refhead.after_revoke_attached=False"
"""

import base64
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"
TREE = Path(__file__).resolve().parents[3]


def _home(leg) -> Path:
    return leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes"


def _hermes(leg, *args) -> str:
    home = _home(leg)
    env = {"PATH": "/usr/bin:/bin", "HOME": str(home.parent), "HERMES_HOME": str(home), "LANG": "C.UTF-8",
           "PYTHONPATH": str(TREE)}
    proc = subprocess.run([sys.executable, "-m", "hermes_cli.main", "images", *args], env=env,
                          capture_output=True, text=True, encoding="utf-8", timeout=120, check=False)
    return (proc.stdout + proc.stderr).strip()


def _photo(path: Path) -> Path:
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (640, 480), (236, 228, 214))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((220, 140, 400, 380), 24, fill=(196, 64, 52))
    d.ellipse((380, 200, 470, 300), outline=(196, 64, 52), width=18)
    d.rectangle((240, 230, 380, 260), fill=(250, 240, 230))
    img.save(path)
    return path


class Frames:
    def __init__(self, leg):
        self.leg, self.n = leg, 0
        self.dir = leg.out_dir / f"{leg.name}-frames"
        self.on = os.environ.get("RIG_REF_FRAMES") == "1"
        if self.on:
            self.dir.mkdir(exist_ok=True)

    def grab(self, hold: float = 0.0) -> None:
        if not self.on:
            return
        end = time.monotonic() + hold
        while True:
            data = self.leg.cdp("Page.captureScreenshot", format="png")["data"]
            (self.dir / f"{self.n:05d}.png").write_bytes(base64.b64decode(data))
            self.n += 1
            if time.monotonic() >= end:
                return
            time.sleep(0.2)


def _key(leg, key, code, vk, text=None):
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=key, code=code, windowsVirtualKeyCode=vk,
                **({"text": text} if text and kind == "keyDown" else {}))
    time.sleep(0.25)


def _new_chat(leg) -> None:
    _key(leg, "Escape", "Escape", 27)
    leg.goto("/")
    deadline = time.monotonic() + 60
    while not leg.eval(f"!!{VISIBLE}") and time.monotonic() < deadline:
        time.sleep(1.5)
        leg.dismiss_first_run()
    leg.wait_for(f"!!{VISIBLE}", 10, "the composer")
    # The return-visit check-in card is not part of this flow: retire it the way its Dismiss does.
    leg.eval("import('/src/store/check-in.ts').then(m => m.dismissCheckIn())")
    for _ in range(2):  # a restored draft can land after the first clear
        leg.eval(f"{VISIBLE}.focus()")
        leg.eval("document.execCommand('selectAll'); document.execCommand('delete')")
        time.sleep(0.8)


def _type(leg, frames, text: str) -> None:
    """Type word by word; a whole ``@ref:<name> `` token lands at once, so a new chat's composer
    (which has no session to complete against yet) never opens its empty @ popover on camera."""
    for word in text.split(" "):
        chunk = word + " "
        for piece in ([chunk] if word.startswith("@ref:") and word != "@ref:" else list(chunk)):
            leg.cdp("Input.insertText", text=piece)
            time.sleep(0.03)
            frames.grab()


def _send_and_wait(leg, frames) -> str:
    before = leg.eval("document.querySelectorAll('[data-role=\"assistant\"]').length")
    _key(leg, "Enter", "Enter", 13, "\r")
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        frames.grab()
        if leg.eval(f"document.querySelectorAll('[data-role=\"assistant\"]').length > {before}"):
            break
        time.sleep(0.5)
    frames.grab(hold=1.5)
    return leg.eval("""(() => { const u = [...document.querySelectorAll('[data-slot="aui_user-message-root"]')];
        return u.length ? u[u.length - 1].innerText : '' })()""") or ""


def _stored_turn(leg, token: str) -> str:
    """The user row the model read for the message carrying *token* (read-only)."""
    db = _home(leg) / "state.db"
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)  # health: allow HX015 -- read-only probe of a rig leg's db
        try:
            rows = con.execute("SELECT content FROM messages WHERE role='user' AND content LIKE ? ORDER BY id DESC LIMIT 1",
                               (f"%{token}%",)).fetchall()
        finally:
            con.close()
        if rows:
            return rows[0][0] or ""
        time.sleep(1)
    return ""


def run(leg):
    frames = Frames(leg)
    token = f"r{int(time.time())}"
    photo = _photo(leg.out_dir.parent / f"{leg.name}-product.png")
    leg.record("save", _hermes(leg, "save", str(photo), "--name", "product", "--replace"))
    library = str(_home(leg) / "image_references" / "product-")  # saved copies are content-named

    # Chat 1: a message naming the saved photo, then the @ popover in that (now stored) chat.
    _new_chat(leg)
    frames.grab(hold=1.0)
    _type(leg, frames, f"{token}a Make a summer poster with @ref:product on a beach")
    bubble = _send_and_wait(leg, frames)
    leg.record("chip_kind", leg.eval("""(() => { const u = [...document.querySelectorAll('[data-slot="aui_user-message-root"]')].pop();
        const c = u && u.querySelector('[data-ref]'); return c ? c.getAttribute('data-ref') : '' })()""") or "")
    leg.record("chat1_bubble", bubble[:300])
    stored_chat1 = _stored_turn(leg, f"{token}a")  # distinct marker: later turns carry {token}b / {token}c
    leg.record("chat1_attached", library in stored_chat1)
    leg.shot("chat1")
    leg.eval(f"{VISIBLE}.focus()")
    _type(leg, frames, "Now a square version with")
    leg.cdp("Input.insertText", text="@ref:")
    time.sleep(2.0)
    frames.grab(hold=1.5)
    leg.record("popover", leg.eval("document.body.innerText.includes('saved image \u00b7')"))
    leg.shot("popover")
    _key(leg, "Escape", "Escape", 27)
    leg.eval("document.execCommand('selectAll'); document.execCommand('delete')")

    # Chat 2: the same name in a brand-new chat.
    _new_chat(leg)
    _type(leg, frames, f"{token}b Use @ref:product as the label photo")
    _send_and_wait(leg, frames)
    stored = _stored_turn(leg, f"{token}b")
    leg.record("chat2_attached", library in stored)
    leg.record("chat2_disclosure", next((line for line in stored.splitlines() if "image generation" in line), ""))
    leg.shot("chat2")

    # Revoke, then try once more.
    leg.record("remove", _hermes(leg, "remove", "product"))
    _new_chat(leg)
    _type(leg, frames, f"{token}c Again with @ref:product")
    _send_and_wait(leg, frames)
    stored = _stored_turn(leg, f"{token}c")
    leg.record("after_revoke_attached", library in stored)
    leg.record("after_revoke_warning", next((line for line in stored.splitlines() if "@ref:product:" in line), ""))
    leg.shot("revoked")
    leg.record("frames", frames.n)
    leg.record("stored_chat1", json.dumps(stored_chat1[-600:]))
