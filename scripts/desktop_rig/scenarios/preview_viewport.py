"""Responsive check in the in-app browser: drive_preview action=viewport, end to end.

A real turn (the rig model scripted with ``rig-tools:``) opens a synthetic drawer page in the
Browser pane, then asks for a phone viewport while the turn is held open (``rig-hold:``), so
the shot shows the page at that width. Records what the guest page itself measures
(innerWidth/innerHeight/devicePixelRatio, horizontal overflow) and the viewport pill, then the
same after the turn settles (restore), after a Stop mid-check (restore on cancellation) and at
desktop width.

``RIG_VIEWPORT_FRAMES=<dir>`` also writes a ~4 fps PNG sequence of the whole flow (one leg)
for an MP4. Run it against a ``--scale 2`` rig for the high-DPI case:

    just desktop-rig shoot scripts/desktop_rig/scenarios/preview_viewport.py \\
        --expect "vphead.mobile_guest=390x844" --expect "vphead.after_turn_pill=none"
"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"
PILL = "[data-preview-viewport]"
# The visible preview page (a re-shoot leaves the previous run's tab mounted, hidden).
GUEST = "[...document.querySelectorAll('webview')].find(w => w.getBoundingClientRect().width > 0)"

PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Acme Console</title>
<style>
body{margin:0;font:15px system-ui,sans-serif;color:#111827;background:#f3f4f6}
header{display:flex;align-items:center;justify-content:space-between;padding:12px 18px;background:#111827;color:#fff}
#size{font:12px ui-monospace,monospace;background:#374151;padding:3px 8px;border-radius:999px}
.layout{display:flex}
nav.drawer{width:220px;min-height:100vh;background:#fff;border-right:1px solid #e5e7eb;padding:16px}
nav.drawer a{display:block;padding:8px 10px;border-radius:8px;color:#374151;text-decoration:none}
nav.drawer a.on{background:#eef2ff;color:#3730a3;font-weight:600}
main{flex:1;padding:20px}
.promo{width:520px;background:#fde68a;border:1px solid #f59e0b;border-radius:10px;padding:12px 14px;margin-bottom:16px}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
.card{background:#fff;border:1px solid #e5e7eb;border-radius:12px;padding:16px;min-height:80px}
.burger{display:none}
@media (max-width:700px){.layout{display:block}nav.drawer{display:none}.burger{display:inline}.cards{grid-template-columns:1fr}}
</style>
<header><b><span class=burger>&#9776; </span>Acme Console</b><span id=size></span></header>
<div class=layout><nav class=drawer><a class=on href=#>Overview</a><a href=#>Orders</a><a href=#>Customers</a>
<a href=#>Reports</a><a href=#>Settings</a></nav>
<main><div class=promo>Upgrade banner: this box is a fixed 520px wide.</div>
<div class=cards><div class=card>Orders today<br><b>128</b></div><div class=card>Revenue<br><b>$4,210</b></div>
<div class=card>Returns<br><b>3</b></div></div></main></div>
<script>const m=a=>{let l=0,h=20000;while(h-l>1){const x=(l+h)>>1;matchMedia('(min-'+a+': '+x+'px)').matches?l=x:h=x}return l}
const s=()=>{size.textContent=m('width')+'\\u00d7'+m('height')+' @'+devicePixelRatio+'x'};s();addEventListener('resize',s)</script>
"""


def _serve() -> tuple[str, subprocess.Popen]:
    root = Path(tempfile.mkdtemp(prefix="vp-", dir=os.environ.get("TMPDIR")))
    (root / "index.html").write_text(PAGE, encoding="utf-8")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = subprocess.Popen([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1"], cwd=root,
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                return f"http://127.0.0.1:{port}/", server
        time.sleep(0.2)
    raise RuntimeError("demo page server did not start")


def _key(leg, key, code, vk):
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=key, code=code, windowsVirtualKeyCode=vk)
    time.sleep(0.3)


def _bridged(name: str, args: dict) -> str:
    """rig-tools for a deferred desktop tool, called through tool_call as a model would."""
    return "rig-tools: " + json.dumps([["tool_call", {"calls": [{"name": name, "arguments": args}]}]])


def _send(leg, text):
    leg.wait_for(f"!!{VISIBLE}", 30, "the composer")
    leg.eval(f"{VISIBLE}.focus()")
    leg.eval("document.execCommand('selectAll'); document.execCommand('delete')")
    leg.cdp("Input.insertText", text=text)
    time.sleep(0.4)
    _key(leg, "Enter", "Enter", 13)


# What the page's media queries see (min-width/min-height bisected), plus its pixel ratio.
_MEDIA = ("(() => { const m = a => { let l = 0, h = 20000; while (h - l > 1) { const x = (l + h) >> 1; "
          "matchMedia('(min-' + a + ': ' + x + 'px)').matches ? l = x : h = x } return l }; "
          "return m('width') + 'x' + m('height') + '@' + devicePixelRatio })()")


def _guest(leg) -> str:
    size = leg.eval(f"(async () => {{ const w = {GUEST}; if (!w) return 'none'; try {{ return await "
                    f"w.executeJavaScript({json.dumps(_MEDIA)}) }} catch (e) {{ return 'err' }} }})()")
    return size or "none"


def _pill(leg) -> str:
    return leg.eval(f"document.querySelector('{PILL}')?.getAttribute('data-preview-viewport') || 'none'")


def _busy(leg) -> bool:
    return bool(leg.eval("(async () => { const s = await import('/src/store/session-states.ts'); "
                         "return Object.values(s.$sessionStates.get()).some(x => x.busy) })()"))


def _wait_idle(leg, timeout=60):
    leg.wait_for("(async () => { const s = await import('/src/store/session-states.ts'); "
                 "return !Object.values(s.$sessionStates.get()).some(x => x.busy) })()", timeout, "the turn to settle")


def _last_tool_result(leg) -> str:
    db = leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes" / "state.db"
    import sqlite3
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        row = con.execute("SELECT content FROM messages WHERE role='tool' ORDER BY id DESC LIMIT 1").fetchone()
    finally:
        con.close()
    return (row or [""])[0] or ""


class _Frames:
    """~4 fps full-window PNGs for the MP4 (one leg only)."""

    def __init__(self, leg, out: str | None):
        self.leg, self.out, self.n, self.stop = leg, Path(out) if out else None, 0, threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        import base64
        while not self.stop.is_set():
            try:
                data = self.leg.cdp("Page.captureScreenshot", format="png")["data"]
                (self.out / f"f{self.n:05d}.png").write_bytes(base64.b64decode(data))
                self.n += 1
            except Exception:
                pass
            self.stop.wait(0.25)

    def __enter__(self):
        if self.out:
            # One CDP socket: serialise the grabber's calls with the scenario's.
            lock, call = threading.Lock(), self.leg.cdp

            def serial(method, **params):
                with lock:
                    return call(method, **params)

            self.leg.cdp = serial
            self.out.mkdir(parents=True, exist_ok=True)
            self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        if self.out:
            self.thread.join(5)


def run(leg):
    url, server = _serve()
    frames_for = os.environ.get("RIG_VIEWPORT_FRAMES_LEG", "")
    frames = os.environ.get("RIG_VIEWPORT_FRAMES") if leg.name == frames_for else None
    try:
        # The rig's page-wide metrics override (1440x900 @1x) also reaches the preview's
        # guest page and would pin it, so this scenario drives the window at its real size
        # and pixel ratio instead.
        leg.cdp("Emulation.clearDeviceMetricsOverride")
        time.sleep(1.0)
        leg.record("window", leg.eval("innerWidth + 'x' + innerHeight + '@' + devicePixelRatio"))
        _key(leg, "Escape", "Escape", 27)
        leg.goto("/")
        deadline = time.monotonic() + 60
        while not leg.eval(f"!!{VISIBLE}") and time.monotonic() < deadline:
            time.sleep(1.5)
            leg.dismiss_first_run()
        with _Frames(leg, frames):
            _send(leg, "Open the Acme console in the preview. " + _bridged("desktop_preview", {"action": "open", "url": url}))
            leg.wait_for(f"!!{GUEST}", 40, "the preview webview")
            _wait_idle(leg)
            time.sleep(2.5)
            leg.record("pane_guest", _guest(leg))
            leg.shot("1-pane-size")

            _send(leg, "Check the drawer at phone width. "
                  + _bridged("drive_preview", {"action": "viewport", "size": "mobile"}) + " rig-hold: 9")
            time.sleep(4.5)
            leg.record("mobile_guest", _guest(leg).split("@")[0])
            leg.record("mobile_dpr", _guest(leg).split("@")[-1])
            leg.record("mobile_pill", _pill(leg))
            leg.record("mobile_busy", _busy(leg))
            leg.record("mobile_badge", leg.eval("document.querySelector('[data-preview-viewport]')"
                                                "?.getAttribute('data-preview-viewport-measured') || 'none'"))
            leg.record("mobile_drawer", leg.eval(f"{GUEST}.executeJavaScript("
                                                 "\"getComputedStyle(document.querySelector('nav.drawer')).display\")"))
            leg.shot("2-mobile-during-turn")
            _wait_idle(leg)
            leg.record("mobile_tool_result", _last_tool_result(leg)[:600])
            time.sleep(1.0)
            leg.record("after_turn_guest", _guest(leg).split("@")[0])
            leg.record("after_turn_pill", _pill(leg))
            leg.shot("3-after-turn")

            _send(leg, "Check it at desktop width. "
                  + _bridged("drive_preview", {"action": "viewport", "size": "desktop"}) + " rig-hold: 7")
            time.sleep(4.0)
            leg.record("desktop_guest", _guest(leg).split("@")[0])
            leg.record("desktop_pill", _pill(leg))
            leg.record("desktop_drawer", leg.eval(f"{GUEST}.executeJavaScript("
                                                  "\"getComputedStyle(document.querySelector('nav.drawer')).display\")"))
            leg.shot("4-desktop-during-turn")
            _wait_idle(leg)
            leg.record("desktop_tool_result", _last_tool_result(leg)[:600])

            _send(leg, "Phone width at a 3x pixel ratio. "
                  + _bridged("drive_preview", {"action": "viewport", "size": "mobile@3"}) + " rig-hold: 7")
            time.sleep(4.0)
            leg.record("scale_guest", _guest(leg))
            leg.record("scale_badge", leg.eval("document.querySelector('[data-preview-viewport]')"
                                               "?.getAttribute('data-preview-viewport-measured') || 'none'"))
            leg.shot("4b-mobile-3x")
            _wait_idle(leg)
            leg.record("scale_tool_result", _last_tool_result(leg)[:600])
            time.sleep(1.0)
            leg.record("scale_after_guest", _guest(leg))

            _send(leg, "Phone width again, then wait. "
                  + _bridged("drive_preview", {"action": "viewport", "size": "390x844"}) + " rig-hold: 40")
            time.sleep(4.0)
            leg.record("cancel_before_guest", _guest(leg).split("@")[0])
            leg.record("cancel_before_pill", _pill(leg))
            leg.click(selector="button.portal-composer-stop", timeout=10)  # the composer's Stop, a real click
            leg.record("cancel_control", "composer Stop")
            _wait_idle(leg, 30)
            time.sleep(1.0)
            leg.record("cancel_after_guest", _guest(leg).split("@")[0])
            leg.record("cancel_after_pill", _pill(leg))
            leg.shot("5-after-stop")
    finally:
        server.terminate()
        server.wait(5)
    leg.record("frames", json.dumps({"dir": frames}) if frames else "")
