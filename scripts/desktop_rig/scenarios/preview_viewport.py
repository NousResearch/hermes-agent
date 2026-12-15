"""Responsive check in the in-app browser: drive_preview action=viewport, end to end.

A real turn (the rig model scripted with ``rig-tools:``) opens a synthetic drawer page in the
Browser pane, then asks for a phone viewport while the turn is held open (``rig-hold:``), so
the shot shows the page at that width. Records what the guest page itself measures
(innerWidth/innerHeight/devicePixelRatio, horizontal overflow) and the viewport pill, then the
same after the turn settles (restore), after a Stop mid-check (restore on cancellation) and at
desktop width. Last, a right-to-left page overflowing leftward: the tool result must name the
element past the left edge (``rtl_tool_result``).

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
# This run's preview page (a re-shoot leaves the previous run's tab mounted); run() pins its URL.
GUEST = "[...document.querySelectorAll('webview')].find(w => w.getBoundingClientRect().width > 0)"


def _pin_guest(url: str) -> None:
    global GUEST
    ours = f"[...document.querySelectorAll('webview')].filter(w => w.src.startsWith({json.dumps(url)}))"
    # The shown tab first: after the RTL step this run has two tabs mounted.
    GUEST = f"({ours}.find(w => w.getBoundingClientRect().width > 0) || {ours}[0])"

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

# A right-to-left page whose banner reaches past the LEFT edge at phone width.
RTL_PAGE = """<!doctype html><html dir=rtl lang=ar><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>Acme RTL</title>
<style>body{margin:0;font:15px system-ui,sans-serif}.promo{width:560px;background:#fde68a;padding:12px}</style>
<main><h1>Acme</h1><div class=promo>RTL banner: a fixed 560px wide.</div></main></html>
"""


def _serve() -> tuple[str, subprocess.Popen]:
    root = Path(tempfile.mkdtemp(prefix="vp-", dir=os.environ.get("TMPDIR")))
    (root / "index.html").write_text(PAGE, encoding="utf-8")
    (root / "rtl.html").write_text(RTL_PAGE, encoding="utf-8")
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
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)  # health: allow HX015 -- the rig leg's throwaway home, read-only
    try:
        row = con.execute("SELECT content FROM messages WHERE role='tool' ORDER BY id DESC LIMIT 1").fetchone()
    finally:
        con.close()
    return (row or [""])[0] or ""


def _await_measured(leg, want: str, timeout: float = 12.0) -> str:
    """Poll until the pane's badge reports the size the page measured (main never shows one)."""
    deadline = time.monotonic() + timeout
    seen = "none"
    while time.monotonic() < deadline:
        seen = leg.eval("document.querySelector('[data-preview-viewport]')"
                        "?.getAttribute('data-preview-viewport-measured') || 'none'")
        if seen.startswith(want):
            break
        time.sleep(0.3)
    time.sleep(0.6)  # one more paint so the shot shows the page at the new size
    return seen


def _open_last_tool_result(leg) -> str:
    """Expand the newest tool row so the shot shows what the tool answered (overflow, size)."""
    # Tool calls fold into the turn's "Worked for Ns" summary: open it, then its tool row.
    summary = "[...document.querySelectorAll('[data-slot=\"aui_turn-work-summary\"]')].pop()"
    leg.eval(f"(() => {{ const s = {summary}; const b = s && (s.matches('button') ? s : s.querySelector('button')); "
             "b && b.click() })()")
    time.sleep(0.8)
    leg.eval(f"(() => {{ const s = {summary}; const b = s && [...s.parentElement.querySelectorAll('button')]"
             ".filter(x => /Drive Preview/.test(x.innerText)).pop(); b && b.click() })()")
    time.sleep(0.8)
    return "overflow" if leg.eval("document.body.innerText.includes('Horizontal overflow')") else "hidden"


class _Frames:
    """~4 fps full-window PNGs for the MP4 (one leg only)."""

    def __init__(self, leg, out: str | None):
        self.leg, self.out, self.n, self.missed, self.stop = leg, Path(out) if out else None, 0, 0, threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        import base64
        out = self.out
        assert out is not None  # started only with a frames dir
        while not self.stop.is_set():
            try:
                data = self.leg.cdp("Page.captureScreenshot", format="png")["data"]
            except (RuntimeError, TimeoutError):  # a capture refused mid-navigation: skip that frame
                self.missed += 1
            else:
                (out / f"f{self.n:05d}.png").write_bytes(base64.b64decode(data))
                self.n += 1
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


def _popout_page(leg, timeout: float = 20.0):
    """A second CDP session on the popped-out Browser window, or None."""
    from scripts.desktop_rig.cdp import Leg

    port = leg._ws.socket.getpeername()[1]
    main = leg.eval("location.href")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        pages = [t for t in leg.cdp("Target.getTargets")["targetInfos"]
                 if t["type"] == "page" and t["url"] != main and not t["url"].startswith("devtools")]
        hosts = [t for t in pages if "popout" in t["url"].lower() or "browser" in t["url"].lower()] or pages
        for target in hosts:
            win = Leg.__new__(Leg)
            win.name, win.out_dir, win.shots, win.records, win._next = leg.name, leg.out_dir, {}, {}, 0
            from websockets.sync.client import connect
            win._ws = connect(f"ws://127.0.0.1:{port}/devtools/page/{target['targetId']}",
                              max_size=128 * 1024 * 1024, open_timeout=20)
            if win.eval(f"!!{GUEST}"):
                return win
            win.close()
        time.sleep(0.5)
    return None


def _popout_cancel(leg) -> None:
    """Pop the Browser out, size it from the chat's turn, Stop the turn: the pop-out restores."""
    import base64

    # The Browser's "More actions" menu opens on a real pointer press, then "Pop out".
    at = leg.eval(f"(() => {{ const w = {GUEST}; if (!w) return null; const g = w.getBoundingClientRect(); "
                  "const b = [...document.querySelectorAll('button[aria-label=\"More actions\"]')].find(x => { "
                  "const r = x.getBoundingClientRect(); return r.width > 0 && r.left >= g.left && r.right <= g.right + 4 }); "
                  "if (!b) return null; "
                  "const r = b.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2] })()")
    for kind in ("mousePressed", "mouseReleased") if at else ():
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=at[0], y=at[1], button="left", clickCount=1)
    time.sleep(0.8)
    clicked = leg.eval("(() => { const m = [...document.querySelectorAll('[role=menuitem]')]"
                       ".find(x => x.innerText.trim() === 'Pop out'); m && m.click(); return !!m })()")
    leg.record("popout_clicked", bool(clicked))
    win = _popout_page(leg) if clicked else None
    leg.record("popout_window", bool(win))
    if not win:
        return
    try:
        leg.record("popout_before_guest", _guest(win).split("@")[0])
        _send(leg, "Phone width in the popped-out Browser, then wait. "
              + _bridged("drive_preview", {"action": "viewport", "size": "mobile"}) + " rig-hold: 40")
        _await_measured(win, "390x844")
        leg.record("popout_during_guest", _guest(win).split("@")[0])
        path = leg.out_dir / f"{leg.name}-6-popout-during-turn.png"
        path.write_bytes(base64.b64decode(win.cdp("Page.captureScreenshot", format="png")["data"]))
        leg.shots["6-popout-during-turn"] = str(path)
        leg.click(selector="button.portal-composer-stop", timeout=10)
        _wait_idle(leg, 30)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and _guest(win).startswith("390x844"):
            time.sleep(0.4)
        time.sleep(0.8)
        leg.record("popout_after_stop_guest", _guest(win).split("@")[0])
        path = leg.out_dir / f"{leg.name}-7-popout-after-stop.png"
        path.write_bytes(base64.b64decode(win.cdp("Page.captureScreenshot", format="png")["data"]))
        leg.shots["7-popout-after-stop"] = str(path)
        _popout_late_ack(leg, win)
    finally:
        win.close()


# Held in the pop-out: its next viewport measurement answers this many seconds late.
_LATE_ACK_S = 8


def _popout_late_ack(leg, win) -> None:
    """Stop lands before the pop-out acknowledges, and the chat starts its next turn at once.

    The pop-out's page measurement is held ``_LATE_ACK_S`` seconds (a wrapped script runner,
    one call), so its "applied" reply reaches the chat window after Stop AND after the same
    chat's new turn began. The phone size belongs to the stopped turn: it must not survive
    into the new one.
    """
    import base64

    staged = win.eval(
        "(async () => { const t = await import('/src/app/chat/right-rail/preview-active-tab.ts'); "
        "const r = await import('/src/app/chat/right-rail/preview-script-runner.ts'); "
        "const tab = t.activePreviewTabFor(); const run = r.activePreviewScriptRunner(); if (!tab || !run) return false; "
        "let held = false; const late = Object.assign(async (code, signal) => { "
        "if (!held && code.includes('mediaSize')) { held = true; window.__lateAckHeldAt = Date.now(); "
        f"await new Promise(ok => setTimeout(ok, {_LATE_ACK_S * 1000})); return run(code) }} "
        "return run(code, signal) }, { withActivity: run.withActivity }); "
        "r.registerPreviewScriptRunner(tab.id, late); window.__lateAckRestore = () => r.registerPreviewScriptRunner(tab.id, run); "
        "return true })()")
    leg.record("late_ack_staged", bool(staged))
    if not staged:
        return
    _send(leg, "Phone width in the pop-out once more. "
          + _bridged("drive_preview", {"action": "viewport", "size": "mobile"}) + " rig-hold: 40")
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline and not win.eval("!!window.__lateAckHeldAt"):
        time.sleep(0.2)
    leg.record("late_ack_held", bool(win.eval("!!window.__lateAckHeldAt")))
    leg.record("late_ack_during_guest", _guest(win).split("@")[0])
    leg.click(selector="button.portal-composer-stop", timeout=10)
    _wait_idle(leg, 30)
    # The same chat's next turn starts before the pop-out answers the stopped one.
    _send(leg, "Next question in this chat, no resize. rig-hold: 25")
    leg.wait_for("(async () => { const s = await import('/src/store/session-states.ts'); "
                 "return Object.values(s.$sessionStates.get()).some(x => x.busy) })()", 15, "the next turn")
    while win.eval(f"Date.now() - window.__lateAckHeldAt < {_LATE_ACK_S * 1000 + 2500}"):
        time.sleep(0.3)
    leg.record("late_ack_next_turn_busy", _busy(leg))
    leg.record("late_ack_next_turn_guest", _guest(win).split("@")[0])
    path = leg.out_dir / f"{leg.name}-8-popout-late-ack-next-turn.png"
    path.write_bytes(base64.b64decode(win.cdp("Page.captureScreenshot", format="png")["data"]))
    leg.shots["8-popout-late-ack-next-turn"] = str(path)
    leg.click(selector="button.portal-composer-stop", timeout=10)
    _wait_idle(leg, 30)
    win.eval("window.__lateAckRestore && window.__lateAckRestore()")


def run(leg):
    url, server = _serve()
    _pin_guest(url)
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
                  + _bridged("drive_preview", {"action": "viewport", "size": "mobile"}) + " rig-hold: 15")
            _await_measured(leg, "390x844")
            leg.shot("2-mobile-during-turn")
            leg.record("mobile_guest", _guest(leg).split("@")[0])
            leg.record("mobile_dpr", _guest(leg).split("@")[-1])
            leg.record("mobile_pill", _pill(leg))
            leg.record("mobile_busy", _busy(leg))
            leg.record("mobile_badge", leg.eval("document.querySelector('[data-preview-viewport]')"
                                                "?.getAttribute('data-preview-viewport-measured') || 'none'"))
            leg.record("mobile_drawer", leg.eval(f"{GUEST}.executeJavaScript("
                                                 "\"getComputedStyle(document.querySelector('nav.drawer')).display\")"))
            _wait_idle(leg)
            leg.record("mobile_tool_result", _last_tool_result(leg)[:600])
            time.sleep(1.0)
            leg.record("after_turn_guest", _guest(leg).split("@")[0])
            leg.record("after_turn_pill", _pill(leg))
            leg.record("after_turn_result_row", _open_last_tool_result(leg))
            leg.shot("3-after-turn")

            _send(leg, "Check it at desktop width. "
                  + _bridged("drive_preview", {"action": "viewport", "size": "desktop"}) + " rig-hold: 15")
            _await_measured(leg, "1440x900")
            leg.shot("4-desktop-during-turn")
            leg.record("desktop_guest", _guest(leg).split("@")[0])
            leg.record("desktop_pill", _pill(leg))
            leg.record("desktop_drawer", leg.eval(f"{GUEST}.executeJavaScript("
                                                  "\"getComputedStyle(document.querySelector('nav.drawer')).display\")"))
            _wait_idle(leg)
            leg.record("desktop_tool_result", _last_tool_result(leg)[:600])

            _send(leg, "Phone width at a 3x pixel ratio. "
                  + _bridged("drive_preview", {"action": "viewport", "size": "mobile@3"}) + " rig-hold: 15")
            _await_measured(leg, "390x844@3")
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
            _await_measured(leg, "390x844")
            leg.record("cancel_before_guest", _guest(leg).split("@")[0])
            leg.record("cancel_before_pill", _pill(leg))
            leg.click(selector="button.portal-composer-stop", timeout=10)  # the composer's Stop, a real click
            leg.record("cancel_control", "composer Stop")
            _wait_idle(leg, 30)
            time.sleep(1.0)
            leg.record("cancel_after_guest", _guest(leg).split("@")[0])
            leg.record("cancel_after_pill", _pill(leg))
            leg.shot("5-after-stop")

            # A right-to-left page in the docked pane: the overflow note names the left edge.
            # (Before the pop-out: a popped-out Browser keeps showing its own tab.)
            _send(leg, "Open the RTL page and check it at phone width. "
                  + "rig-tools: " + json.dumps([
                      ["tool_call", {"calls": [{"name": "desktop_preview",
                                                "arguments": {"action": "open", "url": url + "rtl.html"}}]}],
                      ["tool_call", {"calls": [{"name": "drive_preview",
                                                "arguments": {"action": "viewport", "size": "mobile"}}]}]]) + " rig-hold: 6")
            _await_measured(leg, "390x844")
            leg.shot("5b-rtl-mobile")
            _wait_idle(leg, 60)
            leg.record("rtl_tool_result", _last_tool_result(leg)[:600])
            _send(leg, "Back to the Acme console. " + _bridged("desktop_preview", {"action": "open", "url": url}))
            _wait_idle(leg, 60)
            time.sleep(1.5)
            _popout_cancel(leg)
    finally:
        server.terminate()
        server.wait(5)
    leg.record("frames", json.dumps({"dir": frames}) if frames else "")
