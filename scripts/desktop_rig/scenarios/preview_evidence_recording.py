"""Evidence walkthrough of the selected Browser tab (DEV-051).

Serves a local checkout page whose Pay button fails visibly, opens it in a Browser
tab, records evidence with two named steps, reveals a sign-in form mid-recording
(capture must pause and keep no frame while it shows), hides it again, stops and
reads the replay (revision, steps, frames, held-back count). Then records again and
cancels, which must leave nothing behind:

    just desktop-rig shoot scripts/desktop_rig/scenarios/preview_evidence_recording.py \\
        --expect "main.has_evidence=False" --expect "head.paused_while_signin=True" \\
        --expect "head.frames_during_signin=0" --expect "head.cancel_left_replay=False"

``EVIDENCE_REVISION_CWD=<repo>`` points the workspace at a git checkout so the replay
names a real revision.
"""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

INDEX = """<!doctype html><html><head><title>Checkout preview</title>
<style>body{font:15px system-ui;margin:32px;color:#222} .card{border:1px solid #ddd;border-radius:10px;padding:18px;max-width:420px}
button{font:inherit;padding:6px 14px} #err{color:#b00020} #login{display:none;margin-top:16px}</style></head>
<body><div class="card"><h2>Trail Runner 2</h2><p>Total: $120</p><button id="pay">Pay</button>
<p id="err"></p>
<form id="login"><p>Sign in to continue</p><input name="email" placeholder="Email"><br>
<input id="pw" type="password" placeholder="Password"></form></div>
<script>
document.getElementById('pay').onclick = () => {
  document.getElementById('err').textContent = 'Payment failed: TypeError: cart.total is undefined'
}
</script></body></html>"""


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):  # quiet
        pass

    def do_GET(self):
        data = INDEX.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def _serve() -> str:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}/"


HITTABLE = (
    "const hittable = e => { const r = e.getBoundingClientRect(); "
    "const h = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2); "
    "return r.width > 0 && !!h && e.contains(h) };"
)


def _visible(selector: str) -> str:
    return f"(() => {{ {HITTABLE} return [...document.querySelectorAll({json.dumps(selector)})].find(hittable) || null }})()"


def _click(leg, action: str) -> None:
    leg.eval(f"{_visible(f'[data-evidence-action={action}]')}.click()")


def _guest(leg, base: str, code: str):
    return leg.eval(
        f"""(async () => {{ const w = [...document.querySelectorAll('webview')].find(v => {{
            try {{ return v.getURL() === {json.dumps(base)} && v.getBoundingClientRect().width > 0 }} catch {{ return false }} }});
        return w ? await w.executeJavaScript({json.dumps(code)}) : null }})()"""
    )


def _status(leg) -> str:
    return leg.eval(
        f"""(() => {{ const e = {_visible('[data-slot=preview-evidence]')};
        return e ? (e.getAttribute('data-evidence-status') || 'idle') : 'none' }})()"""
    )


def _indicator(leg) -> str:
    return leg.eval("(document.querySelector('[data-evidence-indicator]') || {}).innerText || ''")


def _frames(leg) -> int:
    return int(leg.eval("(document.querySelector('[data-evidence-frames]') || {}).dataset?.evidenceFrames ?? -1"))


def _mark(leg, label: str) -> None:
    leg.eval(
        f"""(() => {{ const input = document.querySelector('[data-slot=preview-evidence] input');
        const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
        set.call(input, {json.dumps(label)}); input.dispatchEvent(new Event('input', {{bubbles: true}})); }})()"""
    )
    leg.hold(0.3)
    _click(leg, "mark")


def run(leg):
    base = _serve()
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape", windowsVirtualKeyCode=27)
    leg.goto("/")
    leg.dismiss_first_run()
    cwd = os.environ.get("EVIDENCE_REVISION_CWD", "")
    if cwd:
        leg.eval(f"(async () => {{ (await import('/src/store/session.ts')).$currentCwd.set({json.dumps(cwd)}); return true }})()")
    leg.eval(
        f"""(async () => {{ const s = await import('/src/store/preview.ts');
        s.openUrlInNewBrowserTab({json.dumps(base)}, 'Preview'); return true }})()"""
    )
    leg.wait_for("document.querySelector('webview') !== null", 60, "the Browser tab")
    leg.wait_for(
        """(async () => { const s = await import('/src/store/preview.ts');
        return Object.values(s.$browserPages.get()).some(p => /Checkout/.test(p?.title || '')) })()""",
        60,
        "the checkout page",
    )
    leg.hold(2.0)
    has = bool(leg.eval(f"!!{_visible('[data-evidence-action=start]')}"))
    leg.record("has_evidence", has)
    leg.shot("idle")
    if not has:
        return

    _click(leg, "start")
    leg.wait_for("!!document.querySelector('[data-evidence-indicator]')", 20, "the recording indicator")
    leg.hold(2.5)
    leg.record("indicator_text", _indicator(leg))
    _mark(leg, "Open checkout")
    leg.hold(1.5)
    _guest(leg, base, "document.getElementById('pay').click(); true")
    _mark(leg, "Press Pay")
    leg.hold(2.5)
    leg.shot("recording")

    before_signin = _frames(leg)
    _guest(leg, base, "document.getElementById('login').style.display = 'block'; true")
    leg.hold(3.5)
    leg.record("paused_while_signin", _status(leg) == "paused")
    leg.record("paused_text", _indicator(leg))
    leg.shot("paused-signin")
    leg.record("frames_during_signin", _frames(leg) - before_signin)
    _guest(leg, base, "document.getElementById('login').style.display = 'none'; true")
    leg.hold(3.0)
    leg.record("resumed_after_signin", _status(leg) == "recording" and _frames(leg) > before_signin)

    _click(leg, "stop")
    leg.wait_for("!!document.querySelector('[data-evidence-status=stopped]')", 20, "the replay")
    leg.hold(0.8)
    leg.record("revision_text", leg.eval("(document.querySelector('[data-evidence-revision]') || {}).innerText || ''"))
    leg.record(
        "replay_steps",
        leg.eval("[...document.querySelectorAll('[data-evidence-steps] button')].map(b => b.innerText.trim())"),
    )
    leg.record("replay_header", leg.eval("(document.querySelector('[data-evidence-status=stopped]') || {}).innerText || ''")[:400])
    leg.record("replay_has_frame", bool(leg.eval("!!document.querySelector('[data-evidence-frame]')?.src?.startsWith('data:image/png')")))
    leg.record(
        "composer_untouched",
        leg.eval("(document.querySelector('[data-slot=composer-rich-input]') || {}).innerText?.trim() || ''") == "",
    )
    leg.shot("replay")
    leg.eval("[...document.querySelectorAll('[data-evidence-steps] button')].pop()?.click()")
    leg.hold(0.5)
    leg.shot("replay-step-2")

    _click(leg, "discard")
    leg.hold(0.5)
    leg.record("discard_back_to_start", _status(leg) == "idle")

    _click(leg, "start")
    leg.wait_for("!!document.querySelector('[data-evidence-indicator]')", 20, "the second recording")
    leg.hold(2.5)
    leg.record("second_frames_before_cancel", _frames(leg))
    _click(leg, "cancel")
    leg.hold(1.0)
    leg.record("cancel_left_replay", bool(leg.eval("!!document.querySelector('[data-evidence-frame], [data-evidence-indicator]')")))
    leg.record("after_cancel_status", _status(leg))
    leg.shot("after-cancel")
