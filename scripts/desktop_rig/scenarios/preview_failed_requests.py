"""Failed requests in the in-app Browser tab (DEV-046).

Serves two local pages from the run dir: ``/`` sets a cookie, loads a missing image
whose URL carries a token in its query, and fires a fetch that answers 500 with an
``Authorization`` header (both failures are silent: no console message). ``/other``
loads a different missing image. Opens ``/`` in a Browser tab with the console open
and records what the console shows; where the leg has the failed-request watch, turns
it on, reloads, records the strip, opens ``/other`` in a SECOND tab with its own watch,
then sends tab one's failures to the composer and records the draft:

    just desktop-rig shoot scripts/desktop_rig/scenarios/preview_failed_requests.py \\
        --expect "main.console_mentions_missing=False" --expect "head.strip_has_missing=True" \\
        --expect "head.draft_has_secret=False" --expect "head.tab_one_sees_other=False"

``PREVIEW_NET_VIDEO=<dir>`` also records the page into ``<dir>/<leg>/``.
"""

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SECRETS = ("COOKIE-SECRET-1", "QUERY-SECRET-2", "QUERY-SECRET-3", "HEADER-SECRET-4")

INDEX = """<!doctype html><html><head><title>Checkout preview</title>
<style>body{font:15px system-ui;margin:32px;color:#222} .card{border:1px solid #ddd;border-radius:10px;padding:18px;max-width:420px}
img{width:96px;height:96px;background:#f3f3f3;display:block;margin-bottom:12px}</style></head>
<body><div class="card"><img alt="Product photo" src="/assets/product-photo.png?token=QUERY-SECRET-2">
<h2>Trail Runner 2</h2><p>The product photo and the stock count below should load.</p>
<p id="stock">Stock: loading…</p></div>
<script>
fetch('/api/stock?key=QUERY-SECRET-3', {headers: {Authorization: 'Bearer HEADER-SECRET-4'}, credentials: 'include'})
  .then(r => r.ok ? r.json() : null).then(d => { document.getElementById('stock').textContent = d ? 'Stock: ' + d.count : 'Stock: —' })
  .catch(() => {})
</script></body></html>"""

OTHER = """<!doctype html><html><head><title>Other tab</title></head>
<body style="font:15px system-ui;margin:32px"><img alt="Logo" src="/assets/other-tab-logo.svg"><h2>Another tab</h2></body></html>"""


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):  # quiet
        pass

    def _send(self, code: int, body: str, ctype: str = "text/html; charset=utf-8", cookie: bool = False):
        data = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        if cookie:
            self.send_header("Set-Cookie", "sid=COOKIE-SECRET-1; Path=/; HttpOnly")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/":
            self._send(200, INDEX, cookie=True)
        elif path == "/other":
            self._send(200, OTHER)
        elif path == "/api/stock":
            self._send(500, '{"error":"stock service down"}', "application/json")
        else:
            self._send(404, "not found", "text/plain")


def _serve() -> str:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}"


def _open_tab(leg, url: str, new_tab: bool) -> str:
    fn = "openUrlInNewBrowserTab(url, 'Preview')" if new_tab else "openPreview({kind: 'url', label: 'Preview', source: url, url})"
    return leg.eval(f"""(async () => {{
        const store = await import('/src/store/preview.ts');
        const url = {json.dumps(url)};
        store.{fn};
        await new Promise(r => setTimeout(r, 300));
        const tab = store.$previewTabs.get().filter(t => t.target.kind === 'url' && t.target.url === url).pop();
        return tab ? tab.id : '' }})()""")


def _console(leg, tab_id: str, expr: str):
    return leg.eval(f"""(async () => {{
        const m = await import('/src/app/chat/right-rail/preview-console-store.ts');
        const c = m.previewConsoleState({json.dumps(tab_id)});
        return {expr} }})()""")


HITTABLE = ("const hittable = e => { const r = e.getBoundingClientRect(); "
            "const h = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2); "
            "return r.width > 0 && !!h && e.contains(h) };")


def _strip_text(leg) -> str:
    return leg.eval(f"""(() => {{ {HITTABLE}
        return [...document.querySelectorAll('[data-slot="preview-failed-request"]')].filter(hittable)
          .map(e => e.innerText.replace(/\\s+/g, ' ')).join(' | ') }})()""")


def _click_visible(leg, testid: str) -> None:
    """Click the match the user can actually hit: a parked tab's pane stays mounted underneath."""
    leg.eval(f"""[...document.querySelectorAll('[data-testid="{testid}"]')].find(e => {{
        const r = e.getBoundingClientRect(); const hit = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2);
        return r.width > 0 && !!hit && e.contains(hit) }}).click()""")


def run(leg):
    video = os.environ.get("PREVIEW_NET_VIDEO")
    if video:
        leg.start_video(Path(video) / leg.name)
    try:
        _drive(leg)
    finally:
        if video:
            leg.record("video_frames", str(leg.stop_video()))


def _drive(leg) -> None:
    base = _serve()
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape", windowsVirtualKeyCode=27)
    leg.goto("/")
    leg.dismiss_first_run()
    tab_one = _open_tab(leg, base + "/", new_tab=True)
    leg.record("tab_one", bool(tab_one))
    _console(leg, tab_one, "(c.setOpen(true), true)")
    leg.wait_for("document.querySelector('webview') !== null", 60, "the Browser tab")
    leg.wait_for(f"""(async () => {{ const s = await import('/src/store/preview.ts');
        const p = s.$browserPages.get()[{json.dumps(tab_one)}]; return !!p && /Checkout/.test(p.title || '') }})()""",
                 60, "the checkout page")
    leg.hold(3.0)
    logs = _console(leg, tab_one, "c.$logs.get().map(l => l.message + ' ' + (l.source || '')).join('\\n')")
    leg.record("console_lines", len([line for line in logs.splitlines() if line.strip()]))
    leg.record("console_mentions_missing", "product-photo" in logs or "/api/stock" in logs or "404" in logs)
    has_watch = bool(leg.eval("!!document.querySelector('[data-testid=\"preview-network-toggle\"]')"))
    leg.record("has_watch", has_watch)
    leg.shot("console")
    if not has_watch:
        return

    _click_visible(leg, "preview-network-toggle")
    leg.wait_for(f"""(() => {{ {HITTABLE} return [...document.querySelectorAll('[data-testid="preview-network-toggle"]')]
        .some(e => hittable(e) && e.getAttribute('aria-pressed') === 'true') }})()""",
                 20, "the watch to arm")
    leg.hold(1.0)
    leg.record("watch_state", _console(leg, tab_one, "JSON.stringify(c.$networkWatch.get())"))
    leg.shot("armed")
    leg.eval("(async () => { (await import('/src/store/preview.ts')).requestPreviewReload(); return true })()")
    leg.wait_for(f"""(() => {{ {HITTABLE} return [...document.querySelectorAll('[data-slot="preview-failed-request"]')]
        .filter(hittable).length >= 2 }})()""", 60,
                 "two failed requests")
    leg.hold(2.0)
    strip = _strip_text(leg)
    leg.record("strip", strip)
    leg.record("strip_has_missing", "/assets/product-photo.png" in strip and "404" in strip)
    leg.record("strip_has_500", "/api/stock" in strip and "500" in strip)
    leg.record("strip_has_secret", any(s in strip for s in SECRETS))
    leg.shot("strip")

    tab_two = _open_tab(leg, base + "/other", new_tab=True)
    _console(leg, tab_two, "(c.setOpen(true), true)")
    leg.wait_for(f"""(async () => {{ const s = await import('/src/store/preview.ts');
        const p = s.$browserPages.get()[{json.dumps(tab_two)}]; return !!p && /Other/.test(p.title || '') }})()""",
                 60, "the other page")
    _click_visible(leg, "preview-network-toggle")
    leg.eval("(async () => { (await import('/src/store/preview.ts')).requestPreviewReload(); return true })()")
    leg.wait_for(f"""(() => {{ {HITTABLE} return [...document.querySelectorAll('[data-slot="preview-failed-request"]')]
        .some(e => hittable(e) && e.innerText.includes('other-tab-logo')) }})()""", 60,
                 "the other tab's failure")
    leg.hold(1.5)
    two = _strip_text(leg)
    leg.record("tab_two_strip", two)
    leg.record("tab_two_sees_tab_one", "product-photo" in two)
    leg.shot("other-tab")
    one = _console(leg, tab_one, "c.$requests.get().map(r => r.url).join(' ')")
    leg.record("tab_one_sees_other", "other-tab-logo" in one)

    # Back to tab one; send its failures to the chat draft.
    leg.eval(f"""(async () => {{ (await import('/src/store/layout.ts')).selectRightRailTab({json.dumps(tab_one)});
        return true }})()""")
    leg.wait_for(f"""(() => {{ {HITTABLE} return [...document.querySelectorAll('[data-slot="preview-failed-request"]')]
        .some(e => hittable(e) && e.innerText.includes('product-photo')) }})()""", 30, "tab one again")
    leg.hold(1.5)
    _click_visible(leg, "preview-network-send")
    leg.hold(1.5)
    draft = leg.eval("""[...document.querySelectorAll('[data-slot="composer-rich-input"]')]
        .map(e => e.innerText).join('\\n')""")
    leg.record("draft", draft)
    leg.record("draft_has_missing", "/assets/product-photo.png" in draft)
    leg.record("draft_has_secret", any(s in draft for s in SECRETS))
    leg.shot("draft")

    # Failure path: stop the watch, open the page's DevTools, try again.
    _click_visible(leg, "preview-network-toggle")
    leg.eval(f"""(() => {{ {HITTABLE} const w = [...document.querySelectorAll('webview')].find(hittable);
        w.openDevTools(); return true }})()""")
    leg.hold(3.0)
    _click_visible(leg, "preview-network-toggle")
    leg.hold(2.0)
    leg.record("with_devtools", _console(leg, tab_one, "JSON.stringify(c.$networkWatch.get())"))
    time.sleep(0.2)
