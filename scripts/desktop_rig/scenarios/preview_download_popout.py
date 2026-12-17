"""Held in-app browser downloads survive a pop-out and stay reachable in a long list.

Serves a synthetic loopback page with six report links, clicks each through the drive_preview act
path (``actOnActivePreview``), so six review cards pile up in the pane. Records whether the pane's
list scrolls and whether the OLDEST card's buttons can be brought into view. Then pops the tab out
to its own window (``popOutBrowserTab``): the docked page is destroyed, and the cards must stay in
THIS window (Electron accepts a decision only from the window that got the card). Saves the oldest
card from the window-level queue and records the saved name plus the expected sha256, so the file
in ``<run>/legs/<leg>/home`` can be pinned byte for byte. Records a continuous video with
``RIG_VIDEO_DIR`` set. Shots: ``many-cards``, ``oldest-in-view``, ``popped-out``, ``oldest-saved``.
"""

import hashlib
import http.server
import json
import os
import threading
from pathlib import Path

COUNT = 6
CARDS = '[data-slot="preview-download"]'


def _body(n: int) -> bytes:
    return f"%PDF-1.4\n% synthetic report {n}\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n".encode()


def _serve() -> int:
    port = {"value": 0}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path.startswith("/go/"):
                self.send_response(302)
                self.send_header("Location", f"http://localhost:{port['value']}/files/report-{self.path[4:]}.pdf")
                self.end_headers()
                return
            if self.path.startswith("/files/report-"):
                body = _body(int(self.path.split("-")[1].split(".")[0]))
                self.send_response(200)
                self.send_header("Content-Type", "application/pdf")
                self.send_header("Content-Disposition", "attachment")
            else:
                links = "".join(f"<p><a id='r{n}' href='/go/{n}'>Report {n}</a></p>" for n in range(1, COUNT + 1))
                body = f"<!doctype html><title>Reports</title><body style='font:16px sans-serif;padding:24px'><h1>Reports</h1>{links}".encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port["value"] = server.server_port
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return port["value"]


def _hold(leg, seconds: float) -> None:
    leg.hold(seconds) if os.environ.get("RIG_VIDEO_DIR") else __import__("time").sleep(seconds)


def _cards(leg):
    return leg.eval(f"""[...document.querySelectorAll('{CARDS}')].map(e => ({{ state: e.dataset.state,
        name: e.querySelector('span[title]')?.title ?? null,
        queue: e.closest('[data-slot="preview-downloads-window"]') ? 'window' : 'pane' }}))""")


def _list_geometry(leg):
    return leg.eval("""[...document.querySelectorAll('[data-slot="preview-downloads-list"]')].map(l => {
        const r = l.getBoundingClientRect(), first = l.firstElementChild?.getBoundingClientRect();
        return { scrollable: l.scrollHeight > l.clientHeight + 1, overflowY: getComputedStyle(l).overflowY,
                 listTop: Math.round(r.top), oldestTop: first ? Math.round(first.top) : null } })""")


def _press(leg, point) -> None:
    for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=point[0], y=point[1], button="left", clickCount=1)


def run(leg):
    port = _serve()
    url = f"http://127.0.0.1:{port}/"
    video = os.environ.get("RIG_VIDEO_DIR")
    if video:
        leg.start_video(Path(video) / leg.name)
    leg.goto("/")
    leg.dismiss_first_run()
    leg.eval(f"""(async () => {{ const s = await import('/src/store/preview.ts');
        s.openPreview({{ kind: 'url', label: 'Reports', source: {json.dumps(url)}, url: {json.dumps(url)} }}) }})()""")
    leg.wait_for("""(() => { const w = document.querySelector('webview');
        try { return !!w && w.getURL().startsWith('http') && !w.isLoading() } catch { return false } })()""", 40, "the page")
    _hold(leg, 1.5)

    for n in range(1, COUNT + 1):
        leg.eval(f"""(async () => {{ const a = await import('/src/app/chat/right-rail/preview-act.ts');
            return (await a.actOnActivePreview({{ kind: 'click', selector: '#r{n}' }})).success }})()""")
        _hold(leg, 0.8)
    leg.wait_for(f"document.querySelectorAll('{CARDS}').length >= {COUNT}", 20, "all cards")
    leg.record("cards_before", _cards(leg))
    leg.record("list_before", _list_geometry(leg))
    leg.shot("many-cards")

    # Scroll the pane's list to the oldest card, as a person would with the wheel.
    leg.eval("""document.querySelector('[data-slot="preview-downloads-list"]')?.scrollTo({ top: 0 })""")
    _hold(leg, 1)
    leg.record("list_scrolled", _list_geometry(leg))
    leg.shot("oldest-in-view")

    tab = leg.eval("""(async () => { const s = await import('/src/store/preview.ts');
        const t = s.$previewTabs.get().find(t => t.target.kind === 'url'); s.popOutBrowserTab(t.id); return t.id })()""")
    leg.record("popped_tab", tab)
    leg.wait_for("!document.querySelector('webview')", 20, "the docked page to leave")
    _hold(leg, 2)
    leg.record("cards_after_popout", _cards(leg))
    leg.record("window_queue", _list_geometry(leg))
    leg.shot("popped-out")

    point = leg.eval("""(() => { const l = document.querySelector('[data-slot="preview-downloads-window"] [data-slot="preview-downloads-list"]');
        if (!l) return null; l.scrollTo({ top: 0 });
        const b = [...l.firstElementChild.querySelectorAll('button')].find(b => b.innerText.trim() === 'Save to Downloads');
        if (!b) return null; const r = b.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2] })()""")
    leg.record("oldest_save_point", point)
    if point:
        _hold(leg, 0.6)
        _press(leg, point)
        leg.wait_for(f"!!document.querySelector('{CARDS}[data-state=\"saved\"]')", 15, "the saved card")
    _hold(leg, 2)
    saved = [c for c in _cards(leg) if c["state"] == "saved"]
    leg.record("saved_cards", saved)
    leg.record("saved_name", leg.eval(f"""document.querySelector('{CARDS}[data-state="saved"]')?.innerText ?? null"""))
    leg.record("expected_sha256", hashlib.sha256(_body(1)).hexdigest())
    leg.shot("oldest-saved")
    if video:
        leg.record("video_concat", str(leg.stop_video()))
