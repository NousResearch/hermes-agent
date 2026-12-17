"""Downloads started in the in-app browser: what the window shows, and what reaches Downloads.

Serves a synthetic page on 127.0.0.1 whose links redirect to the other loopback name
(``localhost``), so a download's serving host differs from the page's. It opens the page in the
preview pane, clicks the redirected PDF link through the renderer's drive_preview act path
(``actOnActivePreview``, trusted input into the guest), records the review cards
(``[data-slot="preview-download"]``) and, where a card offers it, saves the PDF; then it clicks the
redirected ``setup.exe`` link and discards it. Shots: ``page``, ``report-review``,
``report-saved``, ``exe-review``, ``exe-discarded``. Check the leg's Downloads folder afterwards
(``<run>/legs/<leg>/home/Downloads``)::

    just desktop-rig shoot scripts/desktop_rig/scenarios/preview_download_review.py --run <id> \\
        --expect "l23head.report_card_source=From localhost:<port> · Redirected from 127.0.0.1:<port>"
"""

import base64
import http.server
import json
import os
import threading
import time
from pathlib import Path

FILES = {
    "/files/report.pdf": ("application/pdf", b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n"),
    "/files/setup.exe": ("application/x-msdownload", b"MZ synthetic, not a program"),
}
PAGE = (b"<!doctype html><title>Reports</title><body style='font:16px sans-serif;padding:24px'>"
        b"<h1>Quarterly reports</h1><p><a id='report' href='/go/report'>Download the report</a></p>"
        b"<p><a id='setup' href='/go/setup'>Download the viewer installer</a></p>")
CARDS = '[data-slot="preview-download"]'
_frames = {"n": 0}


def _film(leg, seconds: float, fps: int = 8) -> None:
    """Wait *seconds*; with ``RIG_FRAMES_DIR`` set, capture the window meanwhile (a flipbook for
    ``ffmpeg -framerate <fps> -i <dir>/<leg>/%05d.png``)."""
    root = os.environ.get("RIG_FRAMES_DIR")
    if not root:
        time.sleep(seconds)
        return
    out = Path(root) / leg.name
    out.mkdir(parents=True, exist_ok=True)
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        tick = time.monotonic()
        data = leg.cdp("Page.captureScreenshot", format="png")["data"]
        (out / f"{_frames['n']:05d}.png").write_bytes(base64.b64decode(data))
        _frames["n"] += 1
        time.sleep(max(0.0, 1 / fps - (time.monotonic() - tick)))


def _serve() -> int:
    port = {"value": 0}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path.startswith("/go/"):
                self.send_response(302)
                self.send_header("Location", f"http://localhost:{port['value']}/files/{'report.pdf' if self.path == '/go/report' else 'setup.exe'}")
                self.end_headers()
                return
            kind, body = FILES.get(self.path, ("text/html", PAGE))
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            if self.path in FILES:
                # A download, not an inline view: the page stays put for the next click.
                self.send_header("Content-Disposition", "attachment")
            self.end_headers()
            self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port["value"] = server.server_port
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return port["value"]


def _cards(leg):
    return leg.eval(f"""[...document.querySelectorAll('{CARDS}')].map(e => ({{
        state: e.dataset.state, active: e.dataset.active, text: e.innerText.trim(),
        source: e.querySelector('[data-slot="preview-download-source"]')?.innerText.trim() ?? null }}))""")


def _guest_click(leg, element_id):
    """Click a link the way drive_preview does: the renderer's own act path, trusted input."""
    return leg.eval(f"""(async () => {{ const a = await import('/src/app/chat/right-rail/preview-act.ts');
        const r = await a.actOnActivePreview({{ kind: 'click', selector: {json.dumps('#' + element_id)} }});
        return {{ success: r.success, acted: r.acted ?? null, error: r.error ?? null }} }})()""")


def _card_button(leg, label):
    """Trusted click on a card button in the HOST window (never inside the guest page)."""
    point = leg.eval(f"""(() => {{ const b = [...document.querySelectorAll('{CARDS}[data-state="review"] button')]
        .find(b => b.innerText.trim() === {json.dumps(label)}); if (!b) return null;
        const r = b.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2] }})()""")
    if point:
        for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
            leg.cdp("Input.dispatchMouseEvent", type=kind, x=point[0], y=point[1], button="left", clickCount=1)
    return bool(point)


def run(leg):
    port = _serve()
    url = f"http://127.0.0.1:{port}/"
    leg.goto("/")
    leg.dismiss_first_run()
    leg.eval(f"""(async () => {{ const s = await import('/src/store/preview.ts');
        s.openPreview({{ kind: 'url', label: 'Reports', source: {json.dumps(url)}, url: {json.dumps(url)} }}) }})()""")
    leg.wait_for("""(() => { const w = document.querySelector('webview');
        try { return !!w && w.getURL().startsWith('http') && !w.isLoading() } catch { return false } })()""", 40, "the page")
    leg.shot("page")
    _film(leg, 2)

    leg.record("report_click", _guest_click(leg, "report"))
    _film(leg, 3)
    cards = _cards(leg)
    leg.record("report_cards", cards)
    leg.record("report_card_source", cards[0]["source"] if cards else None)
    leg.shot("report-review")
    if _card_button(leg, "Save to Downloads"):
        leg.wait_for(f"!!document.querySelector('{CARDS}[data-state=\"saved\"]')", 15, "the saved card")
        _film(leg, 2.5)
        leg.record("report_after_save", _cards(leg))
        leg.shot("report-saved")

    leg.record("setup_click", _guest_click(leg, "setup"))
    _film(leg, 3)
    cards = [c for c in _cards(leg) if c["state"] == "review"]
    leg.record("setup_cards", cards)
    leg.record("setup_active", cards[0]["active"] if cards else None)
    leg.shot("exe-review")
    if _card_button(leg, "Discard"):
        _film(leg, 3)
        leg.record("setup_after_discard", _cards(leg))
        leg.shot("exe-discarded")
