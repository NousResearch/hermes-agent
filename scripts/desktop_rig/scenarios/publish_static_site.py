"""Publish an HTML preview into a static site folder through the bundled opt-in ``static-site`` host.

Each leg gets a disposable ``http.server`` over its own ``www/pages`` folder (standing in for the
operator's existing web server), the plugin enabled through the Settings route and its two settings
saved through the same config route the Settings page uses. The scenario then opens an app in the preview,
shows that only "Anyone with the link" is offered, publishes, edits (Draft), releases an update to
the same link and withdraws, reading the site address back over HTTP after every step:

    just desktop-rig shoot scripts/desktop_rig/scenarios/publish_static_site.py \\
        --expect "main.static_host=False" --expect "head.static_host=True"

``PUBLISH_VIDEO=<dir>`` also records the page into ``<dir>/<leg>/``.
"""

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from scripts.desktop_rig.scenarios.publish_preview import (MASK, _api, _close_dialog, _dialog_text, _home, _open,
                                                          _open_dialog)

TRIGGER = '[data-testid="publish-trigger"]'


def _get(url: str) -> str:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return f"{response.status}:{response.read().decode()[:60]}"
    except urllib.error.HTTPError as exc:
        return str(exc.code)


def run(leg):
    home = _home(leg)
    base = leg.out_dir.parent / "publish" / leg.name
    shutil.rmtree(base, ignore_errors=True)
    pages = base / "www" / "pages"
    pages.mkdir(parents=True)
    server = subprocess.Popen([sys.executable, "-u", "-m", "http.server", "0", "--bind", "127.0.0.1"],
                              cwd=str(base / "www"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL, text=True, encoding="utf-8")
    try:
        port = _port(server)
        site_url = f"http://127.0.0.1:{port}/pages/"
        settings = {"plugins": {"entries": {"publish_host/static-site": {"settings": {
            "site_root": str(pages), "site_url": site_url}}}}}
        req = {"path": "/api/config", "method": "PUT", "body": {"config": settings}}
        leg.record("settings", str(leg.eval(f"window.hermesDesktop.api({json.dumps(req)})"
                                            ".then(r => JSON.stringify(r), e => 'ERR ' + e.message)"))[:80])
        leg.record("enable", str(_api(leg, "/api/dashboard/agent-plugins/publish_host/static-site/enable", {}))[:80])
        folder = base / "team-dashboard"
        folder.mkdir()
        page = folder / "index.html"
        page.write_text("<h1 style='font-family:sans-serif'>Team dashboard v1</h1>", encoding="utf-8")
        video = os.environ.get("PUBLISH_VIDEO")
        if video:
            leg.start_video(Path(video) / leg.name)
        try:
            _drive(leg, page, home, pages)
        finally:
            if video:
                leg.record("video_frames", str(leg.stop_video()))
    finally:
        server.terminate()
        server.wait(timeout=10)


def _port(server) -> int:
    deadline = time.time() + 15
    while time.time() < deadline:
        line = server.stdout.readline()
        if "port" in line:
            return int(line.split("port")[1].split()[0])
    raise RuntimeError("the disposable static server did not start")


def _drive(leg, page: Path, home: Path, pages: Path) -> None:
    leg.eval(MASK)  # media only: the rig scratch folder reads as ~/projects
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape", windowsVirtualKeyCode=27)
    _open(leg, page)
    leg.hold(4.0)
    if not leg.eval(f"[...document.querySelectorAll({json.dumps(TRIGGER)})].some(e => e.getBoundingClientRect().width > 0)"):
        leg.record("static_host", False)
        leg.shot("preview")
        return
    _open_dialog(leg)
    text = _dialog_text(leg)
    leg.record("static_host", "Static site folder" in text)
    leg.record("audiences", leg.eval("""[...document.querySelectorAll('[data-audience]')]
        .map(e => e.dataset.audience + (e.querySelector('input').disabled ? '-' : '+')).join(',')"""))
    leg.shot("dialog")
    if "Static site folder" not in text:
        leg.record("dialog_text", text[:300])
        return
    leg.click(selector='[data-audience="public"] input')
    leg.hold(0.8)
    leg.record("disclosure", leg.dom_text('[data-testid="publish-disclosure"]'))
    leg.shot("public")
    leg.click(selector='[data-testid="publish-release"]')
    leg.wait_for("!!document.querySelector('[data-testid=\"publication-record\"] [data-state=\"live\"]')", 60, "live")
    leg.hold(1.0)
    leg.shot("live")
    record = next(iter(json.loads((home / "publications.json").read_text(encoding="utf-8-sig")).values()))
    url = record["url"]
    leg.record("v1", _get(url))
    _close_dialog(leg)

    page.write_text("<h1 style='font-family:sans-serif'>Team dashboard v2</h1>", encoding="utf-8")
    _open_dialog(leg)
    leg.wait_for("!!document.querySelector('[data-state=\"draft\"]')", 30, "draft badge")
    leg.record("draft_still_serves", _get(url))
    leg.shot("draft")
    leg.click(selector='[data-testid="publish-release"]')
    leg.wait_for("""(() => { const r = document.querySelector('[data-testid="publication-record"]');
        return !!r && /revision 2/.test(r.innerText) && !!r.querySelector('[data-state="live"]') })()""", 60, "rev 2")
    leg.hold(1.0)
    leg.shot("updated")
    record = next(iter(json.loads((home / "publications.json").read_text(encoding="utf-8-sig")).values()))
    leg.record("same_link", record["url"] == url)
    leg.record("v2", _get(url))

    leg.click(selector='[data-testid="publish-withdraw"]')
    leg.wait_for("!!document.querySelector('[data-state=\"withdrawn\"]')", 60, "withdrawn")
    leg.hold(1.0)
    leg.shot("withdrawn")
    leg.record("after_withdraw", _get(url))
    leg.record("site_folder_left", sorted(p.name for p in pages.iterdir()))
    leg.record("source_kept", page.read_text(encoding="utf-8-sig").endswith("v2</h1>"))
