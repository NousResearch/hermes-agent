"""desktop-rig ``Leg.click`` presses only a copy of the control a user's press would reach.

A parked preview tab keeps its toolbar mounted under the active one with a non-zero rect. Picking
the first ``width > 0`` match aimed the press at the parked copy's centre, which landed on the
pane covering it: a scenario's text selection collapsed and no chip was made, which read as a
product bug. Driven in real headless Chromium with trusted CDP input.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import quote

import pytest

from scripts.desktop_rig.cdp import Leg
from tests.waiting import wait_until

# One action rendered twice, as a parked and an active preview tab render it. The parked copy sits
# under an opaque pane (`#doc` takes a press that misses it); the active copy is reachable, but
# below the fold, so it must still be scrolled to. Selector clicks take the first DOM match and
# text clicks the last, so each page puts the parked copy where the old pick landed.
BUTTON = """<button data-slot="act" onmousedown="window.__hits.push('{who}')">Ask about selection</button>"""
PANE = """<div style="position:fixed;top:0;left:0;width:400px;height:120px;background:#fff;z-index:1">
  <p id="doc" onmousedown="window.__hits.push('doc')" style="margin:0;padding:10px">Forecast</p></div>"""
PARKED = '<div style="position:fixed;top:10px;left:10px">' + BUTTON.format(who="parked") + "</div>"
ACTIVE = '<div style="position:absolute;top:1500px;left:300px">' + BUTTON.format(who="active") + "</div>"
TAIL = '<div style="height:3000px"></div><script>window.__hits = []</script>'
PAGES = {
    "parked first": f'<!doctype html><body style="margin:0">{PARKED}{PANE}{ACTIVE}{TAIL}</body>',
    "parked last": f'<!doctype html><body style="margin:0">{ACTIVE}{PANE}{PARKED}{TAIL}</body>',
    # A row action that takes the mouse only while its row is hovered, as the app's tab actions do.
    "hover only": '<!doctype html><style>#act{pointer-events:none}#row:hover #act{pointer-events:auto}</style>'
                  '<body style="margin:0"><div id="row" style="padding:40px">' + BUTTON.format(who="active")
                  .replace("<button", '<button id="act"') + '</div><p id="doc">Forecast</p>' + TAIL + "</body>",
    "parked only": f'<!doctype html><body style="margin:0">{PARKED}{PANE}{TAIL}</body>',
}
DEVTOOLS = re.compile(r"DevTools listening on ws://127\.0\.0\.1:(\d+)/")


def _chromium() -> str | None:
    # Not hermes_cli.browser_runtime: its PM lookup reads the real Hermes home, which tests may not.
    pinned = os.environ.get("HERMES_TEST_CHROMIUM")
    if pinned:
        return pinned
    names = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome-headless-shell")
    return next((found for name in names if (found := shutil.which(name))), None)


@pytest.fixture
def leg(tmp_path: Path):
    # A pytest node path can be 96 bytes on CI, before Chrome appends its SingletonSocket
    # suffix. Keep the browser's socket directory short and private, not under the node.
    with tempfile.TemporaryDirectory(prefix="cdp-") as socket_dir:
        yield from _browser(tmp_path, socket_dir)


def _browser(tmp_path: Path, socket_dir: str):
    exe = _chromium()
    if not exe:
        pytest.skip("no Chromium on PATH (set HERMES_TEST_CHROMIUM)")
    log = tmp_path / "chromium.log"
    err = log.open("wb")
    proc = subprocess.Popen(
        [exe, "--headless=new", "--no-sandbox", "--disable-gpu", "--remote-debugging-port=0",
         f"--user-data-dir={tmp_path / 'ud'}", "about:blank"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err,
        # The suite's own environment (guards, fenced resolvers) is not the browser's.
        env={"HOME": str(tmp_path), "PATH": os.environ.get("PATH", "/usr/bin:/bin"), "TMPDIR": socket_dir})
    try:
        # The stderr banner, not <user-data-dir>/DevToolsActivePort: a confined (snap) Chromium
        # serves DevTools but never writes that file where it was told to.
        def ready():
            output = log.read_text(errors="replace")
            if proc.poll() is not None:
                pytest.fail(f"Chromium exited ({proc.returncode}): {output[:1200]}")
            match = DEVTOOLS.search(output)
            return match.group(1) if match else None

        port = wait_until(ready, timeout=30, interval=0.1, what="DevTools banner")
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=10) as resp:
            page = next(t for t in json.load(resp) if t["type"] == "page")
        driver = Leg("probe", page["webSocketDebuggerUrl"], tmp_path, (800, 400))
        yield driver
        driver.close()
    finally:
        proc.kill()
        proc.wait(timeout=10)
        err.close()


def _load(leg: Leg, page: str) -> None:
    leg.cdp("Page.navigate", url="data:text/html," + quote(PAGES[page]))
    leg.wait_for("Array.isArray(window.__hits) && !!document.getElementById('doc')", 15, page)


@pytest.mark.platforms("linux")
@pytest.mark.live_system_guard_bypass  # spawns and kills only its own headless browser
def test_click_presses_only_a_copy_a_press_reaches(leg: Leg):
    _load(leg, "parked first")
    leg.click(selector='[data-slot="act"]')
    # The reachable copy was below the fold: it is still scrolled to and pressed.
    assert leg.eval("[window.__hits, window.scrollY > 0]") == [["active"], True]

    _load(leg, "hover only")
    leg.click(selector='[data-slot="act"]')
    assert leg.eval("window.__hits") == ["active"]

    _load(leg, "parked last")
    leg.click("Ask about selection")
    assert leg.eval("window.__hits") == ["active"]

    # Only a covered copy: refuse, and press nothing (a miss lands on whatever covers it).
    _load(leg, "parked only")
    with pytest.raises(RuntimeError, match="a press can reach"):
        leg.click(selector='[data-slot="act"]', timeout=2)
    assert leg.eval("window.__hits") == []
