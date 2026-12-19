"""Launch readiness requires a LIVE CDP endpoint, not only DevToolsActivePort (#168505).

A file that names a port which never answers must fail closed inside the launch timeout so
browser_exec does not hand a half-ready URL to the harness and hang until the 420s outer
tool deadline.
"""

from __future__ import annotations

import json
import os
import sys
import textwrap
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from browser import launcher


def test_wait_for_devtools_rejects_a_port_file_whose_endpoint_never_answers(tmp_path, monkeypatch):
    """Hermetic #168505 contract: DevToolsActivePort without a live /json/version is not ready."""
    udd = tmp_path / "profile"
    udd.mkdir()
    (udd / "DevToolsActivePort").write_text("1\n/devtools/browser/never-live\n", encoding="utf-8")
    monkeypatch.setattr(launcher, "_devtools_endpoint_live", lambda port, path: False)
    proc = SimpleNamespace(poll=lambda: None)
    started = time.monotonic()
    found, err = launcher._wait_for_devtools(proc, str(udd), time.monotonic() + 0.4)
    elapsed = time.monotonic() - started
    assert found is None
    assert err and "CDP endpoint never answered" in err
    assert elapsed < 3.0


def test_wait_for_devtools_accepts_when_endpoint_is_live(tmp_path, monkeypatch):
    udd = tmp_path / "profile"
    udd.mkdir()
    (udd / "DevToolsActivePort").write_text("9222\n/devtools/browser/live\n", encoding="utf-8")
    monkeypatch.setattr(
        launcher, "_devtools_endpoint_live",
        lambda port, path: (port, path) == (9222, "/devtools/browser/live"),
    )
    proc = SimpleNamespace(poll=lambda: None)
    found, err = launcher._wait_for_devtools(proc, str(udd), time.monotonic() + 2.0)
    assert err is None and found == (9222, "/devtools/browser/live")


_FILE_ONLY_CHROMIUM = textwrap.dedent('''\
    #!{python}
    import os, sys, time
    udd = next(a.split("=", 1)[1] for a in sys.argv if a.startswith("--user-data-dir="))
    os.makedirs(udd, exist_ok=True)
    tmp = os.path.join(udd, "DevToolsActivePort.tmp")
    with open(tmp, "w") as f:
        f.write("1\\n/devtools/browser/never-live\\n")
    os.replace(tmp, os.path.join(udd, "DevToolsActivePort"))
    time.sleep(600)
''')


@pytest.fixture
def file_only_chromium(tmp_path, monkeypatch):
    script = tmp_path / "chromium"
    script.write_text(_FILE_ONLY_CHROMIUM.format(python=sys.executable))
    script.chmod(0o755)
    monkeypatch.setattr(launcher, "_resolve_executable", lambda: str(script))
    monkeypatch.setattr(launcher, "needs_chromium_sandbox_bypass", lambda: False)
    monkeypatch.setattr("browser.session_cloud.chromium_args", list)
    monkeypatch.setattr("browser.session_cloud.is_headed_mode", lambda: False)
    yield script
    launcher.stop_all_browsers()


@pytest.mark.platforms("posix")
def test_launch_rejects_file_only_devtools_port(file_only_chromium):
    started = time.monotonic()
    browser, err = launcher.launch_chromium(
        "dead-cdp", executable=str(file_only_chromium), env=dict(os.environ), timeout=3.0)
    elapsed = time.monotonic() - started
    assert browser is None
    assert err and "CDP endpoint never answered" in err
    assert elapsed < 15.0
    assert launcher.get_browser("dead-cdp") is None


@pytest.mark.platforms("posix")
def test_launch_accepts_a_live_endpoint(tmp_path, monkeypatch):
    from tests.browser.browser_launcher_fakes import write_fake_chromium
    script = write_fake_chromium(tmp_path / "chromium")
    monkeypatch.setattr(launcher, "_resolve_executable", lambda: str(script))
    monkeypatch.setattr(launcher, "needs_chromium_sandbox_bypass", lambda: False)
    monkeypatch.setattr("browser.session_cloud.chromium_args", list)
    monkeypatch.setattr("browser.session_cloud.is_headed_mode", lambda: False)
    try:
        browser, err = launcher.launch_chromium(
            "live-cdp", executable=str(script), env=dict(os.environ), timeout=15.0)
        assert err is None and browser is not None
        port = int(browser.http_url.rsplit(":", 1)[1])
        path = browser.cdp_url.split(str(port), 1)[1]
        assert Path(browser.user_data_dir, "DevToolsActivePort").read_text().split() == [
            str(port), path]
        assert json.loads(
            urllib.request.urlopen(f"{browser.http_url}/json/version", timeout=2).read()
        )["webSocketDebuggerUrl"].endswith(path)
    finally:
        launcher.stop_all_browsers()
