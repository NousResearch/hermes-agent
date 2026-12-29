"""``browser.chromium_sandbox: required``: Hermes never starts a Chromium without its own sandbox.

A fake ``chromium`` stands in for the browser: it records its argv and, when it is the kind whose sandbox cannot
start on this host, dies with Chromium's own message unless it was given ``--no-sandbox``.
"""

from __future__ import annotations

import json
import os
import sys
import textwrap
from pathlib import Path

import pytest

from browser import desktop_profile, launcher

_FAKE = textwrap.dedent('''\
    #!{python}
    import json, os, sys, time
    udd = next(a.split("=", 1)[1] for a in sys.argv if a.startswith("--user-data-dir="))
    with open({starts!r}, "a") as f:
        f.write(json.dumps(sys.argv) + "\\n")
    if "--no-sandbox" not in sys.argv and not {sandbox_ok}:
        sys.stderr.write("[1:1:FATAL:zygote_host_impl_linux.cc(128)] No usable sandbox! ...\\n")
        sys.stderr.write("#0 0x5611e27941ea (/opt/chromium/chrome+0x47001e9)\\n" * 40)  # as real builds print
        sys.exit(134)
    os.makedirs(udd, exist_ok=True)
    with open(os.path.join(udd, "DevToolsActivePort"), "w") as f:
        f.write("45678\\n/devtools/browser/fake-id\\n")
    time.sleep(600)
''')


@pytest.fixture
def chromium(tmp_path, monkeypatch):
    """``chromium(sandbox_ok)`` installs the fake as Hermes's Chromium; ``chromium.starts()`` lists each start's argv."""
    starts = tmp_path / "starts"

    def install(sandbox_ok: bool) -> Path:
        script = tmp_path / "chromium"
        script.write_text(_FAKE.format(python=sys.executable, starts=str(starts), sandbox_ok=sandbox_ok))
        script.chmod(0o755)
        monkeypatch.setattr(launcher, "_resolve_executable", lambda: str(script))
        return script

    install.starts = lambda: [json.loads(line) for line in starts.read_text().splitlines()] if starts.exists() else []
    monkeypatch.setattr("browser.session_cloud.chromium_args", list)
    monkeypatch.setattr("browser.session_cloud.is_headed_mode", lambda: False)
    yield install
    launcher.stop_all_browsers()


def _host(monkeypatch, kind: str) -> None:
    """A non-root host outside a container, then the one condition that makes ``auto`` add the bypass flags."""
    monkeypatch.setattr(os, "geteuid", lambda: 0 if kind == "root" else 10000)
    monkeypatch.setattr(launcher, "running_in_docker", lambda: kind == "docker")
    monkeypatch.setattr(launcher, "apparmor_restricts_unprivileged_userns", lambda: kind == "apparmor")
    monkeypatch.setattr(launcher, "userns_sandbox_blocked", lambda: kind == "kernel")


def _chromium_sandbox(monkeypatch, value) -> None:
    monkeypatch.setattr("browser.session_cloud.browser_section", lambda: {"chromium_sandbox": value})


_BYPASS = set(launcher.CHROMIUM_SANDBOX_BYPASS_ARGS)


@pytest.mark.platforms("linux")
@pytest.mark.live_system_guard_bypass  # the fake browser is ours to stop
@pytest.mark.parametrize("kind", ["docker", "kernel", "apparmor"])
@pytest.mark.parametrize("value", ["required", " Required", "strict", True, False])
def test_required_starts_chromium_without_the_bypass_flags(chromium, monkeypatch, kind, value):
    _host(monkeypatch, kind)
    _chromium_sandbox(monkeypatch, value)
    chromium(sandbox_ok=True)
    browser, err = launcher.launch_chromium("required", env=dict(os.environ))
    assert browser is not None, err
    assert len(chromium.starts()) == 1 and not _BYPASS & set(chromium.starts()[0])


@pytest.mark.platforms("linux")
@pytest.mark.live_system_guard_bypass
@pytest.mark.parametrize("value", ["auto", " Auto", None, ""])
def test_auto_keeps_the_bypass_where_chromium_needs_it(chromium, monkeypatch, value):
    _host(monkeypatch, "docker")
    _chromium_sandbox(monkeypatch, value)
    chromium(sandbox_ok=False)
    browser, err = launcher.launch_chromium("auto", env=dict(os.environ))
    assert browser is not None, err
    assert _BYPASS <= set(chromium.starts()[0])


@pytest.mark.platforms("linux")
@pytest.mark.live_system_guard_bypass
@pytest.mark.parametrize("kind", ["docker", "kernel", "apparmor"])
def test_required_reports_why_no_browser_started(chromium, monkeypatch, kind):
    _host(monkeypatch, kind)
    _chromium_sandbox(monkeypatch, "required")
    chromium(sandbox_ok=False)
    browser, err = launcher.launch_chromium("refused", env=dict(os.environ))
    assert browser is None and launcher.get_browser("refused") is None
    assert "browser.chromium_sandbox is 'required'" in err
    assert "add --no-sandbox" not in err
    assert len(chromium.starts()) == 1  # not tried again with the flags


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("shared", [False, True])
def test_required_refuses_a_configured_no_sandbox(chromium, monkeypatch, tmp_path, shared):
    """Refused before anything is prepared or started: a shared profile's ``prepare`` copies logins into it."""
    _host(monkeypatch, "none")
    _chromium_sandbox(monkeypatch, "required")
    monkeypatch.setattr("browser.session_cloud.chromium_args", lambda: ["--lang=de", "--no-sandbox"])
    chromium(sandbox_ok=True)
    prepared = []
    where = dict(user_data_dir=str(tmp_path / "profile"), ephemeral=False, prepare=lambda: prepared.append(1)) if shared else {}
    browser, err = launcher.launch_chromium("configured", env=dict(os.environ), **where)
    assert browser is None and launcher.get_browser("configured") is None
    assert "browser.chromium_sandbox" in err and "browser.chromium_args" in err
    assert chromium.starts() == [] and prepared == []


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("kind", ["root", "docker", "kernel", "apparmor"])
def test_required_keeps_the_bypass_flags_off_the_dock_icon(monkeypatch, kind):
    """The dock's Browser icon is the same binary on the same profile as the agent's browser."""
    monkeypatch.setattr("browser.session_cloud.chromium_args", list)
    _host(monkeypatch, kind)
    assert _BYPASS <= set(desktop_profile.dock_argv("/opt/chrome", "/p/dir"))
    _chromium_sandbox(monkeypatch, "required")
    assert not _BYPASS & set(desktop_profile.dock_argv("/opt/chrome", "/p/dir"))
