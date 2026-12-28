"""The AppArmor userns arm of the Chromium sandbox bypass is a property of the binary, not the host.

Under ``kernel.apparmor_restrict_unprivileged_userns=1`` only a Chromium without a ``userns`` grant (the
PM/Playwright build) dies with ``No usable sandbox!``; a ``browser.executable_path`` pin that has one (the
chromium snap, Google Chrome under Ubuntu's ``/etc/apparmor.d/chrome``) must keep its sandbox. A fake
``chromium`` stands in for both kinds: started without ``--no-sandbox`` it counts the start, and the blocked kind
dies with Chromium's sandbox FATAL; otherwise it writes ``DevToolsActivePort`` like a real browser. As some real
builds do, it never exits from ``--dump-dom``.
"""

from __future__ import annotations

import json
import os
import sys
import textwrap
from pathlib import Path

import pytest

from browser import launcher

_FAKE = textwrap.dedent('''\
    #!{python}
    import json, os, sys, time
    udd = next(a.split("=", 1)[1] for a in sys.argv if a.startswith("--user-data-dir="))
    if "--dump-dom" in sys.argv:
        time.sleep(600)
    if "--no-sandbox" not in sys.argv:
        with open({probes!r}, "a") as f:
            f.write("sandboxed\\n")
        if not {sandbox_ok}:
            sys.stderr.write("[1:1:FATAL:zygote_host_impl_linux.cc(128)] No usable sandbox! ...\\n")
            sys.exit(134)
    os.makedirs(udd, exist_ok=True)
    with open(os.path.join(udd, "argv.json"), "w") as f:
        json.dump(sys.argv, f)
    with open(os.path.join(udd, "DevToolsActivePort"), "w") as f:
        f.write("45678\\n/devtools/browser/fake-id\\n")
    time.sleep(600)
''')


def _fake(tmp_path: Path, *, sandbox_ok: bool) -> tuple[Path, Path]:
    name = "chromium-with-userns-grant" if sandbox_ok else "chromium-without-userns-grant"
    script, probes = tmp_path / name, tmp_path / f"{name}.probes"
    script.write_text(_FAKE.format(python=sys.executable, probes=str(probes), sandbox_ok=sandbox_ok))
    script.chmod(0o755)
    return script, probes


def _sandboxed_starts(probes: Path) -> int:
    return len(probes.read_text().split()) if probes.exists() else 0


@pytest.fixture
def restricted_host(monkeypatch):
    """A non-root, non-container host where AppArmor restricts unprivileged user namespaces."""
    monkeypatch.setattr(launcher.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(launcher, "running_in_docker", lambda: False)
    monkeypatch.setattr(launcher, "apparmor_restricts_unprivileged_userns", lambda: True)
    monkeypatch.setattr(launcher, "_sandbox_verdicts", {}, raising=False)  # per-process probe cache
    monkeypatch.setattr("browser.session_cloud.chromium_args", list)
    monkeypatch.setattr("browser.session_cloud.is_headed_mode", lambda: False)
    yield
    launcher.stop_all_browsers()


def _launch_argv(monkeypatch, exe: Path, key: str) -> list[str]:
    """The argv the agent's default launch path starts ``exe`` with (a ``browser.executable_path`` pin
    resolves inside the packaged branch)."""
    monkeypatch.setattr(launcher, "_resolve_executable", lambda: str(exe))
    browser, err = launcher.launch_chromium(key, env=dict(os.environ))
    assert browser is not None, err
    return json.loads(Path(browser.user_data_dir, "argv.json").read_text())


@pytest.mark.platforms("linux")
def test_a_pinned_browser_that_can_sandbox_keeps_its_sandbox(restricted_host, tmp_path, monkeypatch):
    exe, _ = _fake(tmp_path, sandbox_ok=True)
    argv = _launch_argv(monkeypatch, exe, "pinned")
    assert not set(launcher.CHROMIUM_SANDBOX_BYPASS_ARGS) & set(argv)
    assert list(launcher._browsers) == ["pinned"]  # the check's own browser is stopped and forgotten
    assert [d.name for d in Path(launcher._browsers["pinned"].user_data_dir).parent.iterdir()
            ] == [Path(launcher._browsers["pinned"].user_data_dir).name]


@pytest.mark.platforms("linux")
def test_a_build_the_restriction_blocks_still_gets_the_bypass_after_one_probe(restricted_host, tmp_path,
                                                                             monkeypatch):
    exe, probes = _fake(tmp_path, sandbox_ok=False)
    for key in ("first", "second"):
        argv = _launch_argv(monkeypatch, exe, key)
        assert set(launcher.CHROMIUM_SANDBOX_BYPASS_ARGS) <= set(argv)
    assert _sandboxed_starts(probes) == 1  # one probe per binary per process, not per launch


@pytest.mark.platforms("linux")
def test_the_dock_icon_and_the_agent_start_one_binary_with_the_same_sandbox_flags(restricted_host, tmp_path,
                                                                                  monkeypatch):
    """The human's dock click and the agent's launch run the same binary on the same profile: a binary that
    sandboxes must not get --no-sandbox on the dock either, and the dock reuses the agent's probe."""
    from browser import desktop_profile as bd_browser
    for sandbox_ok in (True, False):
        exe, probes = _fake(tmp_path, sandbox_ok=sandbox_ok)
        agent = set(_launch_argv(monkeypatch, exe, f"dock-{sandbox_ok}")) & set(launcher.CHROMIUM_SANDBOX_BYPASS_ARGS)
        dock = set(bd_browser.dock_argv(str(exe), "/p/dir")) & set(launcher.CHROMIUM_SANDBOX_BYPASS_ARGS)
        assert dock == agent and bool(agent) is not sandbox_ok
        # One check per binary; the launch itself starts sandboxed too where that works.
        assert _sandboxed_starts(probes) == (2 if sandbox_ok else 1)


@pytest.mark.platforms("linux")
def test_a_configured_no_sandbox_is_not_second_guessed(restricted_host, tmp_path, monkeypatch):
    monkeypatch.setattr("browser.session_cloud.chromium_args", lambda: ["--no-sandbox"])
    exe, probes = _fake(tmp_path, sandbox_ok=True)
    argv = _launch_argv(monkeypatch, exe, "operator")
    assert argv.count("--no-sandbox") == 1 and "--disable-dev-shm-usage" in argv
    assert _sandboxed_starts(probes) == 0


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("forced", ["root", "docker", "kernel"])
def test_a_host_where_no_binary_can_sandbox_is_not_probed(restricted_host, tmp_path, monkeypatch, forced):
    if forced == "root":
        monkeypatch.setattr(launcher.os, "geteuid", lambda: 0)
    elif forced == "docker":
        monkeypatch.setattr(launcher, "running_in_docker", lambda: True)
    else:
        monkeypatch.setattr(launcher, "apparmor_restricts_unprivileged_userns", lambda: False)
        monkeypatch.setattr(launcher, "userns_sandbox_blocked", lambda: True)
    exe, probes = _fake(tmp_path, sandbox_ok=True)
    assert launcher.sandbox_bypass_for(str(exe)) is True
    assert _sandboxed_starts(probes) == 0
