"""The AppArmor userns arm of the Chromium sandbox bypass is a property of the binary, not the host.

Under ``kernel.apparmor_restrict_unprivileged_userns=1`` only a Chromium without a ``userns`` grant (the
PM/Playwright build) dies with ``No usable sandbox!``; a ``browser.executable_path`` pin that has one (the
chromium snap, Google Chrome under Ubuntu's ``/etc/apparmor.d/chrome``) must keep its sandbox. A fake
``chromium`` stands in for both kinds: started without ``--no-sandbox`` it counts the start, and the blocked kind
dies with Chromium's sandbox FATAL and the long stack trace that follows it; otherwise it writes ``DevToolsActivePort`` like a real browser. As some real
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
            sys.stderr.write({refusal!r} + "\\n")
            sys.stderr.write("#0 0x5611e27941ea (/opt/chromium/chrome+0x47001e9)\\n" * 40)
            sys.exit(134)
    os.makedirs(udd, exist_ok=True)
    with open(os.path.join(udd, "argv.json"), "w") as f:
        json.dump(sys.argv, f)
    with open(os.path.join(udd, "DevToolsActivePort"), "w") as f:
        f.write("45678\\n/devtools/browser/fake-id\\n")
    time.sleep(600)
''')


_NO_USABLE_SANDBOX = "[1:1:FATAL:zygote_host_impl_linux.cc(128)] No usable sandbox! ..."


def _fake(tmp_path: Path, *, sandbox_ok: bool, refusal: str = _NO_USABLE_SANDBOX) -> tuple[Path, Path]:
    name = "chromium-with-userns-grant" if sandbox_ok else "chromium-without-userns-grant"
    script, probes = tmp_path / name, tmp_path / f"{name}.probes"
    script.write_text(_FAKE.format(python=sys.executable, probes=str(probes), sandbox_ok=sandbox_ok,
                                   refusal=refusal))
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
@pytest.mark.parametrize("failure", ["profile dir", "spawn", "exit"])
def test_a_check_that_fails_for_another_reason_is_asked_again(restricted_host, tmp_path, monkeypatch, failure):
    """A full disk or a process limit during the check says nothing about the binary's sandbox: that launch gets
    the bypass, the next one checks again and keeps the sandbox."""
    exe, _ = _fake(tmp_path, sandbox_ok=True)
    # Only the check fails: the launch prepares its own dir before it, and spawns after it.
    broken = iter([False, True] if failure == "profile dir" else [True])
    name = "_prepare_dir" if failure == "profile dir" else "_spawn"
    real = getattr(launcher, name)

    def once_broken(*args):
        if not next(broken, False):
            return real(*args)
        if failure == "exit":
            return real([sys.executable, "-c", "import sys; sys.exit('FATAL: cannot write /home/sandbox/p')"], *args[1:])
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(launcher, name, once_broken)
    assert "--no-sandbox" in _launch_argv(monkeypatch, exe, "first")
    assert "--no-sandbox" not in _launch_argv(monkeypatch, exe, "second")


@pytest.mark.platforms("linux")
def test_a_check_that_runs_out_of_time_is_not_repeated(restricted_host, tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "_SANDBOX_PROBE_TIMEOUT_S", 0.5)
    exe, starts = tmp_path / "chromium-that-hangs", tmp_path / "starts"
    exe.write_text(f"#!/bin/sh\necho start >> '{starts}'\nexec sleep 600\n")
    exe.chmod(0o755)
    assert [launcher.sandbox_bypass_for(str(exe)) for _ in range(2)] == [True, True]
    assert _sandboxed_starts(starts) == 1


@pytest.mark.platforms("linux")
def test_a_sandbox_failure_names_the_way_out(restricted_host, tmp_path):
    """Chromium's stack trace pushes its sandbox message out of the quoted log tail; the hint must survive that."""
    exe, _ = _fake(tmp_path, sandbox_ok=False)
    browser, err = launcher.launch_chromium("own", executable=str(exe), sandbox_bypass=False, env=dict(os.environ))
    assert browser is None and "No usable sandbox" in err and "browser.chromium_args" in err


_CREDENTIALS = "[1:1:1230/050145.5:FATAL:sandbox/linux/services/credentials.cc:131] Check failed: . : "
_NAMESPACE = "Failed to move to new namespace: PID namespaces supported, Network namespace supported, but failed: errno = "


@pytest.mark.platforms("linux")
@pytest.mark.parametrize(("said", "standing"), [
    (_CREDENTIALS + "Permission denied (13)", True),
    (_CREDENTIALS + "Resource temporarily unavailable (11)", False),
    (_NAMESPACE + "Operation not permitted", True),
    (_NAMESPACE + "Resource temporarily unavailable", False),
])
def test_every_wording_of_a_refusal_is_remembered_and_a_passing_failure_is_not(restricted_host, tmp_path, said, standing):
    """Not every Chromium says ``No usable sandbox``; the same line with another errno (a process limit) may
    not come back at the next launch."""
    exe, probes = _fake(tmp_path, sandbox_ok=False, refusal=said)
    assert [launcher.sandbox_bypass_for(str(exe)) for _ in range(2)] == [True, True]
    assert _sandboxed_starts(probes) == (1 if standing else 2)
    _, err = launcher.launch_chromium("own", executable=str(exe), sandbox_bypass=False, env=dict(os.environ))
    if standing:
        assert said in err and "add --no-sandbox to browser.chromium_args" in err


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("host_answer", [True, False])
def test_the_dock_line_builds_on_a_launcher_loaded_before_an_update(monkeypatch, host_answer):
    """A gateway that outlives an in-place update holds the old launcher and first imports the new
    ``desktop_profile`` when the Bot Desktop is used."""
    import browser
    monkeypatch.delattr(launcher, "sandbox_bypass_for")
    monkeypatch.setattr(launcher, "needs_chromium_sandbox_bypass", lambda: host_answer)
    monkeypatch.delitem(sys.modules, "browser.desktop_profile", raising=False)
    monkeypatch.delattr(browser, "desktop_profile", raising=False)
    from browser import desktop_profile
    assert ("--no-sandbox" in desktop_profile.dock_argv("/opt/chrome", "/p/dir")) is host_answer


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
@pytest.mark.parametrize("flag", ["--no-sandbox", "-no-sandbox", "--no-sandbox=1"])
def test_a_configured_no_sandbox_is_not_second_guessed(restricted_host, tmp_path, monkeypatch, flag):
    monkeypatch.setattr("browser.session_cloud.chromium_args", lambda: [flag])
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
