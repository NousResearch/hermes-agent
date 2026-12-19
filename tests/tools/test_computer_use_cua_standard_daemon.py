"""macOS standard mode starts the shared cua-driver daemon from the pinned CuaDriver.app (#159687, #142314).

The driver's own fallback launches a hardcoded /Applications/CuaDriver.app when no daemon is running, which does
not exist when Hermes installed the bundle under ~/.hermes/tools/ and may be another version when it does.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tools.computer_use import cua_backend
from tools.computer_use import cua_backend_daemon
from tools.computer_use import permissions


class _FakeDriver:
    """Records every subprocess.run argv; `status` answers 0 only once a daemon was opened (or from the start)."""

    def __init__(self, *, running: bool = False, comes_up: bool = True) -> None:
        self.calls: list[list[str]] = []
        self.running = running
        self.comes_up = comes_up
        self.open_returncode = 0

    def __call__(self, argv, *args, **kwargs):
        argv = [str(a) for a in argv]
        self.calls.append(argv)
        if argv[0] == "/usr/bin/open":
            self.running = self.running or self.comes_up
            return subprocess.CompletedProcess(argv, self.open_returncode, stdout="", stderr="")
        if argv[1:] == ["status"]:
            return subprocess.CompletedProcess(argv, 0 if self.running else 1, stdout="", stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    def opens(self) -> list[list[str]]:
        return [c for c in self.calls if c[0] == "/usr/bin/open"]


def _pinned_driver(tmp_path) -> tuple[str, str]:
    app = tmp_path / "tools" / "cua-driver-0.52.0-darwin-arm64" / "CuaDriver.app"
    executable = app / "Contents" / "MacOS" / "cua-driver"
    executable.parent.mkdir(parents=True)
    executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    executable.chmod(0o755)
    return str(executable), str(app)


@pytest.fixture
def mac(monkeypatch):
    monkeypatch.setattr(cua_backend_daemon, "_validate_cua_driver_app_signature", lambda app, timeout: None)
    monkeypatch.setattr(cua_backend_daemon._driver, "_mcp_args_with_overlay_flag", lambda args, driver_cmd="": list(args))
    monkeypatch.setattr(cua_backend_daemon.time, "sleep", lambda s: None)

    def install(fake: _FakeDriver) -> _FakeDriver:
        monkeypatch.setattr(cua_backend.subprocess, "run", fake)
        return fake

    return install


@pytest.mark.platforms("macos")
def test_starts_the_daemon_from_the_pinned_bundle_not_applications(mac, tmp_path):
    driver, app = _pinned_driver(tmp_path)
    fake = mac(_FakeDriver(running=False))

    assert cua_backend_daemon.ensure_standard_daemon_from_pinned_app(driver) is True

    assert fake.opens() == [["/usr/bin/open", "-n", "-g", "-a", app, "--args", "serve"]]
    assert not any("/Applications/CuaDriver.app" in " ".join(c) for c in fake.calls)


def _doctor(fake, monkeypatch) -> str:
    from tools.computer_use import doctor

    def popen(argv, *args, **kwargs):  # the spawn is all this test needs: stop there
        fake.calls.append([str(a) for a in argv])
        raise OSError("stopped after the spawn")

    monkeypatch.setattr(doctor.subprocess, "Popen", popen)
    assert doctor.run_doctor() == 2
    return "mcp"


def _permission_status(fake, monkeypatch) -> str:
    permissions.computer_use_status()
    return "permissions status --json"


@pytest.mark.platforms("macos")
@pytest.mark.parametrize("entry", [_doctor, _permission_status], ids=["doctor", "permission-status"])
def test_doctor_and_permission_status_start_the_pinned_daemon_before_the_driver_verb(mac, monkeypatch, tmp_path,
                                                                                     entry):
    """`cua-driver mcp` and `permissions status` launch /Applications/CuaDriver.app when no daemon is running."""
    driver, app = _pinned_driver(tmp_path)
    monkeypatch.setattr("tools.computer_use.cua_backend_driver.resolve_cua_driver_cmd", lambda cmd=None: driver)
    fake = mac(_FakeDriver(running=False))

    verb = entry(fake, monkeypatch)

    verbs = [c[0] if c[0] == "/usr/bin/open" else " ".join(c[1:]) for c in fake.calls]
    assert verbs.index("/usr/bin/open") < verbs.index(verb)
    assert fake.opens()[0][4] == app


@pytest.mark.platforms("macos")
def test_unverified_signature_is_never_launched(mac, monkeypatch, tmp_path):
    driver, _ = _pinned_driver(tmp_path)
    fake = mac(_FakeDriver(running=False))

    def reject(app, timeout):
        raise RuntimeError("signed by team 'XXXX'")

    monkeypatch.setattr(cua_backend_daemon, "_validate_cua_driver_app_signature", reject)

    assert cua_backend_daemon.ensure_standard_daemon_from_pinned_app(driver) is False
    assert fake.opens() == []


@pytest.mark.platforms("not macos")
def test_noop_off_macos(monkeypatch, tmp_path):
    fake = _FakeDriver(running=False)
    monkeypatch.setattr(cua_backend.subprocess, "run", fake)

    assert cua_backend_daemon.ensure_standard_daemon_from_pinned_app(str(tmp_path / "cua-driver")) is False
    assert fake.calls == []


@pytest.mark.platforms("macos")
@pytest.mark.parametrize(("codesign_seconds", "opens"), [(11.0, 0), (2.0, 1)], ids=["spent-before-launch", "never-answers"])
def test_every_probe_launch_and_poll_share_one_15s_budget(mac, monkeypatch, tmp_path, codesign_seconds, opens):
    """Each probe hangs for the timeout it is given (codesign for *codesign_seconds*): the whole start stays
    within 15 s, and `open` is never started once too little budget is left for it."""
    driver, _ = _pinned_driver(tmp_path)
    now = [0.0]
    monkeypatch.setattr(cua_backend_daemon.time, "monotonic", lambda: now[0])
    hanging = _FakeDriver(running=False, comes_up=False)

    def run(argv, *args, timeout, **kwargs):
        now[0] += 0.5 if argv[0] == "/usr/bin/open" else timeout
        return hanging(argv)

    def codesign(app, timeout=15.0):
        now[0] += min(codesign_seconds, timeout)

    mac(run)
    monkeypatch.setattr(cua_backend_daemon.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    monkeypatch.setattr(cua_backend_daemon, "_validate_cua_driver_app_signature", codesign)

    assert cua_backend_daemon.ensure_standard_daemon_from_pinned_app(driver) is False
    assert now[0] <= 15.0
    assert len(hanging.opens()) == opens


@pytest.mark.platforms("macos")
def test_permissions_grant_starts_the_pinned_daemon_before_the_driver_verb(mac, monkeypatch, tmp_path):
    """`cua-driver permissions grant` launches /Applications/CuaDriver.app itself when no daemon is running."""
    # With an /Applications copy the driver's own grant runs (a bundled-only Mac runs the bundled permission
    # host instead: test_permissions_grant_on_a_bundled_only_mac_runs_the_bundled_permission_host).
    (tmp_path / "Applications" / "CuaDriver.app").mkdir(parents=True)
    monkeypatch.setattr(cua_backend_daemon, "_DRIVER_FALLBACK_APP", str(tmp_path / "Applications" / "CuaDriver.app"))
    driver, app = _pinned_driver(tmp_path)
    monkeypatch.setattr("tools.computer_use.cua_backend_driver.resolve_cua_driver_cmd", lambda cmd=None: driver)
    fake = mac(_FakeDriver(running=False))

    assert permissions.request_permissions_grant() == 0

    verbs = [c[0] if c[0] == "/usr/bin/open" else " ".join(c[1:]) for c in fake.calls]
    assert verbs.index("/usr/bin/open") < verbs.index("permissions grant")
    assert fake.opens()[0][4] == app


def test_standard_session_starts_the_pinned_daemon_before_spawning_mcp(tmp_path, monkeypatch):
    """The computer_use session (standard mode) asks for the pinned daemon before it spawns `cua-driver mcp`."""
    from tests.computer_use_fakes import reset_backend
    from tools.computer_use.cua_backend_session import _AsyncBridge, _CuaDriverSession

    reset_backend()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    order: list[str] = []
    monkeypatch.setattr(cua_backend_daemon, "ensure_standard_daemon_from_pinned_app",
                        lambda cmd: order.append(f"ensure {cmd}") or False)
    session = _CuaDriverSession(_AsyncBridge())

    async def drive_lifecycle():
        def capture_params(**kwargs):
            order.append(f"spawn {kwargs['command']} {' '.join(kwargs['args'])}")
            return MagicMock()

        with patch("tools.computer_use.cua_backend_driver.resolve_cua_driver_cmd", return_value="/opt/cua-driver"), \
                patch("tools.computer_use.cua_backend_driver._resolve_mcp_invocation",
                      return_value=("/opt/cua-driver", ["mcp"])), \
                patch("mcp.StdioServerParameters", side_effect=capture_params), \
                patch("mcp.client.stdio.stdio_client") as stdio_client, \
                patch("mcp.ClientSession") as client_session:
            stdio_client.return_value.__aenter__ = AsyncMock(return_value=(MagicMock(), MagicMock()))
            stdio_client.return_value.__aexit__ = AsyncMock(return_value=None)
            live_session = MagicMock()
            live_session.initialize = AsyncMock()
            live_session.list_tools = AsyncMock(return_value=MagicMock(tools=[]))
            client_session.return_value.__aenter__ = AsyncMock(return_value=live_session)
            client_session.return_value.__aexit__ = AsyncMock(return_value=None)

            async def stop_when_ready():
                while session._shutdown_event is None:
                    await asyncio.sleep(0)
                session._shutdown_event.set()

            stop_task = asyncio.create_task(stop_when_ready())
            try:
                await session._lifecycle_coro()
            finally:
                await stop_task

    try:
        asyncio.run(drive_lifecycle())
    finally:
        reset_backend()

    assert order == ["ensure /opt/cua-driver", "spawn /opt/cua-driver mcp"]


def _bundled_nous_mac(monkeypatch, tmp_path, *, applications_copy=False):
    """A Mac with only the CuaDriver.app bundled in Hermes Agent.app (re-signed by Nous, team 763K57MW7Z):
    the real signature check reads this codesign output; /Applications/CuaDriver.app exists only if asked."""
    monkeypatch.setattr(cua_backend_daemon.facts, "os_family", lambda: "darwin")
    monkeypatch.setattr(cua_backend_daemon.shutil, "which", lambda name: "/usr/bin/codesign")
    monkeypatch.setattr(cua_backend_daemon._driver, "_mcp_args_with_overlay_flag", lambda args, driver_cmd="": list(args))
    fallback = tmp_path / "Applications" / "CuaDriver.app"
    if applications_copy:
        fallback.mkdir(parents=True)
    monkeypatch.setattr(cua_backend_daemon, "_DRIVER_FALLBACK_APP", str(fallback), raising=False)
    now = [0.0]  # the readiness poll's clock: each sleep advances it
    monkeypatch.setattr(cua_backend_daemon.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(cua_backend_daemon.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    return fallback


def _codesign_nous(fake):
    def run(argv, *args, **kwargs):
        if str(argv[0]) == "/usr/bin/codesign":  # what codesign -dv reports for the bundled app
            fake.calls.append([str(a) for a in argv])
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr=(
                "Executable=.../CuaDriver.app/Contents/MacOS/cua-driver\nIdentifier=com.trycua.driver\n"
                "Authority=Developer ID Application: Nous Research (763K57MW7Z)\nTeamIdentifier=763K57MW7Z\n"))
        return fake(argv, *args, **kwargs)
    return run


@pytest.mark.parametrize("case", ["daemon_answers", "still_down", "ready_late", "applications_copy_present"])
def test_a_bundled_nous_signed_driver_runs_standard_mode_without_an_applications_copy(monkeypatch, tmp_path, case):
    """#167160: standard mode starts the shared daemon from the bundled app through the real signature check, so
    `cua-driver mcp` finds it (cua-driver-rs 0.52.0 `run_mcp_via_daemon_proxy` relaunches /Applications/
    CuaDriver.app only when no daemon listens). Each start returns its own result. It explains a failed connect
    only while it still does: no /Applications copy and, rechecked, no daemon; a daemon that came up late is
    used, and with an /Applications copy the driver's own fallback is left as it was."""
    import threading

    fallback = _bundled_nous_mac(monkeypatch, tmp_path, applications_copy=case == "applications_copy_present")
    fake = _FakeDriver(running=False, comes_up=case == "daemon_answers")
    monkeypatch.setattr(cua_backend.subprocess, "run", _codesign_nous(fake))
    driver, app = _pinned_driver(tmp_path)

    failure = cua_backend_daemon.start_standard_daemon(driver)
    assert fake.opens() == [["/usr/bin/open", "-n", "-g", "-a", app, "--args", "serve"]]  # the bundled app
    if case == "daemon_answers":
        assert failure == "" and cua_backend_daemon.connect_failure_reason(driver, failure) == ""
    else:
        assert "did not answer" in failure and app in failure
        other: list = []  # another session's start meanwhile has its own result and leaves this one's alone
        fake.running = True
        worker = threading.Thread(target=lambda: other.append(cua_backend_daemon.start_standard_daemon(driver)))
        worker.start()
        worker.join()
        assert other == [""]
        fake.running = case == "ready_late"
        reason = cua_backend_daemon.connect_failure_reason(driver, failure)
        assert reason == (failure if case == "still_down" else "")
    assert not any(str(fallback) in " ".join(c) for c in fake.calls)


@pytest.mark.parametrize("applications_copy", [False, True], ids=["bundled-only", "applications-copy"])
def test_permissions_grant_on_a_bundled_only_mac_runs_the_bundled_permission_host(monkeypatch, tmp_path,
                                                                                    applications_copy):
    """#167160: `cua-driver permissions grant` (0.52.0 through 0.76.3) always opens /Applications/CuaDriver.app
    as its permission host. With only the bundled app, Hermes runs that host from the bundled app itself
    (`open -n -W -g <app> --args __permissions-host-request --result-file <darwin temp>/cua-driver-permissions-*.json`),
    asks for Screen Recording once Accessibility is on, and verifies with a test screenshot. With an /Applications
    copy the driver's own `permissions grant` runs as before."""
    import json

    _bundled_nous_mac(monkeypatch, tmp_path, applications_copy=applications_copy)
    monkeypatch.setattr(permissions.sys, "platform", "darwin")
    monkeypatch.setattr(permissions.os, "confstr", lambda name: str(tmp_path), raising=False)
    driver, app = _pinned_driver(tmp_path)
    monkeypatch.setattr("tools.computer_use.cua_backend_driver.resolve_cua_driver_cmd", lambda cmd=None: driver)
    fake = _FakeDriver(running=True)
    hosts: list = []
    granted = {"accessibility": False, "screen_recording": False}

    def run(argv, *args, **kwargs):
        argv = [str(a) for a in argv]
        if argv[:5] == ["/usr/bin/open", "-n", "-W", "-g", app]:  # the permission host: one grant per run
            hosts.append(argv)
            result = argv[argv.index("--result-file") + 1]
            assert os.path.dirname(result) == str(tmp_path) and os.path.basename(result).startswith("cua-driver-permissions-")
            granted["screen_recording" if granted["accessibility"] else "accessibility"] = True
            status = {**granted, "screen_recording_capturable": "--probe-direct-capture" in argv}
            with open(result, "w", encoding="utf-8") as fh:
                json.dump({"structuredContent": status}, fh)
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        if argv[1:] == ["permissions", "status", "--json"]:
            return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(granted), stderr="")
        return _codesign_nous(fake)(argv, *args, **kwargs)

    monkeypatch.setattr(cua_backend.subprocess, "run", run)
    monkeypatch.setattr(permissions.subprocess, "run", run)

    assert permissions.request_permissions_grant() == 0
    cli_grant = [c for c in fake.calls if c[1:] == ["permissions", "grant"]]
    if applications_copy:
        assert hosts == [] and len(cli_grant) == 1
    else:
        assert cli_grant == [] and len(hosts) == 3  # Accessibility, Screen Recording, the test screenshot
        assert all(h[5:7] == ["--args", "__permissions-host-request"] for h in hosts)
        assert hosts[-1][-1] == "--probe-direct-capture"
