"""macOS standard mode starts the shared cua-driver daemon from the pinned CuaDriver.app (#159687, #142314).

The driver's own fallback launches a hardcoded /Applications/CuaDriver.app when no daemon is running, which does
not exist when Hermes installed the bundle under ~/.hermes/tools/ and may be another version when it does.
"""

from __future__ import annotations

import asyncio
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


@pytest.mark.parametrize("case", ["daemon_answers", "daemon_never_answers", "applications_copy_present"])
def test_a_bundled_nous_signed_driver_runs_standard_mode_without_an_applications_copy(monkeypatch, tmp_path, case):
    """#167160: on a Mac with only the CuaDriver.app bundled in Hermes Agent.app (re-signed by Nous, team
    763K57MW7Z) and no /Applications copy, standard mode starts the shared daemon from the bundled app through the
    real signature check, so `cua-driver mcp` finds it running (cua-driver-rs 0.52.0 `run_mcp_via_daemon_proxy`
    only launches /Applications/CuaDriver.app when no daemon listens). When that daemon cannot start, the session
    fails with the reason instead of the driver's opaque "launching /Applications/CuaDriver.app exited Some(1)";
    with an /Applications copy present the driver's own fallback is left as it was."""
    monkeypatch.setattr(cua_backend_daemon.facts, "os_family", lambda: "darwin")
    monkeypatch.setattr(cua_backend_daemon.shutil, "which", lambda name: "/usr/bin/codesign")
    monkeypatch.setattr(cua_backend_daemon._driver, "_mcp_args_with_overlay_flag", lambda args, driver_cmd="": list(args))
    fallback = tmp_path / "Applications" / "CuaDriver.app"
    if case == "applications_copy_present":
        fallback.mkdir(parents=True)
    monkeypatch.setattr(cua_backend_daemon, "_DRIVER_FALLBACK_APP", str(fallback), raising=False)
    now = [0.0]  # the readiness poll's clock: each sleep advances it
    monkeypatch.setattr(cua_backend_daemon.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(cua_backend_daemon.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    fake = _FakeDriver(running=False, comes_up=case == "daemon_answers")

    def run(argv, *args, **kwargs):
        if str(argv[0]) == "/usr/bin/codesign":  # what codesign -dv reports for the bundled app
            fake.calls.append([str(a) for a in argv])
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr=(
                "Executable=.../CuaDriver.app/Contents/MacOS/cua-driver\nIdentifier=com.trycua.driver\n"
                "Authority=Developer ID Application: Nous Research (763K57MW7Z)\nTeamIdentifier=763K57MW7Z\n"))
        return fake(argv)

    monkeypatch.setattr(cua_backend.subprocess, "run", run)
    driver, app = _pinned_driver(tmp_path)

    started = cua_backend_daemon.ensure_standard_daemon_from_pinned_app(driver)
    assert fake.opens() == [["/usr/bin/open", "-n", "-g", "-a", app, "--args", "serve"]]  # the bundled app
    if case == "daemon_never_answers":
        with pytest.raises(RuntimeError, match="did not answer") as raised:
            cua_backend_daemon.raise_if_no_standard_daemon(driver)
        assert app in str(raised.value)
    else:
        cua_backend_daemon.raise_if_no_standard_daemon(driver)  # mcp proceeds (to the daemon, or the fallback)
        assert started is (case == "daemon_answers")
    assert not any(str(fallback) in " ".join(c) for c in fake.calls)
