"""macOS standard mode starts the shared cua-driver daemon from the pinned CuaDriver.app (#159687, #142314).

The driver's own fallback launches a hardcoded /Applications/CuaDriver.app when no daemon is running, which does
not exist when Hermes installed the bundle under ~/.hermes/tools/ and may be another version when it does.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from pathlib import Path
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
            if "--args" in argv and argv[argv.index("--args") + 1] == "serve":
                self.running = self.running or self.comes_up
            return subprocess.CompletedProcess(argv, self.open_returncode, stdout="", stderr="")
        if argv[1:] == ["status"]:
            status = "Cua Driver daemon is running\n  socket: /tmp/already running.sock\n  pid: 42\n" if self.running else ""
            return subprocess.CompletedProcess(argv, 0 if self.running else 1, stdout=status, stderr="")
        if argv[1:] == ["--version"]:
            return subprocess.CompletedProcess(argv, 0, stdout="cua-driver 0.82.1", stderr="")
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
    monkeypatch.setattr(cua_backend_daemon._driver, "_cua_driver_supports_no_overlay", lambda cmd: True)
    monkeypatch.setattr(cua_backend_daemon.time, "sleep", lambda s: None)

    def install(fake: _FakeDriver) -> _FakeDriver:
        monkeypatch.setattr(cua_backend.subprocess, "run", fake)
        return fake

    return install


@pytest.mark.platforms("macos")
@pytest.mark.parametrize("no_overlay", [True, False])
def test_starts_the_daemon_from_the_pinned_bundle_not_applications(mac, monkeypatch, tmp_path, no_overlay):
    """Without the AppKit overlay loop, suppress only the guide window, never the permission gate."""
    driver, app = _pinned_driver(tmp_path)
    fake = mac(_FakeDriver(running=False))
    monkeypatch.setattr(cua_backend, "_cua_no_overlay", lambda: no_overlay)

    assert cua_backend_daemon.ensure_standard_daemon_from_pinned_app(driver) is True

    launch = ["/usr/bin/open", "-n", "-g", "-a", app]
    if no_overlay:
        launch += ["--env", "CUA_DRIVER_RS_PERMISSIONS_PANEL=0"]
    serve = ["serve", "--no-overlay"] if no_overlay else ["serve"]
    assert fake.opens() == [[*launch, "--args", *serve]]
    assert not any("/Applications/CuaDriver.app" in " ".join(c) for c in fake.calls)


@pytest.mark.platforms("macos")
@pytest.mark.parametrize("mode", ["ok", "degraded", "denied", "missing", "bad-utf8", "bad-content", "bad-text", "bad-check"])
def test_doctor_checks_the_signed_app_without_starting_a_daemon(mac, monkeypatch, tmp_path, capsys, mode):
    from tools.computer_use import doctor

    driver, app = _pinned_driver(tmp_path)
    fake = _FakeDriver()
    report = {"schema_version": "1", "overall": mode, "checks": []}

    def run(argv, *args, **kwargs):
        completed = fake(argv, *args, **kwargs)
        if argv[1:] == ["manifest"]:
            completed.stdout = json.dumps({"subcommands": [{"name": "mcp", "args": [
                {"name": "--direct"}, {"name": "--legacy-mcp"}]}]})
        if argv[0] == "/usr/bin/open":
            assert app in argv and "-W" in argv
            assert argv[argv.index("--args") + 1:] == ["mcp", "--direct", "--legacy-mcp"]
            request = Path(argv[argv.index("--stdin") + 1]).read_text(encoding="utf-8")
            init, call = map(json.loads, request.splitlines())
            assert init["method"] == "initialize"
            assert call["params"] == {"name": "health_report", "arguments": {"skip": ["ax_capability"]}}
            dst = Path(argv[argv.index("--stdout") + 1])
            if mode == "bad-utf8":
                dst.write_bytes(b"\xff\n")
            elif mode != "missing":
                result = {
                    "denied": {"isError": True},
                    "bad-content": {"content": 1},
                    "bad-text": {"isError": True, "content": [{"type": "text", "text": [1]}]},
                    "bad-check": {"structuredContent": {**report, "checks": [{"name": [], "status": "pass"}]}},
                }.get(mode, {"structuredContent": report})
                dst.write_text(
                    json.dumps({"id": init["id"], "result": {}}) + "\n" +
                    json.dumps({"id": call["id"], "result": result}) + "\n", encoding="utf-8")
        return completed

    mac(run)
    monkeypatch.setattr(doctor.subprocess, "Popen", lambda *a, **kw: pytest.fail("bare MCP can auto-start a daemon"))
    code = doctor.run_doctor(driver, skip=["ax_capability"], json_output=True)
    assert len(fake.opens()) == 1 and not fake.running
    if mode not in ("ok", "degraded"):
        assert code == 2
        assert "health_report" in capsys.readouterr().err
    else:
        assert code == (0 if mode == "ok" else 1)
        assert json.loads(capsys.readouterr().out)["overall"] == mode


@pytest.mark.platforms("macos")
@pytest.mark.parametrize("commands", [1, [{"name": "mcp", "args": 1}],
                                      [{"name": "mcp", "args": [{"name": "--direct"}, {"name": []}]}]])
def test_doctor_rejects_invalid_manifest_without_launch(mac, tmp_path, commands):
    from tools.computer_use import doctor

    driver, _ = _pinned_driver(tmp_path)
    fake = mac(_FakeDriver())
    with patch.object(doctor, "_driver_json", return_value={"subcommands": commands}), \
            patch.object(doctor.subprocess, "Popen", side_effect=AssertionError("must not auto-launch")):
        assert doctor.run_doctor(driver) == 2
    assert fake.opens() == []


@pytest.mark.platforms("macos")
@pytest.mark.parametrize("source,granted,ready", [("driver-daemon", True, True), ("driver-daemon", False, False),
                                                  ("caller", True, None)])
def test_permission_status_only_reads_the_signed_apps_grants(mac, tmp_path, source, granted, ready):
    driver, app = _pinned_driver(tmp_path)
    fake = _FakeDriver()

    def run(argv, *args, **kwargs):
        completed = fake(argv, *args, **kwargs)
        if argv[0] == "/usr/bin/getconf":
            completed.stdout = str(tmp_path)
        if argv[0] == "/usr/bin/open":
            assert app in argv and "-W" in argv and "--status-only" in argv
            assert "__permissions-host-request" in argv and "--probe-direct-capture" not in argv
            assert argv[argv.index("--env") + 1] == f"TMPDIR={tmp_path}"
            data = {"accessibility": True, "screen_recording": granted, "source": {"attribution": source}}
            Path(argv[argv.index("--result-file") + 1]).write_text(json.dumps({"structuredContent": data}))
        return completed

    mac(run)
    status = permissions.computer_use_status(driver)
    assert len(fake.opens()) == 1 and not fake.running
    assert status["ready"] is ready
    assert not any(c[1:3] == ["permissions", "grant"] for c in fake.calls)


@pytest.mark.platforms("macos")
@pytest.mark.parametrize("version,code", [(None, 0), ("cua-driver 0.82.1", 1), ("", 0), ("cua-driver ???", 0),
                                          ("cua-driver 0.99.0", 0)])
def test_unverified_bundle_version_cannot_use_either_permission_host(mac, tmp_path, version, code):
    driver, _ = _pinned_driver(tmp_path)
    fake = _FakeDriver()

    def run(argv, *args, **kwargs):
        response = fake(argv, *args, **kwargs)
        if argv[1:] == ["--version"]:
            if version is None:
                raise subprocess.TimeoutExpired(argv, 5)
            response.stdout, response.returncode = version, code
        return response

    mac(run)
    status = permissions.computer_use_status(driver)
    assert status["ready"] is None and "version" in status["error"]
    assert fake.opens() == []
    assert not any("permissions" in c or "/usr/bin/getconf" in c for c in fake.calls)


@pytest.mark.platforms("macos")
@pytest.mark.parametrize("grants,ready", [({}, None), ({"accessibility": True}, None),
                                         ({"accessibility": True, "screen_recording": "unknown"}, None),
                                         ({"accessibility": True, "screen_recording": False}, False)])
def test_plain_driver_distinguishes_unknown_grants_from_denial(mac, tmp_path, grants, ready):
    driver = tmp_path / "cua-driver"
    driver.touch(mode=0o755)
    fake = _FakeDriver()

    def run(argv, *args, **kwargs):
        response = fake(argv, *args, **kwargs)
        response.stdout = json.dumps(grants) if argv[1:] == ["permissions", "status", "--json"] else ""
        return response

    mac(run)
    status = permissions.computer_use_status(str(driver))
    assert [str(driver), "permissions", "status", "--json"] in fake.calls
    assert status["ready"] is ready
    assert bool(status["error"]) == (ready is None)


@pytest.mark.platforms("macos")
@pytest.mark.parametrize("replies", [[""], ['{"id":1,"result":{}}', "[]"]], ids=["socket-gone", "bad-reply"])
def test_diagnostics_leave_a_running_shared_driver_alone(mac, tmp_path, replies):
    from tools.computer_use import doctor

    driver, _ = _pinned_driver(tmp_path)
    fake = mac(_FakeDriver(running=True))
    status = permissions.computer_use_status(driver)
    with patch.object(doctor.subprocess, "Popen") as spawn:
        # The daemon answered status but disappeared or sent a malformed MCP response.
        spawn.return_value.stdout.readline.side_effect = replies
        spawn.return_value.stderr.read.return_value = "socket not found"
        assert doctor.run_doctor(driver) == 2
    spawn.assert_called_once()
    assert spawn.call_args.args[0] == [driver, "mcp", "--embedded", "--socket", "/tmp/already running.sock"]
    assert status["ready"] is None and status["error"]  # empty CLI response
    assert [driver, "permissions", "status", "--json"] in fake.calls
    assert fake.opens() == []
    assert not any("stop" in argv for argv in fake.calls)


@pytest.mark.platforms("macos")
@pytest.mark.parametrize("verb", ["doctor", "status"])
def test_failed_diagnostic_signature_check_never_falls_back_to_launch(mac, monkeypatch, tmp_path, verb):
    from tools.computer_use import doctor

    driver, _ = _pinned_driver(tmp_path)
    fake = mac(_FakeDriver())
    monkeypatch.setattr(cua_backend_daemon, "_validate_cua_driver_app_signature", MagicMock(side_effect=RuntimeError("bad signature")))
    with patch.object(doctor.subprocess, "Popen", side_effect=AssertionError("must not auto-launch")):
        if verb == "doctor":
            assert doctor.run_doctor(driver) == 2
        else:
            assert "bad signature" in permissions.computer_use_status(driver)["error"]
    assert fake.opens() == []
    assert [driver, "permissions", "status", "--json"] not in fake.calls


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


@pytest.mark.parametrize("case", ["bundled-only", "final-accessibility-off", "failed-polls", "applications-copy"])
def test_permissions_grant_on_a_bundled_only_mac_runs_the_bundled_permission_host(monkeypatch, tmp_path, case):
    """#167160: `cua-driver permissions grant` (0.52.0 through 0.82.1) always opens /Applications/CuaDriver.app
    as its permission host. With only the bundled app, Hermes runs that host from the bundled app itself
    (`open -n -W -g <app> --args __permissions-host-request --result-file <getconf DARWIN_USER_TEMP_DIR>/...`,
    whatever this process's TMPDIR), in the CLI's order: request, poll, request Screen Recording once
    Accessibility is on, then the test screenshot, judged as cli.rs `permission_grant_is_ready` judges it (all
    three booleans, a verification object, no verification error). Only a successful poll showing both grants ends
    the wait (a failed poll, even after a host status saying both are on, keeps polling to the deadline). With an
    /Applications copy the driver's own `permissions grant` runs as before."""
    import json

    _bundled_nous_mac(monkeypatch, tmp_path, applications_copy=case == "applications-copy")
    monkeypatch.setattr(permissions.sys, "platform", "darwin")
    darwin_temp = tmp_path / "var-folders-T"
    darwin_temp.mkdir()
    monkeypatch.setenv("TMPDIR", str(tmp_path))  # Hermes' own TMPDIR differs from the host's
    driver, app = _pinned_driver(tmp_path)
    monkeypatch.setattr("tools.computer_use.cua_backend_driver.resolve_cua_driver_cmd", lambda cmd=None: driver)
    fake = _FakeDriver(running=True)
    hosts: list = []
    granted = {"accessibility": case == "failed-polls", "screen_recording": case == "failed-polls"}
    pending: list = []  # a host run raises a prompt; the user's grant shows on the next status poll

    def run(argv, *args, **kwargs):
        argv = [str(a) for a in argv]
        if argv == ["/usr/bin/getconf", "DARWIN_USER_TEMP_DIR"]:
            return subprocess.CompletedProcess(argv, 0, stdout=f"{darwin_temp}/\n", stderr="")
        if argv[:5] == ["/usr/bin/open", "-n", "-W", "-g", app]:
            hosts.append(argv)
            result = argv[argv.index("--result-file") + 1]
            assert os.path.dirname(result).rstrip("/") == str(darwin_temp), "the host only reads its own temp dir"
            status = dict(granted)
            if "--probe-direct-capture" in argv:
                status.update(screen_recording_capturable=True, direct_capture_verification={"verified_at": 1})
                if case == "final-accessibility-off":
                    status["accessibility"] = False
            else:
                pending.append("screen_recording" if granted["accessibility"] else "accessibility")
            with open(result, "w", encoding="utf-8") as fh:
                json.dump({"structuredContent": status}, fh)
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        if argv[1:] == ["permissions", "status", "--json"]:
            if case == "failed-polls":  # the daemon never answers, though the host's own status looked granted
                return subprocess.CompletedProcess(argv, 1, stdout="", stderr="daemon not running")
            for field in pending:
                granted[field] = True
            pending.clear()
            return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(granted), stderr="")
        return _codesign_nous(fake)(argv, *args, **kwargs)

    monkeypatch.setattr(cua_backend.subprocess, "run", run)
    monkeypatch.setattr(permissions.subprocess, "run", run)

    code = permissions.request_permissions_grant()
    cli_grant = [c for c in fake.calls if c[1:] == ["permissions", "grant"]]
    if case == "failed-polls":
        assert code == 1 and len(hosts) == 1, hosts  # no test screenshot: the grants were never confirmed
        return
    if case == "applications-copy":
        assert code == 0 and hosts == [] and len(cli_grant) == 1
        return
    assert cli_grant == [] and len(hosts) == 3  # Accessibility, Screen Recording, the test screenshot
    for argv in hosts:
        assert argv[5:9] == ["--env", f"TMPDIR={darwin_temp}/", "--args", "__permissions-host-request"]
        assert "--status-only" not in argv
    assert hosts[-1][-1] == "--probe-direct-capture"
    assert code == (1 if case == "final-accessibility-off" else 0)


def test_permission_host_sentinel_is_validated_for_the_pinned_driver():
    """`__permissions-host-request` is a PRIVATE argv sentinel of cua-driver (check_permissions.rs), and its result
    rules live in cli.rs. A pin bump must re-check both against the new tag, then add the version here."""
    import json
    from pathlib import Path

    lock = json.loads((Path(permissions.__file__).resolve().parents[2] / "pm" / "lock.json").read_text(encoding="utf-8"))
    pinned = lock["packages"]["cua-driver"]["version"]
    assert pinned in cua_backend_daemon.PERMISSIONS_HOST_VALIDATED_VERSIONS, (
        f"cua-driver {pinned} is pinned: re-validate __permissions-host-request and the host's result-file rules")
