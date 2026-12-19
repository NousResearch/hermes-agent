"""A host gateway respawned by the restart watcher must stay the host under a sticky named profile.

``hermes update`` relaunches the multiplex host through the detached restart watcher. The respawn
carries no supervisor marker, so a selector-less ``gateway run`` follows the sticky ``active_profile``
(#22502): after ``hermes profile use <named>`` it re-homed into that profile and was refused ("Profile
'<named>' does not get a gateway of its own"). The update reported the restart as done and the host
stayed down (#132645).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli import gateway

_HOST_ARGV = [sys.executable, "-m", "hermes_cli.main", "gateway", "run", "--replace"]
_OLD_PID = 4242


@pytest.fixture
def sticky_named_profile(tmp_path, monkeypatch):
    """``active_profile`` names ``worker``; the updater runs on that profile's home, unsupervised."""
    root = tmp_path / ".hermes"
    worker = root / "profiles" / "worker"
    worker.mkdir(parents=True)
    (worker / "config.yaml").write_text("{}\n", encoding="utf-8")
    (root / "active_profile").write_text("worker", encoding="utf-8")
    monkeypatch.setattr("hermes_constants._get_platform_default_hermes_home", lambda: root)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(worker))
    for var in ("HERMES_SUPERVISED_CHILD", "HERMES_S6_SUPERVISED_CHILD", "INVOCATION_ID",
                "HERMES_GATEWAY_EXTERNAL_SUPERVISOR", "HERMES_GATEWAY_PROFILE_PIN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("agent.secret_scope.is_multiplex_active", lambda: False)
    return root


class _HostRecord:
    """The host's published rendezvous record; it disappears when the host dies."""

    def __init__(self, monkeypatch, profiles: tuple[str, ...], pid: int = _OLD_PID):
        from gateway import host_rendezvous as hr

        self.alive = True
        record = type("Record", (), {"profiles": profiles, "pid": pid})()
        monkeypatch.setattr(hr, "read_record", lambda role, **_kw: record if self.alive else None)
        monkeypatch.setattr(hr, "record_names_live_owner", lambda _record: self.alive)


def _capture_spawns(monkeypatch, envs: list | None = None) -> list[list[str]]:
    spawned: list[list[str]] = []

    def popen(argv, *a, **kw):
        spawned.append(list(argv))
        if envs is not None:
            envs.append(dict(kw.get("env") or {}))
        return object()

    monkeypatch.setattr(subprocess, "Popen", popen)
    return spawned


def _respawned_home(monkeypatch, root: Path, watcher_argv: list[str], env_home: str | None = None) -> Path:
    """Run the CLI profile pre-parse on the argv the watcher will respawn, in the respawn's env
    (``env_home``: the watcher env's ``HERMES_HOME``; the host's default root when omitted)."""
    respawn = watcher_argv[watcher_argv.index(str(_OLD_PID)) + 1:]
    monkeypatch.setenv("HERMES_HOME", env_home or str(root))  # host_gateway_child_env targets the default root
    monkeypatch.setattr(sys, "argv", ["hermes", *respawn[respawn.index("hermes_cli.main") + 1:]])
    from hermes_cli.main import _apply_profile_override

    _apply_profile_override()
    return Path(os.environ["HERMES_HOME"]).resolve()


def test_live_single_profile_host_respawns_on_the_default_root(sticky_named_profile, monkeypatch):
    """Profile-derived / fleet path: identity inferred while the host is live (``host=None``)."""
    _HostRecord(monkeypatch, ("default",))
    spawned = _capture_spawns(monkeypatch)

    assert gateway.launch_detached_gateway_restart_by_cmdline(_OLD_PID, list(_HOST_ARGV))

    assert _respawned_home(monkeypatch, sticky_named_profile, spawned[0]) == sticky_named_profile.resolve()


def _windows_pause_fixture(monkeypatch, paused_home: Path):
    """The Windows update pause on one unmapped selector-less gateway (``_OLD_PID``) on *paused_home*."""
    from hermes_cli import main as cli_main
    import gateway.status as gateway_status
    from hermes_cli import update_cmd_windows

    monkeypatch.setattr(cli_main, "_is_windows", lambda: True)
    monkeypatch.setattr(update_cmd_windows, "_discover_windows_gateways", lambda: ({}, [], set(), [_OLD_PID]))
    monkeypatch.setattr(update_cmd_windows, "_request_socket_pauses", lambda *a, **_kw: ({}, [], []))
    monkeypatch.setattr(update_cmd_windows, "_record_attested_cold_start_profiles", lambda token, running: None)
    monkeypatch.setattr(cli_main, "_venv_launcher_ancestors", lambda pids: [])
    monkeypatch.setattr(cli_main, "_wait_for_windows_update_gateway_exit", lambda pids, timeout: set())
    monkeypatch.setattr(gateway, "_capture_gateway_argv", lambda pid: list(_HOST_ARGV))
    monkeypatch.setattr(gateway_status, "get_process_start_time", lambda pid: None)
    monkeypatch.setattr(gateway_status, "terminate_pid", lambda pid, **_kw: None)
    # The pause proves each unmapped gateway's home before any stop.
    monkeypatch.setattr("hermes_cli.update_fleet_scope.gateway_pid_home", lambda pid: str(paused_home))


def _respawn_is_ready(monkeypatch, entry: dict, respawn: list[str], pid: int = _OLD_PID + 1) -> bool:
    """Does the update's readiness check accept a gateway running *respawn* as *entry*'s replacement?"""
    import psutil
    import gateway.status as gateway_status
    from hermes_cli import update_cmd_windows

    monkeypatch.setattr(psutil, "Process", lambda _pid: type("P", (), {"cmdline": lambda self: respawn})())
    monkeypatch.setattr(update_cmd_windows, "_owned_gateway_pids", lambda pids: pids)
    monkeypatch.setattr(gateway_status, "_looks_like_gateway_process", lambda _pid: True)
    return update_cmd_windows._unmapped_ready_filter(entry, set())([pid]) == [pid]


def test_windows_update_relaunch_keeps_the_host_after_its_record_is_gone(sticky_named_profile, monkeypatch):
    """Windows ``hermes update``: pause (classify + kill) an unmapped host, then relaunch it."""
    from hermes_cli import update_cmd_windows

    record = _HostRecord(monkeypatch, ("default", "worker"))
    _windows_pause_fixture(monkeypatch, sticky_named_profile)  # the host runs on the default root

    token = update_cmd_windows._pause_windows_gateways_for_update()
    record.alive = False  # the update runs; the host and its rendezvous record are gone
    spawned = _capture_spawns(monkeypatch)
    _launched, launched_unmapped = update_cmd_windows._relaunch_paused_gateways({}, token["unmapped"])

    # The readiness check that retires the update's restart debt recognises the gateway it spawned.
    respawn = spawned[0][spawned[0].index(str(_OLD_PID)) + 1:]
    assert _respawn_is_ready(monkeypatch, launched_unmapped[0], respawn)

    assert _respawned_home(monkeypatch, sticky_named_profile, spawned[0]) == sticky_named_profile.resolve()


def test_windows_update_confirms_a_host_whose_discovered_home_follows_the_sticky_profile(sticky_named_profile, monkeypatch):
    """A selector-less host started before ``profile use worker``: discovery reads its home through today's
    sticky profile (``profiles/worker``), but its own live record names it, so it is replayed as the host on
    the root, and the readiness check takes that root gateway as its replacement."""
    from hermes_cli import update_cmd_windows

    worker_home = sticky_named_profile / "profiles" / "worker"
    record = _HostRecord(monkeypatch, ("default",))
    _windows_pause_fixture(monkeypatch, worker_home)

    token = update_cmd_windows._pause_windows_gateways_for_update()
    record.alive = False
    spawned = _capture_spawns(monkeypatch)
    _launched, launched_unmapped = update_cmd_windows._relaunch_paused_gateways({}, token["unmapped"])
    respawn = spawned[0][spawned[0].index(str(_OLD_PID)) + 1:]
    assert _respawned_home(monkeypatch, sticky_named_profile, spawned[0]) == sticky_named_profile.resolve()

    # The replacement runs on the root (the host env): discovery reads it there from its pinned argv, or (no
    # argv reader on Windows) through the same sticky profile it read the paused host through.
    for read_home in (sticky_named_profile, worker_home):
        monkeypatch.setattr("hermes_cli.update_fleet_scope.gateway_pid_home", lambda pid, h=read_home: str(h))
        assert _respawn_is_ready(monkeypatch, launched_unmapped[0], respawn)


def test_windows_update_relaunch_keeps_a_worker_a_worker_while_another_host_is_live(sticky_named_profile, monkeypatch):
    """A selector-less worker gateway paused while a DIFFERENT live host publishes its record is
    classified by its own identity: it comes back as the worker, never as the host."""
    from hermes_cli import update_cmd_windows

    worker_home = sticky_named_profile / "profiles" / "worker"
    _HostRecord(monkeypatch, ("default", "other"), pid=_OLD_PID + 100)  # the live host is another process
    _windows_pause_fixture(monkeypatch, worker_home)

    token = update_cmd_windows._pause_windows_gateways_for_update()
    assert token["unmapped"][0]["host"] is False
    envs: list[dict] = []
    spawned = _capture_spawns(monkeypatch, envs)
    update_cmd_windows._relaunch_paused_gateways({}, token["unmapped"])

    assert "--profile" not in spawned[0]
    home = _respawned_home(monkeypatch, sticky_named_profile, spawned[0], envs[0].get("HERMES_HOME"))
    assert home == worker_home.resolve()


@pytest.mark.parametrize("recorded", [{}, {"home": "worker"}], ids=["pre-home", "home-no-host"])
def test_readiness_never_takes_an_unrelated_default_gateway_for_a_legacy_entry(sticky_named_profile, monkeypatch, recorded):
    """A pause entry that settled no host verdict (pre-home; or one whose home discovery read through the
    sticky profile, as Windows reads every root gateway) establishes no host identity, so the pinned
    ``--profile default`` form is not its replacement: an unrelated default gateway must not retire it."""
    worker_home = str(sticky_named_profile / "profiles" / "worker")
    legacy = {"pid": _OLD_PID, "argv": list(_HOST_ARGV), "ct": None, **{k: worker_home for k in recorded}}
    unrelated = [_HOST_ARGV[0], "-m", "hermes_cli.main", "--profile", "default", "gateway", "run", "--replace"]
    monkeypatch.setattr("hermes_cli.update_fleet_scope.gateway_pid_home", lambda pid: worker_home)

    assert not _respawn_is_ready(monkeypatch, legacy, unrelated)
    assert _respawn_is_ready(monkeypatch, legacy, list(_HOST_ARGV))  # its own replay still retires it


def test_an_older_pause_record_settles_its_host_once_for_relaunch_and_readiness(sticky_named_profile, monkeypatch):
    """A pause record from before the verdict existed (home on the root, no ``host``): the relaunch settles
    it as the host and pins the replay, and readiness accepts exactly that pinned replacement."""
    from hermes_cli import update_cmd_windows

    older = {"pid": _OLD_PID, "argv": list(_HOST_ARGV), "home": str(sticky_named_profile), "ct": None}
    spawned = _capture_spawns(monkeypatch)
    _launched, launched_unmapped = update_cmd_windows._relaunch_paused_gateways({}, [older])
    respawn = spawned[0][spawned[0].index(str(_OLD_PID)) + 1:]

    assert "--profile" in respawn
    monkeypatch.setattr("hermes_cli.update_fleet_scope.gateway_pid_home", lambda pid: str(sticky_named_profile))
    assert _respawn_is_ready(monkeypatch, launched_unmapped[0], respawn)


def test_a_pre_home_host_replay_is_confirmed_only_on_the_root(sticky_named_profile, monkeypatch):
    """A pre-home record settled as the host (updater on the root) is replayed pinned; readiness takes a
    pinned gateway on the root as its replacement, never one on another home."""
    from hermes_cli import update_cmd_windows

    monkeypatch.setenv("HERMES_HOME", str(sticky_named_profile))
    pre_home = {"pid": _OLD_PID, "argv": list(_HOST_ARGV), "ct": None}
    spawned = _capture_spawns(monkeypatch)
    _launched, launched_unmapped = update_cmd_windows._relaunch_paused_gateways({}, [pre_home])
    respawn = spawned[0][spawned[0].index(str(_OLD_PID)) + 1:]

    assert "--profile" in respawn
    elsewhere = str(sticky_named_profile.parent / "other-install")
    monkeypatch.setattr("hermes_cli.update_fleet_scope.gateway_pid_home", lambda pid: elsewhere)
    assert not _respawn_is_ready(monkeypatch, launched_unmapped[0], respawn)
    monkeypatch.setattr("hermes_cli.update_fleet_scope.gateway_pid_home", lambda pid: str(sticky_named_profile))
    assert _respawn_is_ready(monkeypatch, launched_unmapped[0], respawn)


def test_worker_restart_helper_restarts_the_worker_while_another_host_is_live(sticky_named_profile, monkeypatch):
    """``/restart`` on a standalone worker gateway: another process's live host record is not this
    gateway's identity, so the helper keeps the worker's home and carries no host profile pin."""
    from gateway.run_shutdown import GatewayShutdownMixin
    from terminal_backends.local_env_policy import GATEWAY_PROFILE_PIN_ENV

    worker_home = sticky_named_profile / "profiles" / "worker"
    _HostRecord(monkeypatch, ("default", "other"), pid=os.getpid() + 100)
    monkeypatch.setattr("gateway.config.load_gateway_config",
                        lambda: type("Cfg", (), {"multiplex_profiles": False})())
    helper_env = GatewayShutdownMixin._restart_watcher_env()

    assert GATEWAY_PROFILE_PIN_ENV not in helper_env
    assert Path(helper_env["HERMES_HOME"]).resolve() == worker_home.resolve()


def test_host_restart_helper_restarts_the_host(sticky_named_profile, monkeypatch):
    """``/restart`` on the host: its detached helper runs a selector-less ``gateway restart`` on the root."""
    from gateway.run_shutdown import GatewayShutdownMixin

    monkeypatch.setenv("HERMES_HOME", str(sticky_named_profile))  # the host gateway runs on the root
    helper_env = GatewayShutdownMixin._restart_watcher_env()
    for key in list(os.environ):
        if key not in helper_env:
            monkeypatch.delenv(key)
    for key, value in helper_env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(sys, "argv", ["hermes", "gateway", "restart"])
    from hermes_cli.main import _apply_profile_override

    _apply_profile_override()
    assert Path(os.environ["HERMES_HOME"]).resolve() == sticky_named_profile.resolve()
