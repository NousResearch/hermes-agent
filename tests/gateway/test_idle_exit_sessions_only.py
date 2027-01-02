"""``gateway run --sessions-only``: the dashboard relay's on-demand gateway wakes no bot and no cron.

A user who only runs a standalone ``hermes dashboard``/``hermes serve`` (no gateway service) has the
relay start ``gateway run --idle-exit`` for its chats. That daemon must still own sessions (control
socket, local API, manual Run now) but must not connect messaging platforms or start the cron ticker.
A full gateway the user starts later (Desktop, ``hermes webapp``, ``hermes gateway run``) replaces it.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway import run_sessions_only
from hermes_cli import gateway_runtime as runtime
from hermes_cli import gateway_runtime_replace as replace
from hermes_cli.gateway_runtime import GatewayDiscovery, GatewayEndpoint


@pytest.fixture(autouse=True)
def _reset_mode():
    run_sessions_only.reset_sessions_only()
    yield
    run_sessions_only.reset_sessions_only()


def _ready(home: Path, *, sessions_only: bool = False) -> GatewayDiscovery:
    return GatewayDiscovery("ready", GatewayEndpoint(
        profile_id=str(home), instance_id="i", authority_epoch=1, runtime_protocol=1,
        api_origin="http://127.0.0.1:1", supervisor="none",
        capabilities=frozenset({"session-authority-v1"}), sessions_only=sessions_only))


# ── the gateway side: no adapters, no cron ticker, sessions still served ─────────────────────


def _runner(**extra):
    platform = SimpleNamespace(enabled=True)
    return SimpleNamespace(config=SimpleNamespace(platforms={"telegram": platform}), **extra)


def test_sessions_only_runner_builds_no_primary_messaging_adapter():
    from gateway.run import GatewayRunner

    def _never(*_a, **_k):
        raise AssertionError("a sessions-only gateway must not build a messaging adapter")

    runner = _runner(_prepare_primary_adapter=_never, _primary_build_print=_never)
    run_sessions_only.enable_sessions_only(runner)
    result = asyncio.run(GatewayRunner._start_prefilter_platforms(runner))
    assert result == (False, 0, [], [])


def test_sessions_only_runner_builds_no_secondary_profile_adapter(tmp_path):
    from gateway.run import GatewayRunner
    runner = _runner()
    run_sessions_only.enable_sessions_only(runner)
    built = asyncio.run(GatewayRunner._prepare_one_profile_platform(
        runner, "work", tmp_path, SimpleNamespace(value="telegram"), SimpleNamespace(enabled=True), True, {}))
    assert built is None


def test_sessions_only_runner_refuses_a_platform_reconcile():
    from gateway.run import GatewayRunner
    runner = _runner(_running=True)
    run_sessions_only.enable_sessions_only(runner)
    receipt = asyncio.run(GatewayRunner._reconcile_platforms(runner, None, reason="control-socket"))
    assert receipt["applied"] is False
    assert receipt["error"] == run_sessions_only.SESSIONS_ONLY_RECONCILE_ERROR


class _Ticker:
    built: list = []

    def __init__(self, *a, **k):
        _Ticker.built.append(k)

    def start(self):
        return None

    def restart_if_dead(self):
        return None

    def is_alive(self):
        return False


def _start_cron(monkeypatch, tmp_path, *, sessions_only: bool):
    from cron import scheduler_thread
    from gateway import run as gateway_run
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _Ticker.built = []
    housekeeping = []
    monkeypatch.setattr(scheduler_thread, "SupervisedTickerThread", _Ticker)
    monkeypatch.setattr(gateway_run, "_start_gateway_housekeeping",
                        lambda *_a, **kw: housekeeping.append(kw))
    monkeypatch.setattr(gateway_run, "_cron_tick_profile_homes", lambda config: [])
    runner = types.SimpleNamespace(
        config=types.SimpleNamespace(multiplex_profiles=False), adapters={}, _profile_adapters=None,
        _primary_profile_name="default", _draining=False, _external_drain_active=False)
    if sessions_only:
        run_sessions_only.enable_sessions_only(runner)

    async def _go():
        return gateway_run._start_gateway_start_cron_and_housekeeping(runner)

    cron_stop, provider, thread, house = asyncio.run(_go())
    cron_stop.set()
    house.join(timeout=5)
    return runner, provider, thread, housekeeping


def test_sessions_only_starts_no_cron_ticker_but_keeps_run_now(monkeypatch, tmp_path):
    runner, provider, thread, housekeeping = _start_cron(monkeypatch, tmp_path, sessions_only=True)
    assert _Ticker.built == []  # no scheduled ticks, no ticker respawn
    assert thread is None
    # Manual Run now (``cron-run-now``) admits through the provider the bootstrap published.
    assert runner._cron_provider is provider and provider is not None
    # Housekeeping still runs, with no misfire catch-up and no ticker supervisor.
    assert housekeeping and housekeeping[0]["cron_provider"] is None and housekeeping[0]["cron_thread"] is None


def test_full_gateway_still_starts_its_cron_ticker(monkeypatch, tmp_path):
    _, provider, thread, housekeeping = _start_cron(monkeypatch, tmp_path, sessions_only=False)
    assert len(_Ticker.built) == 1 and thread is not None
    assert housekeeping[0]["cron_provider"] is provider and housekeeping[0]["cron_thread"] is thread


def test_identify_and_status_carry_sessions_only_only_when_set():
    from gateway.control_socket import build_identify_payload, build_status_payload
    assert "sessions_only" not in build_identify_payload()
    assert "sessions_only" not in build_status_payload()
    run_sessions_only.enable_sessions_only(SimpleNamespace())
    assert build_identify_payload()["sessions_only"] is True
    assert build_status_payload()["sessions_only"] is True


def test_start_gateway_forwards_sessions_only_to_the_bootstrap(monkeypatch):
    from gateway import run as gateway_run, run_bootstrap
    seen = {}

    async def bootstrap(config, replace, verbosity, force, idle_exit, sessions_only=False):
        seen.update(idle_exit=idle_exit, sessions_only=sessions_only)
        return True

    monkeypatch.setattr(run_bootstrap, "start_gateway", bootstrap)
    assert asyncio.run(gateway_run.start_gateway(idle_exit=True, sessions_only=True)) is True
    assert seen == {"idle_exit": True, "sessions_only": True}


def test_cli_run_accepts_the_hidden_flag_and_passes_it(monkeypatch):
    from hermes_cli import gateway as gateway_cli
    calls = []
    monkeypatch.setattr(gateway_cli, "_maybe_redirect_run_to_s6_supervision", lambda args: False)
    monkeypatch.setattr(gateway_cli, "run_gateway", lambda *a, **k: calls.append(k))
    gateway_cli._cmd_run(SimpleNamespace(idle_exit=True, sessions_only=True, quiet=True))
    assert calls[0]["sessions_only"] is True and calls[0]["idle_exit"] is True


# ── runtime metadata readers ─────────────────────────────────────────────────────────────────


def _identify(home: Path, **extra) -> dict:
    return {"runtime_protocol": 1, "served_profiles": [{"home": str(home), "profile_id": str(home)}],
            "state": "ready", "capabilities": ["session-authority-v1"], "authority_epoch": 1,
            "instance_id": "i", "api_origin": "http://127.0.0.1:9", "supervisor": "none", **extra}


def test_endpoint_reads_sessions_only_and_defaults_it_off(tmp_path):
    assert runtime._endpoint(_identify(tmp_path), tmp_path).endpoint.sessions_only is False
    assert runtime._endpoint(_identify(tmp_path, sessions_only=True), tmp_path).endpoint.sessions_only is True
    # Only a real ``true`` counts: junk from an odd peer never reads as sessions-only.
    assert runtime._endpoint(_identify(tmp_path, sessions_only="yes"), tmp_path).endpoint.sessions_only is False


# ── the client side: relay start, attach unchanged, full-gateway upgrade ─────────────────────


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = (tmp_path / ".hermes").resolve()
    home.mkdir()
    monkeypatch.setattr(runtime, "_update_fenced", lambda homes: False)
    monkeypatch.setattr(runtime, "run_elsewhere_verdict", lambda h: None)
    from hermes_cli import gateway_runtime_service as service
    monkeypatch.setattr(service, "refresh_ready_owner_launcher", lambda h, observed: None)
    monkeypatch.setattr(runtime, "_owner_has_live_work", lambda control_home: False)
    return home


def _script(monkeypatch, verdicts):
    def discover(h, timeout=2.0):
        return verdicts.pop(0) if len(verdicts) > 1 else verdicts[0]
    monkeypatch.setattr(runtime, "discover_gateway_endpoint", discover)


def _spawns(monkeypatch):
    from hermes_cli import gateway_runtime_service as service, gateway_runtime_start as start
    spawned = []
    monkeypatch.setattr(service, "discover_existing_gateway_service", lambda h, deadline: None)
    monkeypatch.setattr(start, "spawn_unmanaged_gateway",
                        lambda h, deadline, **k: spawned.append(k) or SimpleNamespace(poll=lambda: None, pid=1))
    monkeypatch.setattr(start, "stdio_log_size", lambda h: 0)
    return spawned


def _no_replace(monkeypatch):
    def _never(h, *, deadline):
        raise AssertionError("a running gateway must not be replaced here")
    monkeypatch.setattr(replace, "replace_incompatible_owner", _never)


def test_relay_ensures_with_sessions_only(monkeypatch, tmp_path):
    from hermes_cli import web_server_session_relay as relay_mod
    calls = []
    monkeypatch.setattr(relay_mod, "attach_only_reason", lambda home=None: None)
    monkeypatch.setattr(runtime, "run_elsewhere_verdict", lambda home: None)
    monkeypatch.setattr(runtime, "ensure_gateway_runtime",
                        lambda home, **k: calls.append(k) or _ready(tmp_path))
    assert relay_mod._resolve_gateway(tmp_path).state == "ready"
    assert calls[0]["idle_exit"] is True and calls[0]["sessions_only"] is True


def test_relay_start_spawns_a_sessions_only_idle_gateway(home, monkeypatch):
    _script(monkeypatch, [GatewayDiscovery("absent"), GatewayDiscovery("absent"), _ready(home, sessions_only=True)])
    spawned = _spawns(monkeypatch)
    result = runtime.ensure_gateway_runtime(home, timeout=5, idle_exit=True, sessions_only=True)
    assert result.state == "ready"
    assert spawned == [{"idle_exit": True, "sessions_only": True}]


def test_relay_attaches_unchanged_to_a_running_full_gateway(home, monkeypatch):
    _script(monkeypatch, [_ready(home)])
    spawned = _spawns(monkeypatch)
    _no_replace(monkeypatch)
    result = runtime.ensure_gateway_runtime(home, timeout=5, idle_exit=True, sessions_only=True)
    assert result.state == "ready" and result.endpoint.sessions_only is False
    assert spawned == []


def test_an_idle_exit_client_attaches_to_a_sessions_only_gateway(home, monkeypatch):
    # The TUI / chat client: its sessions are served; it never stops the dashboard's gateway.
    _script(monkeypatch, [_ready(home, sessions_only=True)])
    spawned = _spawns(monkeypatch)
    _no_replace(monkeypatch)
    result = runtime.ensure_gateway_runtime(home, timeout=5, idle_exit=True)
    assert result.state == "ready" and result.endpoint.sessions_only is True and spawned == []


def test_a_full_gateway_caller_replaces_a_sessions_only_gateway(home, monkeypatch):
    _script(monkeypatch, [_ready(home, sessions_only=True), GatewayDiscovery("absent"),
                          GatewayDiscovery("absent"), _ready(home)])
    spawned = _spawns(monkeypatch)
    stopped = []
    monkeypatch.setattr(replace, "replace_incompatible_owner", lambda h, *, deadline: stopped.append(h) or None)
    result = runtime.ensure_gateway_runtime(home, timeout=5, idle_exit=False)
    assert stopped == [home]
    assert result.state == "ready" and result.endpoint.sessions_only is False
    assert spawned == [{"idle_exit": False}]  # the full gateway: no --idle-exit, no --sessions-only


def test_a_full_gateway_caller_starts_the_installed_service_after_the_upgrade(home, monkeypatch):
    from hermes_cli import gateway_runtime_service as service
    _script(monkeypatch, [_ready(home, sessions_only=True), GatewayDiscovery("absent"),
                          GatewayDiscovery("absent"), _ready(home)])
    spawned = _spawns(monkeypatch)
    started = []
    unit = service.ExistingService("systemd", ("true",))
    monkeypatch.setattr(service, "discover_existing_gateway_service", lambda h, deadline: unit)
    monkeypatch.setattr(service, "start_existing_gateway_service", lambda s, deadline: started.append(s))
    monkeypatch.setattr(replace, "replace_incompatible_owner", lambda h, *, deadline: None)
    assert runtime.ensure_gateway_runtime(home, timeout=5).state == "ready"
    assert started == [unit] and spawned == []


def test_a_refused_upgrade_attaches_to_the_sessions_only_gateway(home, monkeypatch):
    _script(monkeypatch, [_ready(home, sessions_only=True)])
    spawned = _spawns(monkeypatch)
    stops = []
    monkeypatch.setattr(replace, "replace_incompatible_owner",
                        lambda h, *, deadline: stops.append(h) or "owner_did_not_exit")
    result = runtime.ensure_gateway_runtime(home, timeout=5)
    assert result.state == "ready" and result.endpoint.sessions_only is True
    assert stops == [home] and spawned == []  # tried once, never a stop loop or a second owner


def test_unmanaged_run_flags_carry_sessions_only_only_on_an_idle_exit_start():
    from hermes_cli.gateway_runtime_start import unmanaged_run_flags
    assert unmanaged_run_flags(idle_exit=True, sessions_only=True) == ["--quiet", "--idle-exit", "--sessions-only"]
    assert unmanaged_run_flags(idle_exit=True) == ["--quiet", "--idle-exit"]
    assert unmanaged_run_flags(idle_exit=False, sessions_only=True) == ["--quiet"]
    assert unmanaged_run_flags(idle_exit=False, force=True) == ["--quiet", "--force"]


def test_a_hand_run_full_gateway_replaces_a_sessions_only_one(monkeypatch):
    from gateway import status
    monkeypatch.setattr(status, "get_running_pid", lambda *a, **k: 4242)
    monkeypatch.setattr(status, "_read_pid_record", lambda *a, **k: {
        "pid": 4242, "argv": ["hermes", "gateway", "run", "--quiet", "--idle-exit", "--sessions-only"]})
    assert run_sessions_only.running_gateway_is_sessions_only() is True
    monkeypatch.setattr(status, "_read_pid_record", lambda *a, **k: {
        "pid": 4242, "argv": ["hermes", "gateway", "run", "--replace"]})
    assert run_sessions_only.running_gateway_is_sessions_only() is False


def test_update_restart_keeps_a_sessions_only_gateway_sessions_only():
    from hermes_cli import gateway as gateway_cli
    args = gateway_cli._gateway_run_args_for_profile("default", idle_exit=True, sessions_only=True)
    assert "--sessions-only" in args and "--idle-exit" in args
    assert "--sessions-only" not in gateway_cli._gateway_run_args_for_profile("default", idle_exit=True)
    assert "--sessions-only" not in gateway_cli._gateway_run_args_for_profile("default", sessions_only=True)


# ── idle exit: a sessions-only gateway is not held by duties it never runs ─────────────────────


def _idle_runner(home: Path):
    from gateway.config import Platform, PlatformConfig
    (home / "cron").mkdir(parents=True, exist_ok=True)
    (home / "cron" / "jobs.json").write_text(json.dumps({"jobs": [{
        "id": "job-1", "name": "daily", "prompt": "ping", "state": "active", "enabled": True,
        "schedule": {"kind": "interval", "minutes": 60, "display": "every 1h"}, "schedule_display": "every 1h",
        "next_run_at": "2099-01-01T00:00:00+00:00"}]}), encoding="utf-8")
    # The last client left an hour ago on the current clock: a literal 0.0 reads as recent activity
    # on a host whose monotonic clock is younger than the window (a freshly booted CI VM).
    return SimpleNamespace(
        _running=True, _draining=False, _idle_exit_clients=0, _idle_exit_last_activity=time.monotonic() - 3600.0,
        _active_work_count=lambda: 0, _scale_to_zero_has_live_background_work=lambda: False,
        adapters={}, _profile_adapters={}, _failed_platforms={}, _profile_failed_platforms={},
        config=SimpleNamespace(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True)}, multiplex_profiles=False),
        session_authorities=None, session_ticket_store=None)


@pytest.fixture
def idle_probe(tmp_path, monkeypatch):
    from cron import scheduler
    from gateway import run_idle_exit
    monkeypatch.setattr(run_idle_exit, "_served_homes", lambda r: [tmp_path])
    monkeypatch.setattr(run_idle_exit, "_ledger_busy", lambda r: None)
    monkeypatch.setattr(run_idle_exit, "_kanban_busy", lambda: None)
    monkeypatch.setattr(run_idle_exit, "_store_gates_busy", lambda homes: None)
    running: set = set()
    monkeypatch.setattr(scheduler, "get_running_job_ids", lambda: set(running))
    return run_idle_exit, _idle_runner(tmp_path), running


def test_sessions_only_gateway_idle_exits_despite_configured_bots_and_scheduled_jobs(idle_probe):
    run_idle_exit, runner, running = idle_probe
    run_sessions_only.enable_sessions_only(runner)
    assert run_idle_exit.busy_reason(runner, window=60.0) is None
    assert run_idle_exit.busy_reason(runner, window=60.0, count_clients=False) is None
    # A manual Run now in flight still holds it until the job finishes.
    running.add("job-1")
    assert run_idle_exit.busy_reason(runner, window=60.0) == "cron job running"


def test_full_idle_exit_gateway_is_still_held_by_configured_bots_and_scheduled_jobs(idle_probe):
    run_idle_exit, runner, _running = idle_probe
    assert run_idle_exit.busy_reason(runner, window=60.0) == "messaging ['telegram']"
    runner.config.platforms = {}
    assert str(run_idle_exit.busy_reason(runner, window=60.0)).startswith("cron jobs scheduled in")


def test_sessions_only_boot_skips_platform_plugin_recovery(monkeypatch):
    from gateway import run_platform_reconcile as reconcile

    def _never():
        raise AssertionError("a sessions-only boot must not install platform plugins")

    monkeypatch.setattr(reconcile, "_recover_beside_start", _never)
    assert asyncio.run(reconcile.recover_plugins_for_start(skip=True)) == (False, None)


# ── a full start replaces the dashboard's sessions-only gateway ──────────────────────────────


def test_retire_stops_only_a_sessions_only_owner(tmp_path, monkeypatch):
    from gateway import status
    monkeypatch.setattr(runtime, "_owner_has_live_work", lambda control_home: False)
    stopped = []
    monkeypatch.setattr(replace, "replace_incompatible_owner", lambda h, *, deadline: stopped.append(h) or None)
    monkeypatch.setattr(status, "get_running_pid", lambda *a, **k: 4242)
    monkeypatch.setattr(status, "_read_pid_record", lambda *a, **k: {
        "pid": 4242, "argv": ["hermes", "gateway", "run", "--replace"]})
    assert replace.retire_sessions_only_owner(tmp_path) is False and stopped == []
    monkeypatch.setattr(status, "_read_pid_record", lambda *a, **k: {
        "pid": 4242, "argv": ["hermes", "gateway", "run", "--idle-exit", "--sessions-only"]})
    assert replace.retire_sessions_only_owner(tmp_path) is True and stopped == [tmp_path]
    monkeypatch.setattr(replace, "replace_incompatible_owner", lambda h, *, deadline: "owner_did_not_exit")
    assert replace.retire_sessions_only_owner(tmp_path) is False


def _sessions_only_owner(monkeypatch, *, busy: bool):
    from gateway import status
    monkeypatch.setattr(status, "get_running_pid", lambda *a, **k: 4242)
    monkeypatch.setattr(status, "_read_pid_record", lambda *a, **k: {
        "pid": 4242, "argv": ["hermes", "gateway", "run", "--idle-exit", "--sessions-only"]})
    monkeypatch.setattr(runtime, "_owner_has_live_work", lambda control_home: busy)


def test_a_full_start_leaves_a_busy_sessions_only_gateway_running(tmp_path, monkeypatch, capsys):
    _sessions_only_owner(monkeypatch, busy=True)
    _no_replace(monkeypatch)  # a dashboard turn or a manual Run now is never cut off
    assert replace.retire_sessions_only_owner(tmp_path) is False
    assert "live work" in capsys.readouterr().out


@pytest.mark.parametrize("busy, takeover", [(False, True), (True, False)])
def test_gateway_run_takes_over_only_an_idle_sessions_only_gateway(monkeypatch, busy, takeover):
    from hermes_cli import gateway as gateway_cli
    _sessions_only_owner(monkeypatch, busy=busy)
    seen = {}

    class _Attached(Exception):
        pass

    def _attach(force=False, replace=False):
        seen["replace"] = replace
        raise _Attached

    monkeypatch.setattr(gateway_cli, "_guard_official_docker_root_gateway", lambda: None)
    monkeypatch.setattr(gateway_cli, "_attach_to_host_gateway_or_guard", _attach)
    with pytest.raises(_Attached):
        gateway_cli.run_gateway()
    assert seen["replace"] is takeover


@pytest.fixture
def windows_start(monkeypatch):
    from hermes_cli import gateway_windows as win
    spawned = []
    monkeypatch.setattr(win, "_assert_windows", lambda: None)
    monkeypatch.setattr(win, "_print_start_attestation_warning", lambda: None)
    monkeypatch.setattr(win, "_gateway_pids", lambda: [4242])
    monkeypatch.setattr(win, "is_task_registered", lambda: False)
    monkeypatch.setattr(win, "is_startup_entry_installed", lambda: False)
    monkeypatch.setenv("HERMES_GATEWAY_INSTALL_START_ON_LOGIN", "0")
    monkeypatch.setattr(win, "_spawn_detached", lambda *a, **k: spawned.append(a) or 9999)
    monkeypatch.setattr(win, "_report_gateway_start", lambda via: None)
    return win, spawned


@pytest.mark.parametrize("entry", ["start", "_start_or_report_running"])
def test_windows_start_replaces_a_sessions_only_gateway(windows_start, monkeypatch, capsys, entry):
    win, spawned = windows_start
    retired = []
    monkeypatch.setattr(replace, "retire_sessions_only_owner", lambda *a, **k: retired.append(a) or True)
    getattr(win, entry)()
    assert retired and len(spawned) == 1
    assert "already running" not in capsys.readouterr().out


@pytest.mark.parametrize("entry", ["start", "_start_or_report_running"])
def test_windows_start_still_reports_a_running_full_gateway(windows_start, monkeypatch, capsys, entry):
    win, spawned = windows_start
    monkeypatch.setattr(replace, "retire_sessions_only_owner", lambda *a, **k: False)
    getattr(win, entry)()
    assert spawned == [] and "Gateway already running (PID: 4242)" in capsys.readouterr().out


def test_a_full_gateway_caller_never_stops_a_sessions_only_gateway_with_live_work(home, monkeypatch):
    _script(monkeypatch, [_ready(home, sessions_only=True)])
    spawned = _spawns(monkeypatch)
    _no_replace(monkeypatch)
    asked = []
    monkeypatch.setattr(runtime, "_owner_has_live_work", lambda control_home: asked.append(control_home) or True)
    result = runtime.ensure_gateway_runtime(home, timeout=5)
    assert asked == [home]
    assert result.state == "ready" and result.endpoint.sessions_only is True and spawned == []


@pytest.mark.parametrize("answer, busy", [
    (None, True),  # no answer: unknown, never stopped
    ({"active_agents": 1, "active_work": [{"kind": "chat"}]}, True),
    ({"active_agents": 0, "active_work": [{"kind": "cron", "job_id": "j"}]}, True),
    ({"active_agents": 0, "active_work": []}, False),
])
def test_live_work_reads_the_active_work_answer(monkeypatch, tmp_path, answer, busy):
    from hermes_cli import gateway_lifecycle_guards as guards
    monkeypatch.setattr(guards, "live_work", lambda h, profile=None: answer)
    assert runtime._owner_has_live_work(tmp_path) is busy


def test_windows_install_without_start_now_only_reports(windows_start, monkeypatch, capsys):
    win, spawned = windows_start
    retired = []
    monkeypatch.setattr(replace, "retire_sessions_only_owner", lambda *a, **k: retired.append(a) or True)
    win._start_or_report_running([4242], start_now=False)
    assert retired == [] and spawned == []
    assert "Gateway already running (PID: 4242)" in capsys.readouterr().out


def _start_all(monkeypatch, *, sessions_only: bool, service):
    from gateway.host_attach import HostGateway
    from hermes_cli import gateway as gateway_cli, gateway_profile_lifecycle as lifecycle
    from hermes_cli import gateway_runtime_service as runtime_service
    owner = HostGateway(pid=4242, home=Path("/nonexistent-host-home"), profiles=("default",))
    monkeypatch.setattr(lifecycle, "profile_lifecycle", lambda verb, args: False)
    monkeypatch.setattr(lifecycle, "_direct_spawn_host", lambda: False)  # a service-only host
    monkeypatch.setattr(gateway_cli, "_host_multiplexer_for_all_verb", lambda: owner)
    monkeypatch.setattr(gateway_cli, "_print_unfolded_gateway_note", lambda o: None)
    monkeypatch.setattr(run_sessions_only, "running_gateway_is_sessions_only", lambda home, pid: sessions_only)
    monkeypatch.setattr(runtime_service, "discover_existing_gateway_service", lambda h, deadline: service)

    def _never(*_a, **_k):
        raise AssertionError("the predicate must never stop the running gateway")

    monkeypatch.setattr(replace, "replace_incompatible_owner", _never)
    monkeypatch.setattr(gateway_cli, "kill_gateway_processes", _never)

    class _Proceeded(Exception):
        pass

    def _scope(o):
        raise _Proceeded

    monkeypatch.setattr(lifecycle, "host_scope_for_all_verb", _scope)
    try:
        gateway_cli._cmd_start(SimpleNamespace(all=True, force=False, system=False))
    except _Proceeded:
        return True
    return False


def test_start_all_proceeds_to_the_installed_service_over_a_sessions_only_host(monkeypatch, capsys):
    assert _start_all(monkeypatch, sessions_only=True, service="unit") is True
    assert "nothing to start" not in capsys.readouterr().out


def test_start_all_leaves_a_sessions_only_host_running_when_no_service_is_installed(monkeypatch, capsys):
    assert _start_all(monkeypatch, sessions_only=True, service=None) is False
    out = capsys.readouterr().out
    assert "no gateway service is installed" in out and "hermes gateway install" in out


def test_start_all_leaves_a_running_full_host_gateway(monkeypatch, capsys):
    assert _start_all(monkeypatch, sessions_only=False, service="unit") is False
    assert "nothing to start" in capsys.readouterr().out


def test_start_all_ends_only_the_sessions_only_host_gateway(monkeypatch):
    from hermes_cli import gateway as gateway_cli, gateway_profile_lifecycle as lifecycle
    assert _start_all(monkeypatch, sessions_only=True, service="unit") is True  # its stubs stay in place
    retired, started = [], []
    monkeypatch.setattr(lifecycle, "host_scope_for_all_verb", lambda o: contextlib.nullcontext())
    monkeypatch.setattr(replace, "retire_sessions_only_owner", lambda h, pid: retired.append((h, pid)) or True)
    monkeypatch.setattr(gateway_cli, "_service_mgmt_blocked", lambda: False)
    monkeypatch.setattr(gateway_cli, "_service_backend", lambda: "systemd")
    monkeypatch.setattr(gateway_cli, "_service_call", lambda backend, verb, system: started.append(verb))
    gateway_cli._cmd_start(SimpleNamespace(all=True, force=False, system=False))
    # Standalone profile gateways keep running: kill_gateway_processes (stubbed to fail) is never reached.
    assert retired == [(Path("/nonexistent-host-home"), 4242)] and started == ["start"]


@pytest.mark.parametrize("live_pid, started_host", [(None, True), (4242, False)])
def test_start_all_starts_the_host_once_the_sessions_only_gateway_is_gone(monkeypatch, live_pid, started_host):
    from gateway import status
    from hermes_cli import gateway as gateway_cli, gateway_profile_lifecycle as lifecycle
    assert _start_all(monkeypatch, sessions_only=True, service="unit") is True
    started = []
    monkeypatch.setattr(lifecycle, "host_scope_for_all_verb", lambda o: contextlib.nullcontext())
    monkeypatch.setattr(replace, "retire_sessions_only_owner", lambda h, pid: False)  # gone, or left running
    monkeypatch.setattr(status, "get_running_pid", lambda *a, **k: live_pid)  # None: it idle-exited meanwhile
    monkeypatch.setattr(gateway_cli, "_service_mgmt_blocked", lambda: False)
    monkeypatch.setattr(gateway_cli, "_service_backend", lambda: "systemd")
    monkeypatch.setattr(gateway_cli, "_service_call", lambda backend, verb, system: started.append(verb))
    gateway_cli._cmd_start(SimpleNamespace(all=True, force=False, system=False))
    assert (started == ["start"]) is started_host


# ── scheduled fires refused, manual Run now kept ─────────────────────────────────────────────


class _Provider:
    name = "chronos"

    def __init__(self):
        self.claims = []

    def verify_fire(self, token):
        return {"ok": True}

    def claim_fire(self, job_id, **kw):
        self.claims.append((job_id, kw))  # claimed by another scheduler: nothing to fire

    def fire_claimed(self, job, **kw):
        raise AssertionError("not reached: claim_fire returns None")

    def fire_due(self, job_id, **kw):
        raise AssertionError("split-fire provider")


def test_sessions_only_refuses_a_scheduled_cron_fire_but_admits_run_now(monkeypatch):
    import time
    from cron import scheduler_provider
    from gateway import cron_fire
    provider = _Provider()
    runner = SimpleNamespace(_cron_provider=provider)
    run_sessions_only.enable_sessions_only(runner)
    monkeypatch.setattr(cron_fire, "_wait_for_scheduler", lambda r, at: provider)
    monkeypatch.setattr(scheduler_provider, "provider_supports_split_fire", lambda p: True)
    monkeypatch.setattr(cron_fire, "_delivery_adapters", lambda r, profile: None)

    fire = cron_fire._admit(runner, None, {"job_id": "j", "token": "t"}, None, time.monotonic())
    assert fire["status"] == 409 and fire["body"]["error"] == run_sessions_only.SESSIONS_ONLY_FIRE_ERROR
    assert provider.claims == []  # never claimed, never fired

    run_now = cron_fire._run_now(runner, None, {"job_id": "j"}, None, time.monotonic())
    assert run_now["status"] == 200 and provider.claims and provider.claims[0][0] == "j"


# ── multiplexed secondaries: no platform plugin install ───────────────────────────────────────


@pytest.mark.parametrize("sessions_only, recovered", [(True, False), (False, True)])
def test_secondary_profile_load_skips_plugin_recovery_when_sessions_only(tmp_path, monkeypatch,
                                                                          sessions_only, recovered):
    from gateway import run as gateway_run, run_startup
    from gateway.run import GatewayRunner
    from hermes_cli import env_loader
    calls = []

    class _Stop(Exception):
        pass

    def _scope(*_a, **_k):
        raise _Stop

    monkeypatch.setattr(env_loader, "hydrate_profile_secret_sources", lambda home: None)
    monkeypatch.setattr(run_startup, "recover_left_core_in", lambda home, **k: calls.append(home) or None)
    monkeypatch.setattr(gateway_run, "_profile_runtime_scope", _scope)
    runner = SimpleNamespace()
    if sessions_only:
        run_sessions_only.enable_sessions_only(runner)
    with pytest.raises(_Stop):  # stopped at the profile scope, after the recovery decision
        asyncio.run(GatewayRunner._load_secondary_profile_config(runner, "work", tmp_path))
    assert bool(calls) is recovered


# ── cron liveness: a sessions-only gateway is not a scheduler ────────────────────────────────


def _live_owner(monkeypatch, *flags):
    from cron import jobs
    from gateway import status
    from hermes_cli import cron as cron_cli, profiles
    monkeypatch.setattr(status, "is_gateway_runtime_lock_active", lambda *a, **k: True)
    monkeypatch.setattr(status, "get_running_pid", lambda *a, **k: 4242)
    monkeypatch.setattr(status, "_read_pid_record", lambda *a, **k: {
        "pid": 4242, "argv": ["hermes", "gateway", "run", "--quiet", "--idle-exit", *flags]})
    monkeypatch.setattr(profiles, "_check_gateway_running", lambda home: True)
    monkeypatch.setattr(cron_cli, "_active_cron_provider_name", lambda: "builtin")
    monkeypatch.setattr(jobs, "get_ticker_heartbeat_age", lambda: None)  # nothing ticks this home


@pytest.mark.parametrize("flags, scheduler", [((), True), (("--sessions-only",), False)])
def test_a_sessions_only_gateway_is_not_a_cron_scheduler(tmp_path, monkeypatch, flags, scheduler):
    from hermes_cli import cron as cron_cli, web_server
    _live_owner(monkeypatch, *flags)
    # The cronjob tool and `hermes cron create|list` warn that a scheduled job will not fire...
    assert cron_cli._builtin_gateway_liveness() is scheduler
    # ...and Desktop's in-process ticker keeps ticking beside the dashboard's gateway.
    assert web_server._gateway_owns_cron("default", tmp_path) is scheduler


@pytest.mark.parametrize("flags, ticked", [((), False), (("--sessions-only",), True)])
def test_the_host_ticker_keeps_a_profile_whose_own_gateway_is_sessions_only(tmp_path, monkeypatch, flags, ticked):
    from gateway import run as gateway_run, status
    _live_owner(monkeypatch, *flags)
    monkeypatch.setattr(status, "resolve_gateway_liveness", lambda **k: SimpleNamespace(running=True, pid=4242))
    assert gateway_run._cron_profile_gate("work", tmp_path) is ticked


@pytest.mark.parametrize("flags, ticked", [((), False), (("--sessions-only",), True)])
@pytest.mark.parametrize("pid_file", [False, True])
def test_the_host_ticker_reads_the_owners_mode_from_the_record_that_proves_it_live(
        tmp_path, monkeypatch, flags, ticked, pid_file):
    """``get_running_pid`` proves a gateway from ``gateway.lock`` when its ``gateway.pid`` is gone. That
    record carries the argv too: a ``--sessions-only`` owner found this way still ticks no cron, so this
    process keeps ticking the home and its scheduled jobs keep an idle-exit gateway up."""
    import os
    from cron.jobs import create_job, use_cron_store
    from gateway import run as gateway_run, run_idle_exit, status
    owner = os.getppid()  # another live process: the home's own gateway
    record = {"pid": owner, "kind": "hermes-gateway", "hermes_home": str(tmp_path),
              "argv": ["hermes", "gateway", "run", "--quiet", *flags]}
    for name in ("gateway.lock", *(["gateway.pid"] if pid_file else [])):
        (tmp_path / name).write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(status, "is_gateway_runtime_lock_active", lambda *a, **k: True)  # the owner holds it
    monkeypatch.setattr(status, "_record_matches_live_gateway_pid", lambda *a, **k: True)  # and is a gateway
    assert status.get_running_pid(tmp_path / "gateway.pid", cleanup_stale=False) == owner
    assert gateway_run._cron_profile_gate("default", tmp_path) is ticked
    with use_cron_store(tmp_path):
        create_job("ping", "every 1h", name="j")
    monkeypatch.setattr(gateway_run, "_cron_tick_profile_homes", lambda config: [("default", tmp_path)])
    runner = SimpleNamespace(config=SimpleNamespace(multiplex_profiles=False), session_authorities=None)
    held = run_idle_exit._cron_busy(run_idle_exit._served_homes(runner))
    assert held == (f"cron jobs scheduled in {tmp_path}" if ticked else None)


def test_desktop_ticks_a_satellite_that_a_sessions_only_host_serves(tmp_path, monkeypatch):
    import hermes_constants
    from gateway import status
    from hermes_cli import profiles, web_server
    root, satellite = tmp_path, tmp_path / "profiles" / "work"
    monkeypatch.setattr(hermes_constants, "get_default_hermes_root", lambda **k: root)
    monkeypatch.setattr(profiles, "_check_gateway_running", lambda home: True)  # served: reads as running
    # The satellite has no gateway.pid of its own; the host's record names the flag.
    monkeypatch.setattr(status, "get_running_pid", lambda path, **k: 4242 if path.parent == root else None)
    monkeypatch.setattr(status, "_read_pid_record", lambda path: {
        "pid": 4242, "argv": ["hermes", "gateway", "run", "--sessions-only"]} if path.parent == root else None)
    assert web_server._gateway_owns_cron("work", satellite) is False


def test_a_stale_heartbeat_does_not_vouch_for_a_sessions_only_multiplexer(monkeypatch):
    from cron import jobs
    from hermes_cli import cron as cron_cli, gateway as gateway_cli
    _live_owner(monkeypatch, "--sessions-only")
    monkeypatch.setattr(jobs, "get_ticker_heartbeat_age", lambda: 5.0)  # a stopped full ticker's last stamp
    monkeypatch.setattr(jobs, "ticker_heartbeat_writer_alive", lambda: False)
    monkeypatch.setattr(gateway_cli, "named_profile_served_by_running_multiplexer", lambda *a, **k: True)
    assert cron_cli._builtin_gateway_liveness() is False
    monkeypatch.setattr(jobs, "ticker_heartbeat_writer_alive", lambda: True)  # Desktop's ticker beside it
    assert cron_cli._builtin_gateway_liveness() is True


def test_inside_a_sessions_only_gateway_no_profile_reads_as_scheduled(monkeypatch):
    from hermes_cli import cron as cron_cli
    _live_owner(monkeypatch)  # a served profile's turn: no record of its own names the flag
    run_sessions_only.enable_sessions_only(SimpleNamespace())
    assert cron_cli._builtin_gateway_liveness() is False
