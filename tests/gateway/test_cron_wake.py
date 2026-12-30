"""A multi-profile Chronos fallback needs a wake before the gateway can sleep."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import threading
import time
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from cron import scheduler_provider as sched
from gateway.cron_wake import CronWakeGuard
from plugins.cron_providers import chronos
from tests.gateway.test_scale_to_zero_watcher import _runner_with
from tests.plugins.test_chronos_cron import FakeClient
from tests.waiting import async_wait_until


def _write(home, *jobs):
    path = home / "cron" / "jobs.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"jobs": list(jobs)}), encoding="utf-8")
    return path


@pytest.fixture
def host(tmp_path, monkeypatch):
    runner, relay = _runner_with(monkeypatch, idle=True)
    root, other = tmp_path / "root", tmp_path / "other"
    homes = [("default", root), ("other", other)]
    monkeypatch.setattr("gateway.run._cron_tick_profile_homes", lambda config: list(homes))
    nas = FakeClient()
    provider = chronos.ChronosCronScheduler()
    monkeypatch.setattr(provider, "_client", nas)
    monkeypatch.setattr(chronos, "_cfg", lambda key: "https://agent.example")
    monkeypatch.setattr(sched, "resolve_cron_scheduler", lambda: provider)
    monkeypatch.setattr(sched, "cron_registry_profile_count", lambda ticked: len(ticked))
    runner._cron_provider = sched.effective_cron_scheduler(provider, ticked=homes)
    return SimpleNamespace(runner=runner, relay=relay, root=root, other=other, homes=homes, nas=nas,
                           provider=provider, guard=CronWakeGuard(), due=datetime.now(UTC) + timedelta(hours=3))


@pytest.mark.asyncio
async def test_wake_tracks_earliest_instant_across_stores_and_replaces_one_slot(host):
    early = host.due.astimezone(timezone(timedelta(hours=9)))
    late = host.due + timedelta(hours=1)
    _write(host.root, {"id": "same", "next_run_at": late.isoformat()})
    path = _write(host.other, {"id": "same", "next_run_at": early.isoformat()})
    before = path.read_bytes()
    assert await host.guard.allows_suspend(host.runner)
    assert await host.guard.allows_suspend(host.runner, recheck=True)
    assert path.read_bytes() == before
    first = host.nas.provisions[-1]
    fire = datetime.fromisoformat(first["fire_at"])
    assert fire == early - timedelta(seconds=60)
    assert first["job_id"] == sched.CronScheduler.TICKER_WAKE_ID
    assert first["agent_callback_url"] == "https://agent.example"
    _write(host.other, {"state": "paused", "enabled": True}, {"state": "completed"}, {"enabled": False})
    assert not await host.guard.allows_suspend(host.runner, recheck=True)
    assert await host.guard.allows_suspend(host.runner)
    second = host.nas.provisions[-1]
    assert second["job_id"] == first["job_id"]
    assert datetime.fromisoformat(second["fire_at"]) == late - timedelta(seconds=60)


@pytest.mark.asyncio
async def test_empty_store_cancels_known_alarm(host):
    _write(host.root, {"next_run_at": host.due.isoformat()})
    assert await host.guard.allows_suspend(host.runner)
    _write(host.root).write_text("{}", encoding="utf-8")
    assert await host.guard.allows_suspend(host.runner)
    assert host.nas.cancels == [sched.CronScheduler.TICKER_WAKE_ID]


@pytest.mark.asyncio
@pytest.mark.skipif(not hasattr(time, "tzset"), reason="requires a local timezone override")
async def test_legacy_wall_time_matches_due_scan(host, monkeypatch):
    # The runner uses UTC. Choose a different local wall clock without DST transitions.
    try:
        with monkeypatch.context() as patch:
            patch.setenv("TZ", "UTC-5")
            time.tzset()
            wall_time = host.due.astimezone().replace(tzinfo=None)
            _write(host.root, {"next_run_at": wall_time.isoformat()})
            assert await host.guard.allows_suspend(host.runner)
            assert datetime.fromisoformat(host.nas.provisions[-1]["fire_at"]) == host.due - timedelta(seconds=60)
    finally:
        time.tzset()


@pytest.mark.asyncio
@pytest.mark.parametrize("case,allow", [
    ("stale", True), ("live", False), ("catch-up", False), ("outage", False),
    ("dead-run", True), ("dead-fire", True), ("live-fire", False),
    ("expired-no-slot", True), ("completed", True), ("manual", False), ("unbooked", False),
])
async def test_one_shot_retained_after_dispatch(host, case, allow, monkeypatch):
    from cron import executions

    now = datetime.now(UTC)
    slot = (now - timedelta(days=3)).isoformat()
    job = {"id": "old", "schedule": {"kind": "once", "run_at": slot}, "next_run_at": slot}
    if case == "expired-no-slot":
        job["next_run_at"] = None
    elif case in {"completed", "manual"}:
        with sched._profile_cron_scope(host.other):
            run = executions.create_execution("old", source="scheduler", scheduled_instant=slot)
            executions.finish_execution(run["id"], success=True)
        if case == "manual":
            job["manual_run_at"] = slot
    elif case in {"dead-run", "dead-fire", "live-fire"}:
        # A local worker known to have exited releases even a recent claim.
        monkeypatch.setattr("gateway.status._pid_exists", lambda pid: case == "live-fire")
        field = "run_claim" if case == "dead-run" else "fire_claim"
        job[field] = {"at": now.isoformat(), "by": f"{socket.gethostname()}:12345"}
    elif case != "unbooked":
        claim: dict[str, object] = {"at": now.isoformat() if case == "live" else slot, "by": "worker"}
        if case == "outage":
            claim["outage"] = True
        job["run_claim"] = claim
        if case == "catch-up":
            job["catch_up"] = True
    path = _write(host.other, job)
    before = path.read_bytes()
    assert await host.guard.allows_suspend(host.runner) is allow
    assert path.read_bytes() == before
    if case == "unbooked":
        assert not (path.parent / "executions.db").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["owner", "wake-owner", "slow", "stopping", "draining", "busy"])
async def test_registration_confirmation_cannot_override_changed_conditions(host, monkeypatch, change):
    _write(host.other, {"next_run_at": host.due.isoformat()})

    def register(fire_at):
        if change == "wake-owner":
            host.runner._cron_provider.wake_provider = chronos.ChronosCronScheduler()
        elif change == "slow":
            alarm = datetime.fromisoformat(fire_at)
            monkeypatch.setattr("gateway.cron_wake.datetime", SimpleNamespace(now=lambda tz: alarm))
        else:
            field, value = {
                "owner": ("_cron_provider", sched.InProcessCronScheduler()),
                "stopping": ("_running", False),
                "draining": ("_draining", True),
                "busy": ("_scale_to_zero_is_idle", lambda: False),
            }[change]
            setattr(host.runner, field, value)
        return True

    monkeypatch.setattr(host.provider, "register_ticker_wake", register)
    assert not await host.guard.allows_suspend(host.runner)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["denied", "empty-ack"])
async def test_no_confirmed_alarm_keeps_gateway_awake(host, monkeypatch, failure):
    _write(host.other, {"next_run_at": host.due.isoformat()})

    clock = SimpleNamespace(monotonic=lambda: 0)
    monkeypatch.setattr("gateway.cron_wake.time", clock)
    attempts = []

    def reject(**kwargs):
        attempts.append(kwargs)
        raise chronos.NasCronClientError("denied", status=403, error_code="invalid_client")

    def empty(**kwargs):
        attempts.append(kwargs)
        return {"schedule_id": ""}

    reply = reject if failure == "denied" else empty
    monkeypatch.setattr(host.nas, "provision", reply)
    assert not await host.guard.allows_suspend(host.runner)
    assert not await host.guard.allows_suspend(host.runner)
    assert len(attempts) == 1
    assert not await host.guard.allows_suspend(host.runner, recheck=True)
    # Beyond the maximum backoff only transient failures can attempt NAS again.
    clock.monotonic = lambda: 600
    assert not await host.guard.allows_suspend(host.runner)
    assert len(attempts) == (1 if failure == "denied" else 2)
    _write(host.other)
    assert await host.guard.allows_suspend(host.runner)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [
    "unreadable", "missing-time", "near", "past", "unclaimed", "stale-interval", "stale-cron",
])
async def test_imminent_or_unknown_deadline_keeps_gateway_awake(host, failure, monkeypatch, caplog):
    when = datetime.now(UTC) + timedelta(seconds=20 if failure == "near" else -1)
    broken = {"id": "broken", "prompt": "private task text"}
    path = _write(host.other, broken if failure == "missing-time" else {"next_run_at": when.isoformat()})
    if failure == "unclaimed":
        from cron.occurrences import pending_slot_stamp

        _write(host.other, {"id": "a", "schedule": {"kind": "interval"}, "next_run_at": host.due.isoformat(),
                            "pending_slot": pending_slot_stamp(when.isoformat(), when)})
    if failure in {"stale-interval", "stale-cron"}:
        # The next tick repairs this error to now (interval) or the next minute (cron).
        schedule = ({"kind": "interval", "minutes": 10} if failure == "stale-interval"
                    else {"kind": "cron", "expr": "* * * * *"})
        _write(host.other, {"id": "retry", "schedule": schedule, "next_run_at": host.due.isoformat(),
                            "last_status": "error", "last_run_at": (when - timedelta(hours=2)).isoformat()})
    if failure == "unreadable":
        path.write_text("{", encoding="utf-8")
    if failure == "missing-time":
        clock = SimpleNamespace(monotonic=lambda: 0)
        monkeypatch.setattr("gateway.cron_wake.time", clock)
    assert not await host.guard.allows_suspend(host.runner)
    assert not host.nas.provisions
    if failure == "missing-time":
        # A long gap between idle attempts is not a continuous hold.
        stamp = 3600
        clock.monotonic = lambda: stamp
        assert not await host.guard.allows_suspend(host.runner)
        assert broken["id"] not in caplog.text
        for stamp in range(3630, 3960, 30):
            assert not await host.guard.allows_suspend(host.runner)
        warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
        assert sum("other" in msg and broken["id"] in msg for msg in warnings) == 1
        assert broken["prompt"] not in caplog.text


@pytest.mark.asyncio
async def test_external_owner_and_hot_add(host):
    host.runner._cron_provider = host.provider
    host.homes.pop()
    _write(host.root, {"next_run_at": host.due.isoformat()})
    assert await host.guard.allows_suspend(host.runner)
    assert not host.nas.provisions
    host.homes.append(("other", host.other))
    assert not await host.guard.allows_suspend(host.runner, recheck=True)
    assert not await host.guard.allows_suspend(host.runner)
    host.runner._cron_provider = sched.effective_cron_scheduler(host.provider, ticked=host.homes)
    assert await host.guard.allows_suspend(host.runner)
    assert host.nas.provisions[-1]["job_id"] == sched.CronScheduler.TICKER_WAKE_ID


@pytest.mark.asyncio
async def test_new_deadline_during_relay_ack_aborts_sleep_and_releases_hold(host, monkeypatch):
    runner = host.runner
    suspends = []

    async def edit_during_ack():
        _write(host.other, {"next_run_at": host.due.isoformat()})
        return True

    async def suspend():
        suspends.append(True)

    monkeypatch.setattr(host.relay, "go_dormant", edit_during_ack)
    monkeypatch.setattr(runner, "_scale_to_zero_self_suspend", suspend)
    watcher = asyncio.create_task(runner._scale_to_zero_watcher(interval=0.01))
    try:
        await async_wait_until(lambda: "release" in host.relay.redial or suspends, what="dormancy decision")
        assert not suspends
        assert host.relay.redial == ["hold", "release"]
        assert runner.states[-1] == "running"
    finally:
        runner._running = False
        await asyncio.wait_for(watcher, timeout=5)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["config", "service"])
async def test_repeated_registration_errors_warn_through_backoff(host, monkeypatch, caplog, failure):
    from hermes_cli.config_backend import ConfigBackendUnavailable

    def unavailable(*args, **kwargs):
        if failure == "config":
            raise ConfigBackendUnavailable("private error detail")
        raise chronos.NasCronClientError("private error detail", status=503)

    _write(host.other, {"next_run_at": host.due.isoformat()})
    if failure == "config":
        monkeypatch.setattr(chronos, "_cfg", unavailable)
    else:
        monkeypatch.setattr(host.nas, "provision", unavailable)
    monkeypatch.setattr("gateway.cron_wake.time", SimpleNamespace(monotonic=lambda: stamp))
    for stamp in range(0, 601, 30):
        assert not await host.guard.allows_suspend(host.runner)
    warnings = [r for r in caplog.records if r.name == "gateway.cron_wake" and r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert "private error detail" not in caplog.text


@pytest.mark.asyncio
async def test_empty_store_ends_registration_backoff(host, monkeypatch):
    monkeypatch.setattr("gateway.cron_wake.time", SimpleNamespace(monotonic=lambda: 0))
    _write(host.other, {"next_run_at": host.due.isoformat()})
    with monkeypatch.context() as outage:
        outage.setattr(host.nas, "provision", lambda **kw: {})
        assert not await host.guard.allows_suspend(host.runner)
    _write(host.other)
    assert await host.guard.allows_suspend(host.runner)
    # The monotonic clock may not advance while the machine is asleep.
    _write(host.other, {"next_run_at": (host.due + timedelta(hours=1)).isoformat()})
    assert await host.guard.allows_suspend(host.runner)
    assert host.nas.provisions


@pytest.mark.asyncio
async def test_pool_claim_attaches_wake_to_existing_ticker(host):
    from gateway.pool_claim.apply import _swap_cron_scheduler

    runner = host.runner
    runner._cron_provider = sched.InProcessCronScheduler()
    runner._cron_thread = object()
    _write(host.other, {"next_run_at": host.due.isoformat()})
    assert await host.guard.allows_suspend(runner)
    assert not host.nas.provisions
    await _swap_cron_scheduler(runner)
    assert not await host.guard.allows_suspend(runner, recheck=True)
    assert await host.guard.allows_suspend(runner)
    assert host.nas.provisions[-1]["job_id"] == sched.CronScheduler.TICKER_WAKE_ID


@pytest.mark.asyncio
@pytest.mark.parametrize("probe_fails", [None, RuntimeError, SystemExit])
async def test_custom_provider_without_opt_in_never_reads_jobs_or_calls_wake(host, monkeypatch, probe_fails):
    class Custom(sched.CronScheduler):
        name = "custom"

        @property
        def supports_ticker_wake(self):
            if probe_fails:
                raise probe_fails("plugin host exited after discovery")
            return False

        def start(self, *args, **kwargs):
            pytest.fail("unexpected start")

        def register_ticker_wake(self, fire_at):
            pytest.fail("unexpected wake")

    monkeypatch.setattr("cron.ticker_deadline.earliest_deadline", lambda homes: pytest.fail("unexpected scan"))
    for count in (1, 2):
        host.runner._cron_provider = sched.effective_cron_scheduler(Custom(), ticked=host.homes[:count])
        if count == 2:
            assert host.runner._cron_provider.name == "builtin"
        assert await host.guard.allows_suspend(host.runner)
        assert await host.guard.allows_suspend(host.runner, recheck=True)


@pytest.mark.asyncio
async def test_slow_ack_cannot_freeze_across_its_own_wake(host, monkeypatch):
    from gateway import cron_wake

    _write(host.other, {"next_run_at": host.due.isoformat()})
    assert await host.guard.allows_suspend(host.runner)
    alarm = datetime.fromisoformat(host.nas.provisions[-1]["fire_at"])
    monkeypatch.setattr(cron_wake, "datetime", SimpleNamespace(now=lambda tz: alarm - timedelta(seconds=5)))
    assert not await host.guard.allows_suspend(host.runner, recheck=True)
    assert not await host.guard.allows_suspend(host.runner)


@pytest.mark.asyncio
@pytest.mark.parametrize("isolation", ["in_process", "host"])
async def test_native_provider_wake_through_discovery(host, tmp_path, monkeypatch, isolation):
    """The fallback uses a discovered provider without starting its ordinary scheduler."""
    from hermes_cli.plugin_isolation import user_plugin_host
    from plugins.cron_providers import load_cron_scheduler
    from tests.hermes_cli.plugin_host_support import _home_with_plugins

    plugin = """
from cron.scheduler_provider import CronScheduler

class Alarm(CronScheduler):
    name = "alarm"
    wake = None

    def start(self, stop_event, **kwargs):
        raise AssertionError("fallback must not start the external scheduler")

    @property
    def supports_ticker_wake(self) -> bool:
        return True

    def register_ticker_wake(self, fire_at: str) -> bool:
        self.wake = fire_at
        return True

    def unregister_ticker_wake(self) -> None:
        self.wake = None
        raise LookupError("alarm already expired")

def register(ctx):
    ctx.register_cron_scheduler(Alarm())
"""
    _home_with_plugins(tmp_path, monkeypatch, {"alarm": plugin}, isolation=isolation)
    plugin_host = user_plugin_host()
    try:
        assert (plugin_host is not None) == (isolation == "host")
        provider = load_cron_scheduler("alarm")
        assert provider is not None
        host.runner._cron_provider = sched.effective_cron_scheduler(provider, ticked=host.homes)
        _write(host.other, {"next_run_at": host.due.isoformat()})
        assert await host.guard.allows_suspend(host.runner)
        assert datetime.now(UTC) < datetime.fromisoformat(provider.wake) < host.due
        _write(host.other)
        assert await host.guard.allows_suspend(host.runner)
        assert provider.wake is None
    finally:
        if plugin_host is not None:
            plugin_host.shutdown()


@pytest.mark.asyncio
async def test_live_handoff_covers_only_running_standalone_sibling(tmp_path, monkeypatch):
    """Exercise actual profile discovery and handoff, stubbing only process and service boundaries."""
    from gateway import run_bootstrap, status
    from gateway.status import GatewayLiveness

    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    runner, _ = _runner_with(monkeypatch, idle=True)
    runner.config = SimpleNamespace(_runtime_profile_homes=(("default", root),))
    runner._cron_provider = provider = chronos.ChronosCronScheduler()
    nas = FakeClient()
    monkeypatch.setattr(provider, "_client", nas)
    monkeypatch.setattr(chronos, "_cfg", lambda key: "https://agent.example")
    runner._cron_thread, runner._cron_ticker_stop = object(), threading.Event()
    monkeypatch.setattr(run_bootstrap, "_start_cron_ticker", lambda *args: object())
    monkeypatch.setattr(sched, "disarm_external_schedules", lambda *args: None)
    guard = CronWakeGuard()
    assert await guard.allows_suspend(runner)

    sibling = root / "profiles" / "sibling"
    sibling.mkdir(parents=True)
    (sibling / "config.yaml").write_text("gateway:\n  standalone: true\n", encoding="utf-8")
    due = datetime.now(UTC) + timedelta(minutes=30)
    _write(sibling, {"id": "early", "next_run_at": due.isoformat()})
    _write(root, {"id": "late", "next_run_at": (due + timedelta(hours=4)).isoformat()})
    assert not await guard.allows_suspend(runner, recheck=True)
    await run_bootstrap.fall_back_to_builtin_cron(runner)
    # An unusable profile can remain on disk after the gateway releases its reservation.
    parked = root / "profiles" / "parked"
    _write(parked, {"id": "old", "next_run_at": datetime.now(UTC).isoformat()})
    (parked / "config.yaml").write_text("{}", encoding="utf-8")
    runner.session_runtime_descriptor = {"parked_profiles": {"parked": "unusable store"}}
    active = True

    def liveness(*, profile_dir, **kwargs):
        if active and profile_dir == sibling:
            return GatewayLiveness(running=True, pid=os.getpid() + 1, source="pid")
        return GatewayLiveness(running=False, pid=None, source="none")

    monkeypatch.setattr(status, "resolve_gateway_liveness", liveness)
    assert await guard.allows_suspend(runner)
    assert datetime.now(UTC) < datetime.fromisoformat(nas.provisions[-1]["fire_at"]) < due
    active = False
    assert not await guard.allows_suspend(runner, recheck=True)
    assert await guard.allows_suspend(runner)
    assert due < datetime.fromisoformat(nas.provisions[-1]["fire_at"]) < due + timedelta(hours=4)


@pytest.mark.asyncio
async def test_profile_run_elsewhere_stops_blocking_local_sleep(host, monkeypatch):
    _write(host.other, {"id": "remote", "next_run_at": datetime.now(UTC).isoformat()})
    assert not await host.guard.allows_suspend(host.runner)
    monkeypatch.setattr("hermes_cli.profiles_run_elsewhere.run_elsewhere_for_home",
                        lambda home: {"plugin": "remote"} if home == host.other else None)
    assert await host.guard.allows_suspend(host.runner)
    assert not host.nas.provisions


@pytest.mark.asyncio
async def test_emergency_pause_respects_profile_and_root(host, monkeypatch, tmp_path):
    from agent import estop

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(host.root))
    _write(host.other, {"id": "due", "next_run_at": datetime.now(UTC).isoformat()})
    _write(host.root, {"id": "later", "next_run_at": host.due.isoformat()})
    with sched._profile_cron_scope(host.other):
        estop.engage()
    assert await host.guard.allows_suspend(host.runner)
    assert datetime.fromisoformat(host.nas.provisions[-1]["fire_at"]) == host.due - timedelta(minutes=1)
    with sched._profile_cron_scope(host.other):
        estop.disengage()
    assert not await host.guard.allows_suspend(host.runner, recheck=True)
    assert not await host.guard.allows_suspend(host.runner)
    estop.engage()
    assert await host.guard.allows_suspend(host.runner)
    assert host.nas.cancels == [sched.CronScheduler.TICKER_WAKE_ID]
    estop.disengage()
    assert not await host.guard.allows_suspend(host.runner, recheck=True)
