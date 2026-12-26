"""An auto-started (``--idle-exit``) gateway exits once idle; anything it serves keeps it up.

Real SQLite ledger rows, a real cron store and real asyncio; the runner is a stand-in exposing
only what the idle predicate reads.
"""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from gateway import run_idle_exit
from gateway.config import Platform
from gateway.runtime_bootstrap import TicketStore
from gateway.session_authorities import SessionAuthorities
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session

# Storage interface handles the tests opened; closed after each test.
_STORAGE_HANDLES = []


@pytest.fixture(autouse=True)
def _close_storage_handles():
    yield
    while _STORAGE_HANDLES:
        _STORAGE_HANDLES.pop().close()


def _authority(home):
    """A served profile's authority stand-in: its ledger, read through a storage interface handle on ``home``'s state.db."""
    _STORAGE_HANDLES.append(open_persistence(profile_scope(home=home)))
    return SimpleNamespace(profile_id=str(home), persistence=_STORAGE_HANDLES[-1])


def _runner(tmp_path, monkeypatch, *, window=0.2):
    home = tmp_path / "home"
    home.mkdir()
    db = open_persistence(profile_scope(home=home))
    registry = SessionAuthorities(home)
    registry.add(home, _authority(home))
    stops = []

    async def stop():
        stops.append(True)
        runner._running = False
    runner = SimpleNamespace(
        _running=True, _draining=False, session_authorities=registry, adapters={Platform.LOCAL: object()},
        _profile_adapters={}, _profile_failed_platforms={}, _failed_platforms={},
        config=SimpleNamespace(platforms={}), session_ticket_store=TicketStore("i", frozenset({str(home)})),
        session_runtime_descriptor={"state": "ready", "capabilities": ["x"]}, _exit_reason=None,
        _active_work_count=lambda: 0, _scale_to_zero_has_live_background_work=lambda: False, stop=stop)
    monkeypatch.setattr(run_idle_exit, "idle_exit_seconds", lambda r: window)
    monkeypatch.setattr("gateway.run._cron_tick_profile_homes", lambda config: [("default", home)])
    monkeypatch.setattr(run_idle_exit, "_kanban_busy", lambda: None)
    monkeypatch.setattr(run_idle_exit, "_store_gates_busy", lambda homes: None)
    run_idle_exit.note_client_activity(runner)
    runner._idle_exit_last_activity -= 10
    return runner, home, db, stops


@pytest.mark.asyncio
async def test_idle_auto_started_gateway_exits_and_publishes_why(tmp_path, monkeypatch):
    runner, _home, db, stops = _runner(tmp_path, monkeypatch)
    try:
        await asyncio.wait_for(run_idle_exit.unmanaged_idle_exit_watcher(runner), 10)
        await runner._idle_exit_stop_task
        assert stops == [True]
        assert runner.session_runtime_descriptor["state"] == "draining"
        assert runner.session_runtime_descriptor["drain_reason"] == run_idle_exit.IDLE_EXIT_REASON
    finally:
        db.close()


@pytest.mark.asyncio
async def test_queued_work_clients_adapters_and_cron_each_keep_it_up(tmp_path, monkeypatch):
    """Fail-closed predicate: every class of pending work, a live client and a configured adapter
    keep the gateway up; only when all are gone is it idle."""
    runner, home, db, _stops = _runner(tmp_path, monkeypatch)
    try:
        assert run_idle_exit.busy_reason(runner, window=0.2) is None
        seed_session(db, "s", "cli")
        epoch = db.runtime.begin_epoch(instance_id="owner")
        row, _ = db.admissions.admit(epoch=epoch, principal_id="p", session_id="s", request_id="r",
                                     payload={"text": "queued while idle"})
        assert "admissions pending" in run_idle_exit.busy_reason(runner, window=0.2)
        db.admissions.cancel(epoch=epoch, admission_id=row.admission_id)
        with run_idle_exit.attached_client(runner):
            assert "client(s) attached" in run_idle_exit.busy_reason(runner, window=0.2)
        assert "client activity" in run_idle_exit.busy_reason(runner, window=60)
        runner._idle_exit_last_activity -= 120
        runner.session_ticket_store.mint(profile_id=str(home), subject="u", purpose="interactive")
        assert run_idle_exit.busy_reason(runner, window=0.2) == "client attaching"
        runner.session_ticket_store.revoke()
        runner.config.platforms[Platform.TELEGRAM] = SimpleNamespace(enabled=True)
        assert "messaging" in run_idle_exit.busy_reason(runner, window=0.2)
        runner.config.platforms.clear()
        from cron.jobs import create_job, use_cron_store
        with use_cron_store(home):
            create_job("ping", "every 1h", name="j")
        assert "cron jobs scheduled" in run_idle_exit.busy_reason(runner, window=0.2)
        monkeypatch.setattr("cron.jobs.load_jobs", lambda: (_ for _ in ()).throw(OSError("unreadable")))
        assert "idle probe failed" in run_idle_exit.busy_reason(runner, window=0.2)
    finally:
        db.close()


def test_a_profile_still_starting_leaves_the_served_ledgers_readable(tmp_path, monkeypatch):
    """Hot-serve reserves a starting profile's registry slot before its authority exists. The probe
    still reads every built profile's ledger meanwhile, instead of failing on the slot."""
    runner, _home, db, _stops = _runner(tmp_path, monkeypatch)
    starting = tmp_path / "starting"
    starting.mkdir()
    runner.session_authorities.add(starting, None, name="starting")  # as serve_profile_runtime does
    try:
        seed_session(db, "s", "cli")
        epoch = db.runtime.begin_epoch(instance_id="owner")
        db.admissions.admit(epoch=epoch, principal_id="p", session_id="s", request_id="r",
                            payload={"text": "queued while another profile starts"})
        assert "admissions pending" in run_idle_exit.busy_reason(runner, window=0.2)
    finally:
        db.close()


def test_a_profile_still_starting_keeps_an_otherwise_idle_gateway_up(tmp_path, monkeypatch):
    """With every built ledger empty, a profile hot-serve is still building holds the gateway: its
    queued admissions are recovered only once it starts. The hold ends with the start, filled or failed."""
    runner, _home, db, _stops = _runner(tmp_path, monkeypatch)
    registry = runner.session_authorities
    starting = tmp_path / "starting"
    starting.mkdir()
    try:
        assert run_idle_exit.busy_reason(runner, window=0.2) is None
        registry.add(starting, None, name="starting")  # as serve_profile_runtime does
        assert "profile starting" in run_idle_exit.busy_reason(runner, window=0.2)
        registry.remove(starting)  # the build failed
        assert run_idle_exit.busy_reason(runner, window=0.2) is None
        registry.add(starting, None, name="starting")
        registry.replace(starting, _authority(starting))
        assert run_idle_exit.busy_reason(runner, window=0.2) is None
    finally:
        db.close()


def test_secondary_local_session_adapter_does_not_count_as_messaging(tmp_path, monkeypatch):
    """A secondary local session leaves an adapter map behind after the client disconnects."""
    runner, _home, db, _stops = _runner(tmp_path, monkeypatch)
    secondary_home = tmp_path / "secondary"
    secondary_home.mkdir()
    runner.session_authorities.add(
        secondary_home, _authority(secondary_home), name="secondary")
    try:
        runner._profile_adapters["secondary"] = {Platform.LOCAL: object()}
        assert run_idle_exit.busy_reason(runner, window=0.2) is None

        runner._profile_adapters["secondary"][Platform.TELEGRAM] = object()
        assert "telegram" in run_idle_exit.busy_reason(runner, window=0.2)
    finally:
        db.close()


def _stamp_platform(runner, monkeypatch, platform_key: str, **kwargs):
    from gateway.run import GatewayRunner
    monkeypatch.setattr("gateway.run._write_runtime_status_quiet", lambda **_kw: None)
    GatewayRunner._update_platform_runtime_status(runner, platform_key, **kwargs)


@pytest.mark.asyncio
async def test_parked_primary_platform_exits_idle_while_live_retrying_or_restarting_hold(tmp_path, monkeypatch):
    """Primary platforms parked as fatal or disabled do not hold an unmanaged ``--idle-exit``
    gateway up, while sibling unparked, retrying, connected, or hot-restarting platforms still do."""
    runner, _home, db, stops = _runner(tmp_path, monkeypatch)
    try:
        runner.config.platforms[Platform.TELEGRAM] = SimpleNamespace(enabled=True)
        runner.config.platforms[Platform.DISCORD] = SimpleNamespace(enabled=True)

        _stamp_platform(runner, monkeypatch, Platform.TELEGRAM.value, platform_state="fatal")
        assert run_idle_exit.busy_reason(runner, window=0.2) == "messaging ['discord']"

        _stamp_platform(runner, monkeypatch, Platform.DISCORD.value, platform_state="disabled")
        assert run_idle_exit.busy_reason(runner, window=0.2) is None

        # Hot-reconcile restart stamps disabled before connecting; the in-flight plan holds it up.
        runner._primary_platform_plan = SimpleNamespace(start=(), restart=(Platform.DISCORD,), stop=())
        assert run_idle_exit.busy_reason(runner, window=0.2) == "messaging ['discord']"
        runner._primary_platform_plan = None

        runner._failed_platforms[Platform.DISCORD] = {"attempts": 1}
        assert run_idle_exit.busy_reason(runner, window=0.2) == "messaging ['discord']"
        runner._failed_platforms.clear()

        runner.adapters[Platform.DISCORD] = object()
        assert run_idle_exit.busy_reason(runner, window=0.2) == "messaging ['discord']"
        runner.adapters.pop(Platform.DISCORD)

        await asyncio.wait_for(run_idle_exit.unmanaged_idle_exit_watcher(runner), 10)
        await runner._idle_exit_stop_task
        assert stops == [True]
        assert runner.session_runtime_descriptor["state"] == "draining"
        assert runner.session_runtime_descriptor["drain_reason"] == run_idle_exit.IDLE_EXIT_REASON
    finally:
        db.close()


def test_parked_platform_profile_scoping_and_unparking(tmp_path, monkeypatch):
    """Secondary ``<profile>:<platform>`` fatals do not park the primary platform, primary-prefixed
    duplicate-claim fatals do, metadata-only writes preserve parked state, and active states un-park."""
    runner, _home, db, _stops = _runner(tmp_path, monkeypatch)
    try:
        runner.config.platforms[Platform.TELEGRAM] = SimpleNamespace(enabled=True)

        _stamp_platform(runner, monkeypatch, f"work:{Platform.TELEGRAM.value}", platform_state="fatal")
        assert run_idle_exit.busy_reason(runner, window=0.2) == "messaging ['telegram']"

        _stamp_platform(runner, monkeypatch, f"default:{Platform.TELEGRAM.value}", platform_state="fatal")
        assert run_idle_exit.busy_reason(runner, window=0.2) is None

        _stamp_platform(runner, monkeypatch, Platform.TELEGRAM.value, needs_attention=True)
        assert run_idle_exit.busy_reason(runner, window=0.2) is None

        for active_state in ("connecting", "retrying", "connected", "paused"):
            _stamp_platform(runner, monkeypatch, Platform.TELEGRAM.value, platform_state="fatal")
            assert run_idle_exit.busy_reason(runner, window=0.2) is None
            _stamp_platform(runner, monkeypatch, Platform.TELEGRAM.value, platform_state=active_state)
            assert run_idle_exit.busy_reason(runner, window=0.2) == "messaging ['telegram']"
    finally:
        db.close()


@pytest.mark.asyncio
async def test_reconnect_drop_without_credential_parks_primary_for_idle_exit(tmp_path, monkeypatch):
    """Dropping an empty-credential primary platform from ``_failed_platforms`` stamps it
    disabled so ``config.platforms`` does not keep holding ``--idle-exit`` up."""
    from gateway.run import GatewayRunner

    runner, _home, db, _stops = _runner(tmp_path, monkeypatch)
    monkeypatch.setattr("gateway.run._write_runtime_status_quiet", lambda **_kw: None)
    monkeypatch.setattr("gateway.run._platform_has_bot_credential", lambda _p, _c: False)
    runner._update_platform_runtime_status = lambda *a, **kw: GatewayRunner._update_platform_runtime_status(runner, *a, **kw)
    runner._drop_from_reconnect_queue = lambda p, _r: runner._failed_platforms.pop(p, None)
    runner._flag_reconnect_needs_attention = lambda *_a, **_kw: False
    try:
        cfg = SimpleNamespace(enabled=True)
        runner.config.platforms[Platform.TELEGRAM] = cfg
        runner._failed_platforms[Platform.TELEGRAM] = {"config": cfg, "attempts": 0, "next_retry": 0.0}
        await GatewayRunner._reconnect_failed_platform(runner, Platform.TELEGRAM, now=1.0)
        assert Platform.TELEGRAM not in runner._failed_platforms
        assert run_idle_exit.busy_reason(runner, window=0.2) is None
    finally:
        db.close()
