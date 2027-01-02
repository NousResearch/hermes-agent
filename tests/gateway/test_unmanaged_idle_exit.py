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
_STORE_GATES_BUSY = run_idle_exit._store_gates_busy  # ``_runner`` stubs it; one test reads real stores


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
        runner._app_triggers_wanted = True
        assert "app trigger" in run_idle_exit.busy_reason(runner, window=0.2)
        assert run_idle_exit.busy_reason(runner, window=0.2, count_clients=False) is None, "events wait out a restart"
        runner._app_triggers_wanted = False
        from cron.jobs import create_job, use_cron_store
        with use_cron_store(home):
            create_job("ping", "every 1h", name="j")
        assert "cron jobs scheduled" in run_idle_exit.busy_reason(runner, window=0.2)
        monkeypatch.setattr("cron.jobs.load_jobs", lambda: (_ for _ in ()).throw(OSError("unreadable")))
        assert "idle probe failed" in run_idle_exit.busy_reason(runner, window=0.2)
    finally:
        db.close()


def test_a_home_another_gateway_ticks_does_not_keep_this_one_up(tmp_path, monkeypatch):
    """A standalone profile's gateway lists the default home for its cron ticker, and the ticker stands
    down there while the host gateway runs. That home's scheduled jobs are the host's; they hold this
    gateway only while it is the process ticking them."""
    import os
    from pathlib import Path
    from cron.jobs import create_job, use_cron_store
    from gateway.status import GatewayLiveness
    runner, home, db, _stops = _runner(tmp_path, monkeypatch)
    host = tmp_path / "host"
    host.mkdir()
    owner = {"pid": os.getpid() + 1}  # the host gateway: another live process

    def liveness(*, profile_dir, **_kw):
        pid = os.getpid() if Path(profile_dir) == home else owner["pid"]
        return GatewayLiveness(running=pid is not None, pid=pid, source="pid" if pid else "none")
    monkeypatch.setattr("gateway.status.resolve_gateway_liveness", liveness)
    monkeypatch.setattr("gateway.run._cron_tick_profile_homes", lambda config: [("default", host), ("probe", home)])
    try:
        with use_cron_store(host):
            create_job("ping", "every 1h", name="j")
        assert run_idle_exit.busy_reason(runner, window=0.2) is None
        owner["pid"] = None  # the host gateway stopped: this ticker fires the home's jobs now
        assert run_idle_exit.busy_reason(runner, window=0.2) == f"cron jobs scheduled in {host}"
        owner["pid"] = os.getpid() + 1
        with use_cron_store(home):
            create_job("ping", "every 1h", name="own")
        assert run_idle_exit.busy_reason(runner, window=0.2) == f"cron jobs scheduled in {home}"
    finally:
        db.close()


def _park_heartbeat(store):
    from hermes_cli.heartbeat import HeartbeatState
    store.state_meta.set("heartbeat:s1", HeartbeatState("ping", 3600).to_json())


def _park_loop(store):
    from hermes_cli.loops import LoopState
    store.state_meta.set("loop:s1", LoopState("ping", interval_seconds=3600).to_json())


def _park_handoff(store):
    seed_session(store, "s1", "cli")
    assert store.coordination.request_handoff(session_id="s1", platform="telegram")


@pytest.mark.parametrize("label, park", [("heartbeat", _park_heartbeat), ("loop", _park_loop),
                                         ("handoff", _park_handoff)])
def test_only_a_store_this_gateway_polls_holds_it(tmp_path, monkeypatch, label, park):
    """The heartbeat, loop and handoff pollers read the served profiles' stores, and the other served
    homes only under multiplex. Work parked in a home this gateway merely ticks cron for is run by
    nobody here, so it holds neither the idle exit nor a dependency-generation restart."""
    from gateway import dependency_generation_exit as dge
    from hermes_cli.goals import manager as goals
    runner, home, db, _stops = _runner(tmp_path, monkeypatch)
    foreign = tmp_path / "default"
    foreign.mkdir()
    stores = {home: db, foreign: open_persistence(profile_scope(home=foreign), eager=True)}
    _STORAGE_HANDLES.append(stores[foreign])
    monkeypatch.setattr(goals, "_DB_CACHE", {str(h): store for h, store in stores.items()})
    monkeypatch.setattr(run_idle_exit, "_store_gates_busy", _STORE_GATES_BUSY)
    homes = [("default", foreign), ("probe", home)]
    monkeypatch.setattr("gateway.run._cron_tick_profile_homes", lambda config: homes)  # no other gateway:
    monkeypatch.setattr("gateway.run._multiplex_profile_homes", lambda config: homes)  # this one ticks both
    runner.config.multiplex_profiles = False
    try:
        park(stores[foreign])
        assert run_idle_exit._store_gates_busy([foreign]) == f"active {label} in {foreign}"  # the row is real
        assert run_idle_exit._served_homes(runner) == sorted([foreign, home])
        assert run_idle_exit.busy_reason(runner, window=0.2) is None
        assert dge._store_gates_busy(dge._polled_homes(runner)) is None
        runner.config.multiplex_profiles = True  # a multiplexer polls every served home
        assert run_idle_exit.busy_reason(runner, window=0.2) == f"active {label} in {foreign}"
        assert dge._store_gates_busy(dge._polled_homes(runner)) == f"active {label} in {foreign}"
        runner.config.multiplex_profiles = False
        park(db)
        assert run_idle_exit.busy_reason(runner, window=0.2) == f"active {label} in {home}"
        runner.session_authorities = SessionAuthorities(home)  # the launch authority is not built: still polled
        assert run_idle_exit.busy_reason(runner, window=0.2) == f"active {label} in {home}"
    finally:
        db.close()


def test_a_subagent_owed_an_automatic_resume_keeps_it_up_only_while_this_gateway_can_resume_it(tmp_path, monkeypatch):
    from persistence.authority.subagents import SubagentState, SubagentWrite
    runner, _home, db, _stops = _runner(tmp_path, monkeypatch)
    [authority] = runner.session_authorities

    def child(sid, **document):
        write = SubagentWrite(state=SubagentState.RESUMABLE, pinned=True, stop_cause=None, owner_pid=1,
                              owner_started_at=1, document={"unit_id": f"u-{sid}", **document}, expires_at=None)
        assert db.coordination.put_subagent(subagent_id=sid, write=write, expected=None)

    def busy(**kwargs):
        return run_idle_exit.busy_reason(runner, window=0.2, **kwargs)
    try:
        child("free")
        child("gave-up", auto_promised=True, auto_gave_up="r")
        assert busy() is None
        runner._auto_resume_pass_running = True  # claimed, not dispatched yet
        assert busy() == "subagent resume starting"
        runner._auto_resume_pass_running = False
        child("owed", auto_promised=True)
        assert "subagent resume owed" in busy()
        # A dependency restart: an attached client starts the gateway that takes the promise over; alone, nobody would.
        assert "subagent resume owed" in busy(count_clients=False)
        runner._idle_exit_clients = 1
        assert busy(count_clients=False) is None
        runner._idle_exit_clients = 0
        authority.retiring = True  # no longer scheduled here: waiting would never end
        assert busy() is None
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
