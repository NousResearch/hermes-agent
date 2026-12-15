"""Lifecycle-scoped gateway delivery regressions for terminal completions.

The gateway contract here is deliberately narrower than exactly-once: one live
GatewayRunner suppresses concurrent/replayed copies after successful adapter
injection, failed injection remains retryable, and durable async-delegation
state (when available) is acknowledged through its authoritative SQLite API.
"""

import asyncio
import json
import logging
import queue
import time
from collections import OrderedDict
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway import run_notifications
from gateway.config import Platform
from gateway.restart_when_idle import queued_notice_units
from gateway.run import GatewayRunner
from tests.module_clock import install_module_clock
from terminal_backends.process_registry import ProcessRegistry, ProcessSession


class AdmittingHandler(AsyncMock):
    """Fake transport whose successful insertion issues the production receipt."""

    async def _execute_mock_call(self, event, *args, **kwargs):
        result = await super()._execute_mock_call(event, *args, **kwargs)
        event._gateway_accepted = True
        return result


@pytest.fixture(autouse=True)
def isolated_registry(tmp_path, monkeypatch):
    """Any current/future durable compatibility path must stay in tmp state."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    import terminal_backends.process_registry as pr_module

    monkeypatch.setattr(pr_module, "_checkpoint_path", lambda: tmp_path / "processes.json")
    registry = pr_module.ProcessRegistry()
    monkeypatch.setattr(pr_module, "process_registry", registry)
    return registry


def _runner(adapter, *, origins=None):
    runner = object.__new__(GatewayRunner)
    runner._running = True
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner.session_store = SimpleNamespace(
        _ensure_loaded=lambda: None,
        _entries=origins or {},
    )
    runner._session_source_cache = {}
    runner._completion_delivery_lock = __import__("threading").Lock()
    runner._completion_deliveries_inflight = set()
    runner._completion_deliveries_delivered = OrderedDict()
    runner._completion_delivery_retention = 2048
    runner._background_tasks = set()
    return runner


def _async_event(delegation_id="deleg_duplicate"):
    return {
        "type": "async_delegation",
        "delegation_id": delegation_id,
        "session_key": "agent:main:telegram:dm:12345:678",
        "goal": "Investigate flaky test",
        "status": "completed",
        "summary": "Found it",
        "api_calls": 1,
        "duration_seconds": 12.0,
        "dispatched_at": 1000.0,
        "completed_at": 1012.0,
        # PR #62479 stamps these on gateway-owned events. They must not
        # change the producer identity used for queue replay.
        "origin_profile": "default",
        "origin_hermes_home": "/tmp/hermes-default",
    }


def _completion_event(*, started_at, session_id="proc_reused"):
    return {
        "type": "completion",
        "session_id": session_id,
        "session_key": "agent:main:telegram:dm:123",
        "platform": "telegram",
        "chat_type": "dm",
        "chat_id": "123",
        "started_at": started_at,
        "command": "echo done",
        "exit_code": 0,
        "completion_reason": "exited",
        "output": "done\n",
    }


def _stop_after_sleeps(monkeypatch, runner, count, *, minutes_apart=False):
    """``minutes_apart``: each watcher tick is a minute later, so a refused retry's backoff is due."""
    sleep_calls = 0
    clock = install_module_clock(monkeypatch, run_notifications) if minutes_apart else None

    async def _bounded_sleep(_delay):
        nonlocal sleep_calls
        sleep_calls += 1
        if clock is not None:
            clock.now += 60
        if sleep_calls >= count:
            runner._running = False

    monkeypatch.setattr(asyncio, "sleep", _bounded_sleep)


def test_restart_counts_completion_during_watcher_handoff(monkeypatch, isolated_registry):
    event = _distinct_async_event("deleg_restart_handoff")
    _persist_pending_completion(event)
    isolated_registry.completion_queue.put(dict(event))
    adapter = SimpleNamespace(handle_message=AdmittingHandler())
    runner = _runner(adapter)
    _stop_after_sleeps(monkeypatch, runner, count=2)
    snapshots = []
    drain = runner._drain_watch_notifications

    async def drain_and_schedule_idle_check(pending):
        await drain(pending)
        # A ready restart poll runs at the watcher's next yield, before the new delivery task.
        asyncio.get_running_loop().call_soon(lambda: snapshots.append(queued_notice_units(runner)))

    monkeypatch.setattr(runner, "_drain_watch_notifications", drain_and_schedule_idle_check)
    asyncio.run(runner._async_delegation_watcher(interval=0))

    assert [[unit["id"] for unit in units] for units in snapshots] == [[event["delegation_id"]]]
    adapter.handle_message.assert_awaited_once()
    assert queued_notice_units(runner) == []


def test_duplicate_async_queue_replay_injects_once(monkeypatch, isolated_registry):
    """Byte-identical queue replays produce one turn in one gateway lifecycle."""
    isolated = queue.Queue()
    monkeypatch.setattr(isolated_registry, "completion_queue", isolated)
    isolated.put(dict(_async_event()))
    isolated.put(dict(_async_event()))

    adapter = SimpleNamespace(handle_message=AdmittingHandler())
    runner = _runner(adapter)
    _stop_after_sleeps(monkeypatch, runner, count=2)

    asyncio.run(runner._async_delegation_watcher(interval=0))

    adapter.handle_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_watcher_keeps_draining_while_orphan_sweep_holds_ledger_lock(
    monkeypatch, isolated_registry,
):
    from agent.subagents import background as async_delegation
    from persistence.sqlite.authority.coordination import SQLiteCoordinationRepository
    from tests.waiting import async_wait_until

    adapter = SimpleNamespace(handle_message=AdmittingHandler())
    runner = _runner(adapter)
    pending = isolated_registry.completion_queue
    events = [_distinct_async_event(f"deleg_while_locked_{i}") for i in range(2)]
    for event in events:
        _persist_pending_completion(event)
        pending.put(dict(event))
    monkeypatch.setenv("HERMES_BACKGROUND_NOTIFICATIONS", "all")
    monkeypatch.setattr(async_delegation, "ORPHAN_SWEEP_INTERVAL_S", 0)

    entered, release = Event(), Event()
    list_orphans = SQLiteCoordinationRepository.list_orphan_completions

    def stall_first_sweep(store, **kwargs):
        if not entered.is_set():
            entered.set()
            assert release.wait(15), "test did not release the ledger lock"
        return list_orphans(store, **kwargs)

    sweeps = []
    sweep = runner._sweep_orphaned_completion_ledgers

    def count_sweeps():
        sweeps.append(None)
        sweep()

    ticks = 0
    drain = runner._drain_watch_notifications

    async def observe_drains(completion_queue):
        nonlocal ticks
        await drain(completion_queue)
        ticks += 1
        if ticks == 1:
            # This event can only be delivered on a later tick, after the watcher saw the durable batch.
            pending.put({"type": "watch_match", "session_id": "proc_ledger_test",
                         "session_key": "agent:main:telegram:dm:123:42", "pattern": "READY"})

    monkeypatch.setattr(SQLiteCoordinationRepository, "list_orphan_completions", stall_first_sweep)
    monkeypatch.setattr(runner, "_sweep_orphaned_completion_ledgers", count_sweeps)
    monkeypatch.setattr(runner, "_drain_watch_notifications", observe_drains)

    watcher = asyncio.create_task(runner._async_delegation_watcher(interval=0.01))
    try:
        await async_wait_until(lambda: entered.is_set(), what="sweep inside the ledger lock")
        await async_wait_until(lambda: ticks >= 3, timeout=5, what="watcher ticks while ledger is locked")
        assert async_delegation._DB_LOCK.locked()
        adapter.handle_message.assert_awaited_once()
        assert 'watch pattern "READY"' in adapter.handle_message.await_args.args[0].text
        # Each tick hands the requeued batch to a fresh delivery task, live until its first step runs;
        # a loaded loop can wake this poll before that step. Only work that STAYS live counts.
        await async_wait_until(lambda: not runner._scale_to_zero_has_live_background_work(),
                               what="no background work left live while the sweep holds the ledger lock")

        watcher.cancel()
        with pytest.raises(asyncio.CancelledError):
            await watcher
        before_restart = ticks
        watcher = asyncio.create_task(runner._async_delegation_watcher(interval=0.01))
        await async_wait_until(lambda: ticks >= before_restart + 2, what="restarted watcher ticks")
        assert async_delegation._DB_LOCK.locked()
        assert len(sweeps) == 1
        adapter.handle_message.assert_awaited_once()

        monkeypatch.setattr(async_delegation, "ORPHAN_SWEEP_INTERVAL_S", 60)
        release.set()
        await async_wait_until(lambda: adapter.handle_message.await_count == 2, what="durable batch admission")
        runner._running = False
        await asyncio.wait_for(watcher, timeout=5)  # let the acceptance settle both ledger claims
    finally:
        release.set()
        watcher.cancel()
        await asyncio.gather(watcher, *runner._background_tasks, return_exceptions=True)

    assert len(sweeps) == 1
    assert pending.empty()
    delivered = adapter.handle_message.await_args.args[0].text
    for event in events:
        delegation_id = event["delegation_id"]
        assert delegation_id in delivered
        row = async_delegation.get_durable_delegation(delegation_id)
        assert row is not None
        assert (row["delivery_state"], row["delivery_attempts"]) == ("delivered", 1)
        # A fresh runner has no in-memory dedupe; the durable claim itself must reject a replay.
        assert await _runner(adapter)._deliver_async_delegation_group([dict(event)]) is None
    assert adapter.handle_message.await_count == 2



@pytest.mark.asyncio
async def test_watcher_keeps_draining_when_the_ledger_lock_is_taken_between_sweeps(
    monkeypatch, isolated_registry,
):
    """#160366: a stalled file read held the SQLite registry lock after a sweep had finished, so the
    durable claim blocked and every later notice waited for the lock."""
    from agent.subagents import background as async_delegation
    from hermes_cli import sqlite_safe_read
    from tests.waiting import async_wait_until

    adapter = SimpleNamespace(handle_message=AdmittingHandler())
    runner = _runner(adapter)
    pending = isolated_registry.completion_queue
    event = _distinct_async_event("deleg_between_sweeps")
    _persist_pending_completion(event)
    monkeypatch.setenv("HERMES_BACKGROUND_NOTIFICATIONS", "all")
    monkeypatch.setattr(async_delegation, "ORPHAN_SWEEP_INTERVAL_S", 60)

    def texts():
        return [call.args[0].text for call in adapter.handle_message.await_args_list]

    held, release = Event(), Event()

    def stalled_read():
        with sqlite_safe_read._live_lock:
            held.set()
            release.wait(15)

    holder = Thread(target=stalled_read, daemon=True)
    watcher = asyncio.create_task(runner._async_delegation_watcher(interval=0.01))
    try:
        await async_wait_until(lambda: getattr(runner, "_orphan_sweep_finished_at", None) is not None,
                               what="first orphan sweep finished")
        holder.start()
        assert held.wait(5)
        pending.put(dict(event))
        pending.put({"type": "watch_match", "session_id": "proc_between_sweeps",
                     "session_key": "agent:main:telegram:dm:123:42", "pattern": "READY"})
        await async_wait_until(lambda: any('watch pattern "READY"' in t for t in texts()),
                               what="first notice")
        pending.put({"type": "watch_match", "session_id": "proc_between_sweeps",
                     "session_key": "agent:main:telegram:dm:123:42", "pattern": "LATER"})
        await async_wait_until(lambda: any('watch pattern "LATER"' in t for t in texts()), timeout=5,
                               what="a notice queued while the durable claim is blocked")
        assert not any("deleg_between_sweeps" in t for t in texts())
        assert runner._scale_to_zero_has_live_background_work()  # the blocked batch keeps the gateway awake

        release.set()
        await async_wait_until(lambda: any("deleg_between_sweeps" in t for t in texts()),
                               what="durable completion after the lock is released")
        runner._running = False
        await asyncio.wait_for(watcher, timeout=5)
    finally:
        release.set()
        watcher.cancel()
        await asyncio.gather(watcher, *runner._background_tasks, return_exceptions=True)

    row = async_delegation.get_durable_delegation("deleg_between_sweeps")
    assert (row["delivery_state"], row["delivery_attempts"]) == ("delivered", 1)


@pytest.mark.asyncio
async def test_cancelled_claim_stops_waiting_and_defers_the_late_claim():
    """A cancelled caller does not wait for a ledger claim stuck behind a held lock; the claim that
    lands later is deferred so its row does not sit claimed until the lease expires."""
    from gateway import run_notifications_ledger as ledger
    from tests.waiting import async_wait_until

    started, unblock, settled, daemon = Event(), Event(), [], []
    scope = __import__("contextvars").ContextVar("profile_scope", default="launch")
    scope.set("secondary")

    def blocked_claim():
        daemon.append(__import__("threading").current_thread().daemon)
        started.set()
        unblock.wait(10)
        return "claim-1"

    task = asyncio.create_task(ledger.claim(lambda *op: settled.append((*op, scope.get())), blocked_claim,
                                            "deleg_late"))
    await async_wait_until(started.is_set, what="claim running on the pool")
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2)
    assert settled == []

    unblock.set()
    await async_wait_until(lambda: settled, what="late claim deferred")
    assert settled == [("defer", "deleg_late", "claim-1", "secondary")]  # the claim's profile scope
    assert daemon == [True]  # a wedged op cannot hold process exit open


@pytest.mark.asyncio
async def test_a_second_cancel_still_defers_the_late_claim_once():
    from gateway import run_notifications_ledger as ledger
    from tests.waiting import async_wait_until

    started, unblock, settled = Event(), Event(), []

    def blocked_claim():
        started.set()
        unblock.wait(10)
        return "claim-2"

    task = asyncio.create_task(ledger.claim(lambda *op: settled.append(op), blocked_claim, "deleg_twice"))
    await async_wait_until(started.is_set, what="claim running on the pool")
    task.cancel()
    for _ in range(5):
        await asyncio.sleep(0)  # let the first cancel unwind
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2)
    unblock.set()
    await async_wait_until(lambda: settled, what="late claim deferred")
    await asyncio.sleep(0.1)  # health: allow HX013 -- the absence of a second defer is the behaviour under test
    assert settled == [("defer", "deleg_twice", "claim-2")]  # deferred exactly once




def test_shutdown_keeps_state_db_open_while_a_ledger_op_runs(caplog):
    """A ledger write still on the pool when shutdown reaches the close keeps the SessionDB open,
    as a live executor worker does (#101093)."""
    import time

    from gateway import run_notifications_ledger as ledger
    from gateway.run_shutdown import GatewayShutdownMixin

    started, unblock = Event(), Event()

    def wedged_settle():
        started.set()
        unblock.wait(10)

    runner = _runner(SimpleNamespace(handle_message=AdmittingHandler()))
    runner._session_db = MagicMock()
    runner._active_cron_job_count = lambda: 0
    runner._active_api_worker_count = lambda: 0
    ledger._submit_op(wedged_settle)
    assert started.wait(5)
    ctx = GatewayShutdownMixin._StopContext(deferred_count=lambda: 0, started_at=time.monotonic())
    try:
        with caplog.at_level(logging.WARNING, logger="gateway.run"), \
                patch("gateway.run._EXECUTOR_QUIESCE_TIMEOUT", 0.2):
            GatewayRunner._stop_quiesce_and_close_session_dbs(runner, 3.0, ctx)
    finally:
        unblock.set()

    assert "1 deferred/authority/ledger worker(s) still running" in caplog.text
    runner._session_db.close.assert_not_called()
    assert ledger.quiesce(5) == 0



@pytest.mark.asyncio
async def test_a_batch_off_the_queue_still_counts_as_queued_for_the_orphan_sweep(isolated_registry):
    """From the drain until its delivery ends, a batch is held, so the sweep never re-offers it as lost."""
    from agent.subagents import background as async_delegation
    from gateway import run_notifications_ledger as ledger

    event = _distinct_async_event("deleg_held_batch")
    isolated_registry.completion_queue.put(dict(event))
    queued = lambda: async_delegation._queued_completion_ids(isolated_registry.completion_queue)
    proceed = asyncio.Event()
    runner = SimpleNamespace(_async_notices_in_delivery=[])

    async def blocked_delivery(*_args):
        await proceed.wait()

    from agent.completion_notices.awaiting import take_ready

    batch = take_ready(isolated_registry.completion_queue, 0)
    assert isolated_registry.completion_queue.empty()
    assert queued() == {"deleg_held_batch"}
    with patch.object(ledger, "deliver_async_events", blocked_delivery):
        task = ledger.start_async_delivery(runner, batch, isolated_registry, lambda: 0.0)
        await asyncio.sleep(0)
        assert queued() == {"deleg_held_batch"}
        proceed.set()
        await task
    await asyncio.sleep(0)  # done callbacks
    assert queued() == set()



@pytest.mark.asyncio
async def test_a_ledger_op_cancelled_before_it_runs_leaves_nothing_counted():
    """A queued sweep whose task is cancelled before a worker picks it up is no longer counted, so
    later shutdowns can still close state.db."""
    from gateway import run_notifications_ledger as ledger

    started, unblock = Event(), Event()

    def busy():
        started.set()
        unblock.wait(10)

    ledger._submit_op(busy, ledger._SWEEP_POOL)
    assert started.wait(5)
    runner = SimpleNamespace(_sweep_orphaned_completion_ledgers=lambda: None)
    sweep = asyncio.create_task(ledger.run_orphan_sweep(runner, lambda: 0.0))
    await asyncio.sleep(0)
    sweep.cancel()
    with pytest.raises(asyncio.CancelledError):
        await sweep
    unblock.set()
    assert ledger.quiesce(5) == 0


def test_a_late_claim_is_deferred_even_after_its_event_loop_closes():
    """Shutdown can close the loop while a claim is still stuck behind the lock; the claim that lands
    afterwards is still deferred, by the worker that made it."""
    from gateway import run_notifications_ledger as ledger

    started, unblock, deferred, settled = Event(), Event(), Event(), []

    def blocked_claim():
        started.set()
        unblock.wait(10)
        return "claim-4"

    def settle(*op):
        settled.append(op)
        deferred.set()

    async def cancelled_delivery():
        task = asyncio.create_task(ledger.claim(settle, blocked_claim, "deleg_closed"))
        while not started.is_set():
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancelled_delivery())  # the loop is closed from here on
    unblock.set()
    assert deferred.wait(5)
    assert settled == [("defer", "deleg_closed", "claim-4")]


@pytest.mark.asyncio
async def test_settling_on_the_way_out_of_a_cancel_waits_only_the_bound(monkeypatch):
    """A batch whose later claim got stuck settles its earlier claims in a finally; that settle sits
    behind the same held lock, so it must not hold the cancelled task (and shutdown) open."""
    from gateway import run_notifications_ledger as ledger

    monkeypatch.setattr(ledger, "CANCEL_LAND_TIMEOUT_S", 0.2)
    unblock, entered = Event(), asyncio.Event()

    def blocked_settle(*_op):
        unblock.wait(10)

    async def delivery():
        try:
            entered.set()
            await asyncio.Event().wait()
        finally:
            await ledger.settle_claims(blocked_settle, [("defer", "deleg_sibling", "claim-3")])

    task = asyncio.create_task(delivery())
    await entered.wait()
    task.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2)
    finally:
        unblock.set()


def test_unroutable_async_event_remains_retryable(
    monkeypatch, isolated_registry,
):
    isolated = queue.Queue()
    monkeypatch.setattr(isolated_registry, "completion_queue", isolated)
    event = _async_event("deleg_desktop_or_cli")
    event["session_key"] = "20260711_unparseable_ui_session"
    isolated.put(event)

    adapter = SimpleNamespace(handle_message=AdmittingHandler())
    runner = _runner(adapter)
    _stop_after_sleeps(monkeypatch, runner, count=2)

    asyncio.run(runner._async_delegation_watcher(interval=0))

    adapter.handle_message.assert_not_awaited()
    assert not isolated.empty()


def test_concurrent_claims_share_the_same_narrow_delivery_seam():
    """Concurrent consumers in one runner cannot both enter the adapter."""
    entered = asyncio.Event()
    release = asyncio.Event()

    async def _blocked_injection(_event):
        entered.set()
        await release.wait()

    adapter = SimpleNamespace(handle_message=AdmittingHandler(side_effect=_blocked_injection))
    runner = _runner(adapter)
    event = _async_event()
    text = "completion"

    async def _exercise():
        first = asyncio.create_task(runner._deliver_completion_notification(text, dict(event)))
        await entered.wait()
        second = asyncio.create_task(runner._deliver_completion_notification(text, dict(event)))
        await asyncio.sleep(0)
        release.set()
        return await asyncio.gather(first, second)

    assert sorted(asyncio.run(_exercise()), key=str) == [None, True]
    adapter.handle_message.assert_awaited_once()


def test_failed_async_injection_is_retried_and_only_success_is_acked(
    monkeypatch, isolated_registry,
):
    isolated = queue.Queue()
    monkeypatch.setattr(isolated_registry, "completion_queue", isolated)
    isolated.put(_async_event())

    adapter = SimpleNamespace(
        handle_message=AdmittingHandler(side_effect=[RuntimeError("temporary"), None])
    )
    runner = _runner(adapter)
    _stop_after_sleeps(monkeypatch, runner, count=3, minutes_apart=True)

    from agent.subagents import background as async_delegation

    acknowledgements = []
    monkeypatch.setattr(
        async_delegation,
        "complete_completion_delivery",
        lambda delegation_id, _claim_id: acknowledgements.append(delegation_id) or True,
        raising=False,
    )

    asyncio.run(runner._async_delegation_watcher(interval=0))

    assert adapter.handle_message.await_count == 2
    assert acknowledgements == ["deleg_duplicate"]


def _persist_pending_completion(event):
    from agent.subagents import background as async_delegation

    async_delegation._persist_dispatch({
        "delegation_id": event["delegation_id"],
        "session_key": event["session_key"],
        "origin_ui_session_id": "",
        "parent_session_id": event.get("parent_session_id"),
        "dispatched_at": event["dispatched_at"],
    })
    async_delegation._persist_completion(event, {
        "status": "completed",
        "summary": event["summary"],
    })


def test_explicit_kill_returns_output_before_consuming_notification(monkeypatch):
    import terminal_backends.process_registry as pr_module

    registry = ProcessRegistry()
    session = ProcessSession(
        id="proc_kill_consumed",
        command="sleep 999",
        task_id="task",
        started_at=1.0,
        output_buffer="important terminal output\n",
        notify_on_complete=True,
    )
    session.process = MagicMock()
    session.process.pid = 4242
    registry._running[session.id] = session
    monkeypatch.setattr(registry, "_terminate_host_pid", lambda *_a, **_kw: None)
    monkeypatch.setattr(registry, "_write_checkpoint", lambda: None)
    monkeypatch.setattr(pr_module, "process_registry", registry)

    result = registry.kill_process(session.id)
    assert result["status"] == "killed"
    assert result["output"] == "important terminal output\n"
    assert registry.is_completion_consumed(session.id)

    adapter = SimpleNamespace(handle_message=AdmittingHandler())
    runner = _runner(adapter)

    async def _instant_sleep(*_a, **_kw):
        pass

    monkeypatch.setattr(asyncio, "sleep", _instant_sleep)
    asyncio.run(runner._run_process_watcher({
        "session_id": session.id,
        "check_interval": 0,
        "session_key": "agent:main:telegram:dm:123",
        "platform": "telegram",
        "chat_type": "dm",
        "chat_id": "123",
        "notify_on_complete": True,
    }))

    adapter.handle_message.assert_not_awaited()


def test_process_tool_redacts_explicit_kill_output(monkeypatch):
    from tools import process_manage_tool
    from terminal_backends import process_registry as pr_module

    registry = ProcessRegistry()
    session = ProcessSession(
        id="proc_kill_redacted",
        command="printenv",
        task_id="task",
        started_at=1.0,
        output_buffer="PRIVATE_TOKEN=opaque-value\n",
        exited=True,
        exit_code=0,
    )
    registry._finished[session.id] = session
    monkeypatch.setattr(pr_module, "process_registry", registry)
    monkeypatch.setattr(process_manage_tool, "process_registry", registry)

    def _redact(result):
        assert result["output"] == "PRIVATE_TOKEN=opaque-value\n"
        result["output"] = "PRIVATE_TOKEN=<redacted>\n"
        return result

    monkeypatch.setattr(process_manage_tool, "_redact_process_result", _redact)

    result = json.loads(process_manage_tool._handle_process({
        "action": "kill",
        "session_id": session.id,
    }))
    assert result["output"] == "PRIVATE_TOKEN=<redacted>\n"


def test_autonomous_completion_redacts_real_command_and_output_secrets(monkeypatch):
    import agent.redact as redact_module
    import terminal_backends.process_registry as pr_module

    secret = "abc123randomopaquetokenvalue999"
    registry = ProcessRegistry()
    session = ProcessSession(
        id="proc_autonomous_redaction",
        command=f"printenv MY_SERVICE_TOKEN={secret}",
        task_id="task",
        started_at=1234.5,
        output_buffer=f"MY_SERVICE_TOKEN={secret}\nHOME=/home/user\n",
        exited=True,
        exit_code=0,
        notify_on_complete=True,
    )
    registry._finished[session.id] = session
    monkeypatch.setattr(pr_module, "process_registry", registry)
    monkeypatch.setattr(redact_module, "_REDACT_ENABLED", True)

    adapter = SimpleNamespace(handle_message=AdmittingHandler())
    runner = _runner(adapter)

    async def _instant_sleep(*_a, **_kw):
        pass

    monkeypatch.setattr(asyncio, "sleep", _instant_sleep)
    asyncio.run(runner._run_process_watcher({
        "session_id": session.id,
        "check_interval": 0,
        "session_key": "agent:main:telegram:dm:123",
        "platform": "telegram",
        "chat_type": "dm",
        "chat_id": "123",
        "notify_on_complete": True,
    }))

    delivered = adapter.handle_message.await_args.args[0]
    assert secret not in delivered.text
    assert "HOME=/home/user" in delivered.text


def test_concurrent_process_watchers_coalesce_one_session_completion_turn(monkeypatch):
    """Concurrent terminal watchers for one session must re-enter the agent once."""
    import terminal_backends.process_registry as pr_module

    registry = ProcessRegistry()
    watchers = []
    for index in range(3):
        session = ProcessSession(
            id=f"proc_batch_{index}",
            command=f"printf batch-{index}",
            task_id=f"task-{index}",
            started_at=1000.0 + index,
            output_buffer=f"batch-{index}\n",
            exited=True,
            exit_code=0,
            notify_on_complete=True,
        )
        registry._finished[session.id] = session
        watchers.append({
            "session_id": session.id,
            "check_interval": 0,
            "session_key": "agent:main:telegram:dm:123",
            "platform": "telegram",
            "chat_type": "dm",
            "chat_id": "123",
            "notify_on_complete": True,
        })
    monkeypatch.setattr(pr_module, "process_registry", registry)

    adapter = SimpleNamespace(handle_message=AdmittingHandler())
    runner = _runner(adapter)

    async def _exercise():
        await asyncio.gather(*(
            runner._run_process_watcher(watcher)
            for watcher in watchers
        ))

    asyncio.run(_exercise())

    adapter.handle_message.assert_awaited_once()
    delivered = adapter.handle_message.await_args.args[0]
    assert "3 background processes completed" in delivered.text
    for index in range(3):
        assert f"proc_batch_{index}" in delivered.text


def test_completion_arriving_during_batch_delivery_schedules_next_flush():
    """A new event cannot be stranded behind an in-flight batch for its route."""
    first_delivery_entered = asyncio.Event()
    release_first_delivery = asyncio.Event()
    delivery_count = 0

    async def _deliver(_event):
        nonlocal delivery_count
        delivery_count += 1
        if delivery_count == 1:
            first_delivery_entered.set()
            await release_first_delivery.wait()

    adapter = SimpleNamespace(handle_message=AdmittingHandler(side_effect=_deliver))
    runner = _runner(adapter)

    async def _exercise():
        first = asyncio.create_task(runner._enqueue_process_completion_notification(
            "first completion",
            _completion_event(started_at=1.0, session_id="proc_first"),
        ))
        await first_delivery_entered.wait()
        second = asyncio.create_task(runner._enqueue_process_completion_notification(
            "second completion",
            _completion_event(started_at=2.0, session_id="proc_second"),
        ))
        release_first_delivery.set()
        assert await first is True
        assert await asyncio.wait_for(second, timeout=1.0) is True

    asyncio.run(_exercise())

    assert adapter.handle_message.await_count == 2


def test_completion_batches_do_not_cross_conversation_routes():
    adapter = SimpleNamespace(handle_message=AdmittingHandler())
    runner = _runner(adapter)

    first = _completion_event(started_at=1.0, session_id="proc_route_a")
    second = _completion_event(started_at=2.0, session_id="proc_route_b")
    second["session_key"] = "agent:main:telegram:dm:456"
    second["chat_id"] = "456"

    async def _exercise():
        return await asyncio.gather(
            runner._enqueue_process_completion_notification("first", first),
            runner._enqueue_process_completion_notification("second", second),
        )

    assert asyncio.run(_exercise()) == [True, True]
    assert adapter.handle_message.await_count == 2


def test_failed_coalesced_delivery_retries_all_entries():
    attempts = 0

    async def _deliver(_event):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("temporary adapter failure")

    adapter = SimpleNamespace(handle_message=AdmittingHandler(side_effect=_deliver))
    runner = _runner(adapter)
    events = [
        _completion_event(started_at=float(index), session_id=f"proc_retry_{index}")
        for index in range(2)
    ]

    async def _enqueue_all():
        return await asyncio.gather(*(
            runner._enqueue_process_completion_notification(f"event-{index}", event)
            for index, event in enumerate(events)
        ))

    async def _exercise():
        assert await _enqueue_all() == [False, False]
        assert await _enqueue_all() == [True, True]

    asyncio.run(_exercise())
    assert adapter.handle_message.await_count == 2


def test_coalesced_success_records_every_completion_identity():
    adapter = SimpleNamespace(handle_message=AdmittingHandler())
    runner = _runner(adapter)
    events = [
        _completion_event(started_at=float(index), session_id=f"proc_ledger_{index}")
        for index in range(3)
    ]

    async def _exercise():
        return await asyncio.gather(*(
            runner._enqueue_process_completion_notification(f"event-{index}", event)
            for index, event in enumerate(events)
        ))

    assert asyncio.run(_exercise()) == [True, True, True]
    for event in events:
        identity = runner._completion_delivery_identity(event)
        assert identity in runner._completion_deliveries_delivered


def test_coalesced_format_bounds_details_and_reports_omitted_count():
    async def _format():
        loop = asyncio.get_running_loop()
        entries = [
            (
                f"event-{index}",
                _completion_event(
                    started_at=float(index), session_id=f"proc_bound_{index}"
                ),
                loop.create_future(),
            )
            for index in range(12)
        ]
        return GatewayRunner._format_coalesced_process_completions(entries)

    text = asyncio.run(_format())

    for index in range(10):
        assert f"proc_bound_{index}" in text
    assert "proc_bound_10" not in text
    assert "proc_bound_11" not in text
    assert "and 2 more completion(s)" in text


def test_coalesced_format_force_redacts_output_when_redaction_disabled(monkeypatch):
    """A user setting cannot disable the gateway's outbound secret floor."""
    import agent.redact as redact_module

    secret = "abc123randomopaquetokenvalue999"
    monkeypatch.setattr(redact_module, "_REDACT_ENABLED", False)

    async def _format():
        loop = asyncio.get_running_loop()
        first = _completion_event(started_at=1.0, session_id="proc_secret")
        first["output"] = (
            f"MY_SERVICE_TOKEN={secret}\n"
            "HOME=/home/user\n"
        )
        second = _completion_event(started_at=2.0, session_id="proc_control")
        return GatewayRunner._format_coalesced_process_completions([
            ("first", first, loop.create_future()),
            ("second", second, loop.create_future()),
        ])

    text = asyncio.run(_format())

    assert secret not in text
    assert "HOME=/home/user" in text


def test_coalesced_format_redacts_before_truncating_output(monkeypatch):
    """Truncation cannot remove the prefix needed to recognize a secret."""
    import agent.redact as redact_module

    marker = "SHOULD_NOT_SURVIVE"
    monkeypatch.setattr(redact_module, "_REDACT_ENABLED", False)

    async def _format():
        loop = asyncio.get_running_loop()
        first = _completion_event(started_at=1.0, session_id="proc_long_secret")
        first["output"] = f"MY_SERVICE_TOKEN={'x' * 900}{marker}\n"
        second = _completion_event(started_at=2.0, session_id="proc_control")
        return GatewayRunner._format_coalesced_process_completions([
            ("first", first, loop.create_future()),
            ("second", second, loop.create_future()),
        ])

    text = asyncio.run(_format())

    assert marker not in text


def test_duplicate_primary_does_not_discard_fresh_batch_sibling():
    adapter = SimpleNamespace(handle_message=AdmittingHandler())
    runner = _runner(adapter)
    duplicate = _completion_event(started_at=1.0, session_id="proc_duplicate")
    fresh = _completion_event(started_at=2.0, session_id="proc_fresh")
    duplicate_identity = runner._completion_delivery_identity(duplicate)
    runner._completion_deliveries_delivered[duplicate_identity] = None

    async def _exercise():
        return await asyncio.gather(
            runner._enqueue_process_completion_notification("duplicate", duplicate),
            runner._enqueue_process_completion_notification("fresh", fresh),
        )

    assert asyncio.run(_exercise()) == [True, True]
    adapter.handle_message.assert_awaited_once()
    fresh_identity = runner._completion_delivery_identity(fresh)
    assert fresh_identity in runner._completion_deliveries_delivered


def test_batch_format_failure_resolves_waiters_for_retry(monkeypatch):
    adapter = SimpleNamespace(handle_message=AdmittingHandler())
    runner = _runner(adapter)
    monkeypatch.setattr(
        runner,
        "_format_coalesced_process_completions",
        MagicMock(side_effect=ValueError("bad batch")),
    )
    events = [
        _completion_event(started_at=float(index), session_id=f"proc_format_{index}")
        for index in range(2)
    ]

    async def _exercise():
        pending = asyncio.gather(*(
            runner._enqueue_process_completion_notification(f"event-{index}", event)
            for index, event in enumerate(events)
        ))
        return await asyncio.wait_for(pending, timeout=1.0)

    assert asyncio.run(_exercise()) == [False, False]
    adapter.handle_message.assert_not_awaited()


def test_shutdown_cancels_batch_during_window_and_settles_waiter_for_retry():
    adapter = SimpleNamespace(handle_message=AdmittingHandler())
    runner = _runner(adapter)
    sleep_entered = asyncio.Event()
    release_sleep = asyncio.Event()
    real_sleep = asyncio.sleep
    event = _completion_event(started_at=1.0, session_id="proc_cancel_window")

    async def _controlled_sleep(delay):
        if delay == runner._completion_notification_batch_window:
            sleep_entered.set()
            await release_sleep.wait()
            return
        await real_sleep(delay)

    async def _exercise():
        pending = asyncio.create_task(
            runner._enqueue_process_completion_notification("completion", event)
        )
        await sleep_entered.wait()
        flush_task = next(iter(runner._completion_notification_batch_tasks.values()))
        assert flush_task in runner._background_tasks

        await runner._cancel_process_completion_batch_tasks()

        assert await asyncio.wait_for(pending, timeout=1.0) is False
        assert flush_task.cancelled()
        assert flush_task not in runner._background_tasks
        assert runner._completion_notification_batches == {}
        assert runner._completion_notification_batch_tasks == {}

    with patch("gateway.run.asyncio.sleep", new=_controlled_sleep):
        asyncio.run(_exercise())
    adapter.handle_message.assert_not_awaited()


def test_shutdown_cancels_blocked_batch_delivery_and_keeps_it_retryable():
    delivery_entered = asyncio.Event()

    async def _blocked_delivery(_event):
        delivery_entered.set()
        await asyncio.Event().wait()

    adapter = SimpleNamespace(handle_message=AdmittingHandler(side_effect=_blocked_delivery))
    runner = _runner(adapter)
    runner._completion_notification_batch_window = 0
    event = _completion_event(started_at=1.0, session_id="proc_cancel_delivery")

    async def _exercise():
        pending = asyncio.create_task(
            runner._enqueue_process_completion_notification("completion", event)
        )
        await delivery_entered.wait()
        flush_task = next(iter(runner._completion_notification_batch_flush_tasks))

        await runner._cancel_process_completion_batch_tasks()

        assert await asyncio.wait_for(pending, timeout=1.0) is False
        assert flush_task.cancelled()
        assert runner._completion_delivery_identity(event) not in runner._completion_deliveries_inflight
        assert runner._completion_delivery_identity(event) not in runner._completion_deliveries_delivered
        assert runner._completion_notification_batches == {}
        assert runner._completion_notification_batch_tasks == {}

    asyncio.run(_exercise())
    adapter.handle_message.assert_awaited_once()


def test_completion_enqueue_stays_retryable_after_shutdown_starts():
    adapter = SimpleNamespace(handle_message=AdmittingHandler())
    runner = _runner(adapter)

    async def _exercise():
        await runner._cancel_process_completion_batch_tasks()
        return await runner._enqueue_process_completion_notification(
            "completion",
            _completion_event(started_at=1.0, session_id="proc_after_shutdown"),
        )

    assert asyncio.run(_exercise()) is False
    assert runner._completion_notification_batches == {}
    assert runner._completion_notification_batch_tasks == {}
    adapter.handle_message.assert_not_awaited()


def test_successful_batch_releases_all_lifecycle_task_references():
    adapter = SimpleNamespace(handle_message=AdmittingHandler(return_value=None))
    runner = _runner(adapter)
    runner._completion_notification_batch_window = 0

    async def _exercise():
        result = await runner._enqueue_process_completion_notification(
            "completion",
            _completion_event(started_at=1.0, session_id="proc_success_cleanup"),
        )
        await asyncio.sleep(0)
        return result

    assert asyncio.run(_exercise()) is True
    assert runner._completion_notification_batch_tasks == {}
    assert runner._completion_notification_batch_flush_tasks == set()
    assert runner._background_tasks == set()


def test_shutdown_cancels_overlapping_flushes_for_same_route():
    delivery_entered = asyncio.Event()

    async def _blocked_delivery(_event):
        delivery_entered.set()
        await asyncio.Event().wait()

    adapter = SimpleNamespace(handle_message=AdmittingHandler(side_effect=_blocked_delivery))
    runner = _runner(adapter)
    runner._completion_notification_batch_window = 0
    first_event = _completion_event(started_at=1.0, session_id="proc_old_flush")
    second_event = _completion_event(started_at=2.0, session_id="proc_new_flush")

    async def _exercise():
        first = asyncio.create_task(
            runner._enqueue_process_completion_notification("first", first_event)
        )
        await delivery_entered.wait()

        # The first task has detached from the route index while blocked in
        # adapter delivery.  A new completion for the same route must create a
        # second flush, and shutdown must still own and cancel both tasks.
        assert runner._completion_notification_batch_tasks == {}
        runner._completion_notification_batch_window = 3600
        second = asyncio.create_task(
            runner._enqueue_process_completion_notification("second", second_event)
        )
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        flush_tasks = set(runner._completion_notification_batch_flush_tasks)
        assert len(flush_tasks) == 2

        await runner._cancel_process_completion_batch_tasks()

        assert await asyncio.gather(first, second) == [False, False]
        assert all(task.cancelled() for task in flush_tasks)
        assert runner._completion_notification_batches == {}
        assert runner._completion_notification_batch_tasks == {}
        assert runner._completion_notification_batch_flush_tasks == set()
        assert runner._background_tasks == set()

    asyncio.run(_exercise())
    adapter.handle_message.assert_awaited_once()


# ---------------------------------------------------------------------------
# Async-delegation same-tick coalescing (#70300)
# ---------------------------------------------------------------------------


def _distinct_async_event(delegation_id, session_key="agent:main:telegram:dm:12345:678"):
    event = _async_event(delegation_id)
    event["session_key"] = session_key
    event["summary"] = f"Result for {delegation_id}"
    return event


def test_same_tick_async_batch_coalesces_into_one_turn_and_acks_all_rows(
    monkeypatch, isolated_registry,
):
    """Three same-session async completions in one drain -> one synthetic turn.

    All three durable delegation rows must be honestly acknowledged only
    after the single consolidated injection was accepted by the adapter.
    """
    from agent.subagents import background as async_delegation

    isolated = queue.Queue()
    monkeypatch.setattr(isolated_registry, "completion_queue", isolated)
    events = [_distinct_async_event(f"deleg_batch_{i}") for i in range(3)]
    for event in events:
        _persist_pending_completion(event)
        isolated.put(dict(event))

    adapter = SimpleNamespace(handle_message=AdmittingHandler())
    runner = _runner(adapter)
    _stop_after_sleeps(monkeypatch, runner, count=2)

    asyncio.run(runner._async_delegation_watcher(interval=0))

    adapter.handle_message.assert_awaited_once()
    delivered = adapter.handle_message.await_args.args[0]
    assert "3 background subagent delegations" in delivered.text
    for i in range(3):
        assert f"Result for deleg_batch_{i}" in delivered.text
    for event in events:
        row = async_delegation.get_durable_delegation(event["delegation_id"])
        assert row is not None
        assert row["delivery_state"] == "delivered"
    assert isolated.empty()


def test_same_tick_async_events_for_different_sessions_do_not_coalesce(
    monkeypatch, isolated_registry,
):
    isolated = queue.Queue()
    monkeypatch.setattr(isolated_registry, "completion_queue", isolated)
    isolated.put(_distinct_async_event("deleg_route_a"))
    isolated.put(_distinct_async_event(
        "deleg_route_b", session_key="agent:main:telegram:dm:99999:678",
    ))

    adapter = SimpleNamespace(handle_message=AdmittingHandler())
    runner = _runner(adapter)
    _stop_after_sleeps(monkeypatch, runner, count=2)

    asyncio.run(runner._async_delegation_watcher(interval=0))

    assert adapter.handle_message.await_count == 2
    texts = [call.args[0].text for call in adapter.handle_message.await_args_list]
    assert not any("background subagent delegations" in text for text in texts)
    assert any("deleg_route_a" in text for text in texts)
    assert any("deleg_route_b" in text for text in texts)


def test_single_async_event_latency_and_text_are_unchanged(
    monkeypatch, isolated_registry,
):
    """A lone completion keeps the plain per-event formatter output."""
    isolated = queue.Queue()
    monkeypatch.setattr(isolated_registry, "completion_queue", isolated)
    isolated.put(_distinct_async_event("deleg_single"))

    adapter = SimpleNamespace(handle_message=AdmittingHandler())
    runner = _runner(adapter)
    _stop_after_sleeps(monkeypatch, runner, count=2)

    asyncio.run(runner._async_delegation_watcher(interval=0))

    adapter.handle_message.assert_awaited_once()
    delivered = adapter.handle_message.await_args.args[0]
    assert "background subagent delegations" not in delivered.text
    assert "deleg_single" in delivered.text


def test_failed_coalesced_async_batch_releases_claims_and_retries(
    monkeypatch, isolated_registry,
):
    """A rejected consolidated injection leaves every durable row pending."""
    from agent.subagents import background as async_delegation

    isolated = queue.Queue()
    monkeypatch.setattr(isolated_registry, "completion_queue", isolated)
    events = [_distinct_async_event(f"deleg_retry_{i}") for i in range(2)]
    for event in events:
        _persist_pending_completion(event)
        isolated.put(dict(event))

    adapter = SimpleNamespace(
        handle_message=AdmittingHandler(side_effect=[RuntimeError("temporary"), None])
    )
    runner = _runner(adapter)
    _stop_after_sleeps(monkeypatch, runner, count=3, minutes_apart=True)

    asyncio.run(runner._async_delegation_watcher(interval=0))

    # First tick fails as one batch, second tick delivers the same batch.
    assert adapter.handle_message.await_count == 2
    for event in events:
        row = async_delegation.get_durable_delegation(event["delegation_id"])
        assert row is not None
        assert row["delivery_state"] == "delivered"
    assert isolated.empty()


def test_sibling_claimed_by_other_consumer_is_not_double_delivered(
    monkeypatch, isolated_registry,
):
    """A sibling owned elsewhere is excluded from the consolidated turn."""
    from agent.subagents import background as async_delegation

    isolated = queue.Queue()
    monkeypatch.setattr(isolated_registry, "completion_queue", isolated)
    events = [_distinct_async_event(f"deleg_owned_{i}") for i in range(2)]
    for event in events:
        _persist_pending_completion(event)
        isolated.put(dict(event))
    # Simulate another live consumer holding the second row's claim.
    assert async_delegation.claim_completion_delivery(
        events[1]["delegation_id"], "other-consumer:claim",
    )

    adapter = SimpleNamespace(handle_message=AdmittingHandler())
    runner = _runner(adapter)
    _stop_after_sleeps(monkeypatch, runner, count=2)

    asyncio.run(runner._async_delegation_watcher(interval=0))

    adapter.handle_message.assert_awaited_once()
    delivered = adapter.handle_message.await_args.args[0]
    assert "Result for deleg_owned_0" in delivered.text
    assert "Result for deleg_owned_1" not in delivered.text
    row = async_delegation.get_durable_delegation(events[1]["delegation_id"])
    assert row["delivery_state"] == "pending"


def test_async_delegation_ledger_io_stays_off_the_event_loop(
    monkeypatch, isolated_registry,
):
    """A same-session batch claims and acks every row from a worker thread.

    Each ledger op opens state.db under the process lock and waits out the busy
    timeout. On the gateway loop that freezes adapter heartbeats.
    """
    from agent.subagents import background as async_delegation

    on_loop = []

    def _watch(name, fn):
        def wrapped(*args, **kwargs):
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                pass
            else:
                on_loop.append(name)
            return fn(*args, **kwargs)
        return wrapped

    for name in (
        "claim_completion_delivery",
        "claim_event_delivery",
        "complete_completion_delivery",
        "defer_completion_delivery",
        "release_completion_delivery",
        "drop_completion_delivery",
    ):
        monkeypatch.setattr(async_delegation, name, _watch(name, getattr(async_delegation, name)))

    isolated = queue.Queue()
    monkeypatch.setattr(isolated_registry, "completion_queue", isolated)
    events = [_distinct_async_event(f"deleg_offloop_{i}") for i in range(3)]
    for event in events:
        _persist_pending_completion(event)
        isolated.put(dict(event))

    adapter = SimpleNamespace(handle_message=AdmittingHandler())
    runner = _runner(adapter)
    _stop_after_sleeps(monkeypatch, runner, count=2)

    asyncio.run(runner._async_delegation_watcher(interval=0))

    assert on_loop == []
    adapter.handle_message.assert_awaited_once()
    delivered = adapter.handle_message.await_args.args[0]
    assert "3 background subagent delegations" in delivered.text
    for event in events:
        assert f"Result for {event['delegation_id']}" in delivered.text
        row = async_delegation.get_durable_delegation(event["delegation_id"])
        assert row is not None
        assert row["delivery_state"] == "delivered"
    assert isolated.empty()


def test_sibling_claim_lock_defers_claimed_rows_for_retry(
    monkeypatch, isolated_registry,
):
    """A locked state.db on a later sibling must not leave earlier siblings claimed.

    The next watcher tick delivers the whole batch, every row ends delivered, and
    the rolled-back claim spends no delivery attempt.
    """
    import sqlite3

    from agent.subagents import background as async_delegation

    isolated = queue.Queue()
    monkeypatch.setattr(isolated_registry, "completion_queue", isolated)
    events = [_distinct_async_event(f"deleg_lock_{i}") for i in range(3)]
    for event in events:
        _persist_pending_completion(event)
        isolated.put(dict(event))

    real_claim = async_delegation.claim_event_delivery
    calls = {"n": 0}

    def claim_then_lock_once(evt, consumer):
        calls["n"] += 1
        if calls["n"] == 2:
            raise sqlite3.OperationalError("database is locked")
        return real_claim(evt, consumer)

    monkeypatch.setattr(async_delegation, "claim_event_delivery", claim_then_lock_once)

    adapter = SimpleNamespace(handle_message=AdmittingHandler())
    runner = _runner(adapter)
    _stop_after_sleeps(monkeypatch, runner, count=3, minutes_apart=True)

    asyncio.run(runner._async_delegation_watcher(interval=0))

    adapter.handle_message.assert_awaited_once()
    delivered = adapter.handle_message.await_args.args[0]
    assert "3 background subagent delegations" in delivered.text
    for event in events:
        assert f"Result for {event['delegation_id']}" in delivered.text
        row = async_delegation.get_durable_delegation(event["delegation_id"])
        assert row is not None
        assert row["delivery_state"] == "delivered"
        assert row["delivery_attempts"] == 1
    assert isolated.empty()


def test_cancel_during_off_loop_settle_leaves_no_row_claimed(isolated_registry):
    """Shutdown cancelling a failed batch mid-settle still settles every claim before it unwinds.

    Off the loop, the settle is an await a cancel can land in; an abandoned settle would leave the
    remaining rows claimed until their lease ends.
    """
    import threading

    from agent.subagents import background as async_delegation

    events = [_distinct_async_event(f"deleg_cancel_{i}") for i in range(3)]
    for event in events:
        _persist_pending_completion(event)
    settling, proceed = threading.Event(), threading.Event()
    real_release = async_delegation.release_completion_delivery

    def slow_release(delegation_id, claim_id):
        settling.set()
        proceed.wait(timeout=5)
        return real_release(delegation_id, claim_id)

    adapter = SimpleNamespace(handle_message=AdmittingHandler(side_effect=RuntimeError("temporary")))
    runner = _runner(adapter)

    async def _exercise():
        task = asyncio.create_task(runner._deliver_async_delegation_group([dict(e) for e in events]))
        await asyncio.to_thread(settling.wait, 5)
        task.cancel()
        for _ in range(3):
            await asyncio.sleep(0)
        proceed.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    with patch.object(async_delegation, "release_completion_delivery", slow_release):
        asyncio.run(_exercise())

    adapter.handle_message.assert_awaited_once()
    for event in events:
        assert async_delegation.claim_completion_delivery(event["delegation_id"], "next-consumer:claim")



def test_cancel_after_the_durable_claim_during_preflight_leaves_no_row_claimed(isolated_registry):
    """A cancel landing in the owner check, after the row is claimed, still settles that claim."""
    from agent.subagents import background as async_delegation

    event = _distinct_async_event("deleg_preflight_cancel")
    event["parent_session_id"] = "parent-session"
    _persist_pending_completion(event)
    adapter = SimpleNamespace(handle_message=AdmittingHandler())
    runner = _runner(adapter)
    runner._completion_delivery_ready = AsyncMock(return_value=True)
    runner._classify_completion_owner = AsyncMock(side_effect=asyncio.CancelledError)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(runner._deliver_completion_notification("result", dict(event)))

    runner._classify_completion_owner.assert_awaited_once()
    adapter.handle_message.assert_not_awaited()
    assert async_delegation.claim_completion_delivery(event["delegation_id"], "next-consumer:claim")



def test_a_cancelled_delivery_leaves_a_late_claim_to_its_defer(isolated_registry):
    """The caller's settle must not release a claim still in flight: that would spend the attempt
    the late defer refunds."""
    import threading

    from agent.subagents import background as async_delegation
    from gateway import run_notifications_ledger as ledger

    event = _distinct_async_event("deleg_inflight_claim")
    _persist_pending_completion(event)
    committed, unblock, deferred = threading.Event(), threading.Event(), threading.Event()
    real_claim = async_delegation.claim_completion_delivery

    def slow_claim(delegation_id, claim_id):
        claimed = real_claim(delegation_id, claim_id)  # committed, but the call has not returned yet
        committed.set()
        unblock.wait(10)
        return claimed

    adapter = SimpleNamespace(handle_message=AdmittingHandler())
    runner = _runner(adapter)
    real_settle = runner._settle_durable_claim

    def settle(operation, delegation_id, claim_id):
        result = real_settle(operation, delegation_id, claim_id)
        if operation == "defer" and delegation_id:
            deferred.set()
        return result

    runner._settle_durable_claim = settle

    async def cancelled_delivery():
        task = asyncio.create_task(runner._deliver_completion_notification("result", dict(event)))
        await asyncio.to_thread(committed.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    with patch.object(async_delegation, "claim_completion_delivery", slow_claim):
        asyncio.run(cancelled_delivery())
        unblock.set()
        assert deferred.wait(5)

    adapter.handle_message.assert_not_awaited()
    row = async_delegation.get_durable_delegation(event["delegation_id"])
    assert (row["delivery_state"], row["delivery_attempts"]) == ("pending", 0)


@pytest.mark.parametrize("source,local_ids,api_ids", [
    ("desktop", ["first", "second"], []),
    ("tui", ["local"], []),
    ("cli", ["local"], []),
    ("api_server", [], ["legacy"]),  # only a raw key
    ("desktop", ["local"], ["explicit"]),  # same key, different consumers
])
def test_raw_delegation_replay_leaves_local_results_for_their_consumer(
    tmp_path, monkeypatch, isolated_registry, source, local_ids, api_ids,
):
    """A messaging gateway sharing state.db must not acknowledge the local poller's work (#170202)."""
    from agent.subagents import background as ad
    from gateway.run_notifications_ledger import deliver_async_events
    from persistence.authority.coordination import DELEGATION_ORPHAN_STALE_SECONDS
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_read import transcript_rows
    from tests.fixtures.storage_seed import seed_session

    store = open_persistence(profile_scope(home=tmp_path))
    try:
        sid = seed_session(store, "raw-session", source)
        runner = _runner(None)
        runner.session_store.persistence = store
        runner.adapters = {Platform.API_SERVER: SimpleNamespace(
            supports_async_delivery=False, _ensure_store=lambda: store, _store_beside=lambda db: db)}
        ids = local_ids + api_ids
        for delegation_id in ids:
            event = _distinct_async_event(delegation_id, sid)
            event.update(parent_session_id=sid, dispatched_at=time.time(), completed_at=time.time())
            if delegation_id == "explicit":
                event["origin_session_id"] = sid
            ad._persist_dispatch(event)
            ad._persist_completion(event, {"summary": event["summary"]})
        offered = queue.Queue()
        assert ad.restore_undelivered_completions(offered) == len(ids)
        group = [offered.get_nowait() for _ in ids]
        asyncio.run(deliver_async_events(runner, group, isolated_registry, time.monotonic))

        assert isolated_registry.completion_queue.empty()
        rows = transcript_rows(store, sid)
        assert [r["display_kind"] for r in rows] == ["async_delegation_complete"] * len(api_ids)
        for delegation_id in ids:
            row = ad.get_durable_delegation(delegation_id)
            expected = ("pending", 0) if delegation_id in local_ids else ("delivered", 1)
            assert (row["delivery_state"], row["delivery_attempts"]) == expected
        # The next orphan sweep can offer each returned result to the local poller exactly once.
        monkeypatch.setattr(ad, "_owner_liveness", lambda: lambda pid, started: False)
        now = time.time() + DELEGATION_ORPHAN_STALE_SECONDS + 1
        assert ad.sweep_orphaned_completions(offered, now=now) == len(local_ids)
        while not offered.empty():
            evt = offered.get_nowait()
            assert evt["delegation_id"] in local_ids
            claim = ad.claim_event_delivery(evt, "tui")
            assert claim
            ad.complete_event_delivery(evt, claim)
            assert ad.claim_event_delivery(evt, "tui") is None
    finally:
        store.close()


@pytest.mark.parametrize("unavailable", ["raw_adapter", "transport", "owner_db", "api_db"])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_unavailable_delivery_preserves_budget_across_restarts(tmp_path, unavailable, batch_size):
    """Unavailable owners/transports cannot consume any sibling's durable attempts."""
    from tests.fixtures.storage_read import transcript_rows
    from tests.fixtures.storage_seed import seed_session
    from agent.subagents import background as async_delegation

    events = [_async_event(f"deleg_unavailable_{i}") for i in range(batch_size)]
    raw = unavailable in {"raw_adapter", "api_db"}
    for event in events:
        if raw:
            event["session_key"] = "opaque-client-session"
        if unavailable == "owner_db":
            event["parent_session_id"] = "parent-session"
        _persist_pending_completion(event)

    adapter = SimpleNamespace(handle_message=AdmittingHandler())
    api = SimpleNamespace(supports_async_delivery=False, _ensure_store=lambda: None)
    for _restart in range(3):
        runner = _runner(adapter)
        runner.adapters = {Platform.API_SERVER: api} if unavailable == "api_db" else {}
        if unavailable == "owner_db":
            runner.adapters = {Platform.TELEGRAM: adapter}
        assert asyncio.run(runner._deliver_async_delegation_group(events)) is False
        for event in events:
            row = async_delegation.get_durable_delegation(event["delegation_id"])
            assert (row["delivery_state"], row["delivery_attempts"]) == ("pending", 0)

    from persistence_assembly import open_persistence, profile_scope
    runner = _runner(adapter)
    store = open_persistence(profile_scope(home=tmp_path / "owner"))
    try:
        if raw:
            seed_session(store, "opaque-client-session", "api_server")
            api._ensure_store, api._store_beside = (lambda: store), (lambda _db: store)
            runner.adapters = {Platform.API_SERVER: api}
        if unavailable == "owner_db":
            live = SimpleNamespace(ended_at=None, end_reason=None, source=None, created_source=None, model_config={})
            runner.session_store.persistence = SimpleNamespace(
                aio=SimpleNamespace(sessions=SimpleNamespace(get=AsyncMock(return_value=live))))
        assert asyncio.run(runner._deliver_async_delegation_group(events)) is True
        for event in events:
            row = async_delegation.get_durable_delegation(event["delegation_id"])
            assert (row["delivery_state"], row["delivery_attempts"]) == ("delivered", 1)
        if raw:
            rows = transcript_rows(store, "opaque-client-session")
            assert len(rows) == 1
            assert rows[0]["display_kind"] == "async_delegation_complete"
            adapter.handle_message.assert_not_awaited()
        else:
            adapter.handle_message.assert_awaited_once()
    finally:
        store.close()


@pytest.mark.parametrize("available", [False, True])
def test_completion_profile_transport_never_falls_back(monkeypatch, isolated_registry, available):
    primary = SimpleNamespace(handle_message=AdmittingHandler(), send=AsyncMock())
    secondary = SimpleNamespace(handle_message=AdmittingHandler(), send=AsyncMock())
    runner = _runner(primary)
    runner._profile_adapters = {"research": {Platform.TELEGRAM: secondary}} if available else {}
    evt = dict(_completion_event(started_at=1), session_key="agent:research:telegram:dm:12345")
    result = asyncio.run(runner._inject_watch_notification("private result", evt))
    assert result is available
    asyncio.run(runner._send_watcher_message("telegram", "12345", None, "raw result", evt))
    primary.send.assert_not_awaited()
    assert secondary.send.await_count == int(available)
    primary.handle_message.assert_not_awaited()
    assert secondary.handle_message.await_count == int(available)
    if available:
        assert secondary.handle_message.await_args.args[0].source.profile == "research"


@pytest.mark.parametrize("event_type", ["watch_match", "watch_disabled"])
@pytest.mark.parametrize("mode", ["concise", "off"])
def test_idle_watch_drain_respects_notify_mode(monkeypatch, isolated_registry, event_type, mode):
    adapter = SimpleNamespace(handle_message=AdmittingHandler())
    runner = _runner(adapter)
    runner._load_background_notifications_mode = lambda: mode
    evt = dict(_completion_event(started_at=1), type=event_type,
               pattern="READY", output="READY", message="Watch patterns disabled")
    isolated_registry.completion_queue.put(evt)
    _stop_after_sleeps(monkeypatch, runner, count=2)
    asyncio.run(runner._async_delegation_watcher(interval=0))
    assert adapter.handle_message.await_count == (0 if mode == "off" else 1)
    assert isolated_registry.completion_queue.empty()


def test_watch_drain_retries_transport_failure(monkeypatch, isolated_registry):
    adapter = SimpleNamespace(handle_message=AdmittingHandler(side_effect=[RuntimeError("offline"), None]))
    runner = _runner(adapter)
    runner._load_background_notifications_mode = lambda: "concise"
    evt = dict(_completion_event(started_at=1), type="watch_match", pattern="READY", output="READY")
    isolated_registry.completion_queue.put(evt)
    _stop_after_sleeps(monkeypatch, runner, count=3)
    # The refused event backs off (#140899): each watcher tick is a minute later, so the retry is due.
    clock = install_module_clock(monkeypatch, run_notifications)
    bounded_sleep = asyncio.sleep

    async def minute_later(delay):
        clock.now += 60
        await bounded_sleep(delay)
    monkeypatch.setattr(asyncio, "sleep", minute_later)
    asyncio.run(runner._async_delegation_watcher(interval=0))
    assert adapter.handle_message.await_count == 2
    assert isolated_registry.completion_queue.empty()
