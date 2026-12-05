"""Health telemetry must not call a capped board a stuck dispatcher.

``ready_nonempty`` only knows whether a ready card maps to a real profile; it
is blind to the concurrency cap. So a board whose cap is full looks exactly
like a board with a broken profile — the warning fires with no reason
attached. With ``DispatchResult.slot_wait`` the watcher can tell them apart:
a capped board is waiting for a slot, not stuck.
"""
from __future__ import annotations

import asyncio
import logging

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_dispatch as kbd


class _FakeDispatcher:
    """Stand-in for ``_KanbanDispatcher``: fixed per-tick results and a ready
    queue that never empties (so ``ready_pending`` is always True)."""

    def __init__(self, results, ready_pending: bool = True) -> None:
        self._results = results
        self._ready_pending = ready_pending

    def tick_once(self):
        return list(self._results)

    def ready_nonempty(self):
        return self._ready_pending

    def auto_decompose_tick(self, _per_tick):
        return 0

    def refresh_caps(self, _load_config):
        """No-op: the live-cap re-read is not what these tests exercise."""


async def _immediate(func, *args, **kwargs):
    """``_to_thread_process_service`` without the thread hop."""
    return func(*args, **kwargs)


def _run_watcher(monkeypatch, results, caplog, *, ready_pending: bool = True):
    """Drive ``_kanban_dispatcher_watcher`` for enough ticks to cross
    ``_HEALTH_WINDOW`` (6) and collect the warning records."""
    import gateway.kanban_watchers as gw
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner._running = True

    # ⚠️ Patch the IMPORTER's module globals (gateway.kanban_watchers), NOT
    # the source modules (gateway.kanban_watchers_common / _dispatcher):
    # `from X import name` binds at import time, so patching X.name later has
    # no effect on the importer. Verified by probe.
    monkeypatch.setattr(gw, "_kanban_dispatch_allowed", lambda: True)
    monkeypatch.setattr(gw, "_resolve_auto_decompose_settings", lambda _load: (False, 3))
    monkeypatch.setattr(gw, "_to_thread_process_service", _immediate)
    monkeypatch.setattr(
        gw, "_KanbanDispatcher",
        lambda _kb, _settings: _FakeDispatcher(results, ready_pending),
    )
    # Mirror the REAL _log_spawn_results: it returns True iff some board
    # spawned. A constant-False stub would make the "spawned board" case look
    # like "no spawn" and break the bad_ticks arithmetic (the stuck warning
    # would fire where it must not).
    def _fake_log_spawn_results(results):
        return any(
            getattr(res, "spawned", None)
            for _slug, res in (results or [])
        )

    monkeypatch.setattr(gw, "_log_spawn_results", _fake_log_spawn_results)

    # The boot mock MUST return the real kanban_db module: the watcher calls
    # _resolve_dispatcher_settings(kanban_cfg, _kb), which reads
    # kb.DEFAULT_FAILURE_LIMIT (kanban_watchers_dispatcher.py L74).
    monkeypatch.setattr(
        GatewayRunner, "_kanban_dispatcher_boot",
        lambda self: (lambda: {}, kb, {"dispatch_interval_seconds": 1}),
    )

    # The watcher reaps this process's zombies on every tick; stub it out so
    # the test never touches real child processes.
    monkeypatch.setattr(kbd, "reap_worker_zombies", lambda: [])

    # Derive the tick budget from the watcher's own window instead of
    # hardcoding a sleep count: sleep #1 is the 5s boot delay, then one sleep
    # per tick (interval=1 -> _sleep_between_ticks sleeps in 1s slices), so
    # N sleeps == N-1 ticks.
    tick_budget = gw._HEALTH_WINDOW + 3  # window + boot slack
    sleeps = {"n": 0}

    async def _sleep(_delay):
        sleeps["n"] += 1
        if sleeps["n"] >= tick_budget:
            runner._running = False

    # `gateway/kanban_watchers.py` uses a module-level `import asyncio`
    # (L13) => patching asyncio.sleep (an attribute lookup at call time)
    # reaches it. asyncio.run()/wait_for() do not call asyncio.sleep.
    monkeypatch.setattr("asyncio.sleep", _sleep)

    with caplog.at_level(logging.INFO, logger="gateway.run"):
        asyncio.run(asyncio.wait_for(runner._kanban_dispatcher_watcher(), timeout=10.0))
    return caplog.records


def test_capped_board_does_not_raise_stuck_warning(monkeypatch, caplog):
    """A board waiting for a concurrency slot is NOT a stuck dispatcher."""
    results = [("default", kbd.DispatchResult(slot_wait="max_in_progress:3/running:3"))]

    records = _run_watcher(monkeypatch, results, caplog)

    stuck = [r.getMessage() for r in records if "dispatcher stuck" in r.getMessage()]
    assert stuck == []


def test_capped_board_says_it_is_waiting_for_a_free_slot(monkeypatch, caplog):
    """The log must state the dispatcher is waiting for a free slot."""
    results = [("default", kbd.DispatchResult(slot_wait="max_in_progress:3/running:3"))]

    records = _run_watcher(monkeypatch, results, caplog)

    waiting = [r.getMessage() for r in records if "waiting for a free slot" in r.getMessage()]
    assert waiting, "a capped board must be reported as waiting for a free slot"
    assert not any("dispatcher stuck" in r.getMessage() for r in records)


def test_wait_line_names_the_cap_that_is_full(monkeypatch, caplog):
    """The wait line must say WHICH limit was hit, not just "a cap"."""
    results = [("default", kbd.DispatchResult(slot_wait="max_in_progress:3/running:3"))]

    records = _run_watcher(monkeypatch, results, caplog)

    waiting = [r.getMessage() for r in records if "waiting for a free slot" in r.getMessage()]
    assert waiting
    assert any("max_in_progress:3/running:3" in m for m in waiting)


def test_wait_line_aggregates_multiple_capped_boards(monkeypatch, caplog):
    """Two capped boards -> ONE line that names both caps."""
    results = [
        ("alpha", kbd.DispatchResult(slot_wait="max_in_progress:3/running:3")),
        ("beta", kbd.DispatchResult(slot_wait="max_spawn:2/running:2")),
    ]

    records = _run_watcher(monkeypatch, results, caplog)

    waiting = [r.getMessage() for r in records if "waiting for a free slot" in r.getMessage()]
    assert len(waiting) == 1, "the wait must be reported once, not once per board"
    assert "max_in_progress:3/running:3" in waiting[0]
    assert "max_spawn:2/running:2" in waiting[0]


def test_spawned_board_is_not_stuck(monkeypatch, caplog):
    """A board that actually spawned is never 'stuck' either."""
    results = [("default", kbd.DispatchResult(spawned=[("t1", "alice", "/tmp/ws")]))]

    records = _run_watcher(monkeypatch, results, caplog)

    stuck = [r.getMessage() for r in records if "dispatcher stuck" in r.getMessage()]
    assert stuck == []


def test_broken_profile_still_raises_stuck_warning(monkeypatch, caplog):
    """The regression guard: a genuinely stuck dispatcher still warns."""
    results = [("default", kbd.DispatchResult())]  # no spawn, no slot_wait

    records = _run_watcher(monkeypatch, results, caplog)

    stuck = [r.getMessage() for r in records if "dispatcher stuck" in r.getMessage()]
    assert stuck, "a board with ready work and no spawn reason must still warn"
    assert not any("waiting for a free slot" in r.getMessage() for r in records), (
        "a genuinely stuck dispatcher must not be reported as waiting for a slot"
    )


def test_real_fault_still_warns_even_when_another_board_waits(monkeypatch, caplog):
    """A capped board must not mask a real fault on another board."""
    results = [
        ("alpha", kbd.DispatchResult(slot_wait="max_in_progress:3/running:3")),
        ("beta", kbd.DispatchResult(respawn_guarded=[("t2", "blocker_auth")])),
    ]

    records = _run_watcher(monkeypatch, results, caplog)

    stuck = [r.getMessage() for r in records if "dispatcher stuck" in r.getMessage()]
    assert stuck, "a real fault must still be reported"
    assert any("waiting_for_slot=" in m for m in stuck), (
        "the warning must also say which board was waiting for a slot"
    )


def test_idle_capped_board_does_not_claim_ready_tasks_are_queued(monkeypatch, caplog):
    """A full cap on an idle board holds nothing back — say nothing."""
    results = [("default", kbd.DispatchResult(slot_wait="max_in_progress:3/running:3"))]

    records = _run_watcher(monkeypatch, results, caplog, ready_pending=False)

    assert not any("waiting for a free slot" in r.getMessage() for r in records), (
        "an idle capped board must not claim ready tasks are queued"
    )
    assert not any("dispatcher stuck" in r.getMessage() for r in records)


def test_long_wait_is_throttled_to_one_line_per_window(monkeypatch, caplog):
    """A cap that stays full for many ticks logs once, not once per tick."""
    import gateway.kanban_watchers as gw
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner._running = True

    monkeypatch.setattr(gw, "_kanban_dispatch_allowed", lambda: True)
    monkeypatch.setattr(gw, "_resolve_auto_decompose_settings", lambda _load: (False, 3))
    monkeypatch.setattr(gw, "_to_thread_process_service", _immediate)
    monkeypatch.setattr(kbd, "reap_worker_zombies", lambda: [])
    monkeypatch.setattr(
        GatewayRunner, "_kanban_dispatcher_boot",
        lambda self: (lambda: {}, kb, {"dispatch_interval_seconds": 1}),
    )
    monkeypatch.setattr(
        gw, "_KanbanDispatcher",
        lambda _kb, _settings: _FakeDispatcher(
            [("default", kbd.DispatchResult(slot_wait="max_in_progress:3/running:3"))]
        ),
    )

    def _fake_log_spawn_results(results):
        return any(getattr(res, "spawned", None) for _slug, res in (results or []))

    monkeypatch.setattr(gw, "_log_spawn_results", _fake_log_spawn_results)

    # A clock that never advances past the throttle window: the first wait
    # line is emitted, every later tick is throttled away.
    clock = {"now": 1_000_000}

    def _fake_time():
        return clock["now"]

    monkeypatch.setattr(gw.time, "time", _fake_time)

    sleeps = {"n": 0}

    async def _sleep(_delay):
        sleeps["n"] += 1
        if sleeps["n"] >= gw._HEALTH_WINDOW + 8:
            runner._running = False

    monkeypatch.setattr("asyncio.sleep", _sleep)

    with caplog.at_level(logging.INFO, logger="gateway.run"):
        asyncio.run(asyncio.wait_for(runner._kanban_dispatcher_watcher(), timeout=10.0))

    messages = [r.getMessage() for r in caplog.records]
    waiting = [m for m in messages if "waiting for a free slot" in m]
    assert len(waiting) == 1, (
        f"a long wait must be throttled to one line, got {len(waiting)}"
    )
    assert "1 consecutive tick" in waiting[0], (
        "the line must report how many consecutive ticks have been waiting"
    )


def test_wait_counter_grows_across_ticks(monkeypatch, caplog):
    """The reported count is the number of consecutive waiting ticks."""
    import gateway.kanban_watchers as gw
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner._running = True

    monkeypatch.setattr(gw, "_kanban_dispatch_allowed", lambda: True)
    monkeypatch.setattr(gw, "_resolve_auto_decompose_settings", lambda _load: (False, 3))
    monkeypatch.setattr(gw, "_to_thread_process_service", _immediate)
    monkeypatch.setattr(kbd, "reap_worker_zombies", lambda: [])
    monkeypatch.setattr(
        GatewayRunner, "_kanban_dispatcher_boot",
        lambda self: (lambda: {}, kb, {"dispatch_interval_seconds": 1}),
    )
    monkeypatch.setattr(
        gw, "_KanbanDispatcher",
        lambda _kb, _settings: _FakeDispatcher(
            [("default", kbd.DispatchResult(slot_wait="max_in_progress:3/running:3"))]
        ),
    )

    def _fake_log_spawn_results(results):
        return any(getattr(res, "spawned", None) for _slug, res in (results or []))

    monkeypatch.setattr(gw, "_log_spawn_results", _fake_log_spawn_results)

    # The clock advances past the throttle window on every tick, so each tick
    # logs and the counter must keep climbing.
    clock = {"now": 1_000_000}

    def _fake_time():
        clock["now"] += 400
        return clock["now"]

    monkeypatch.setattr(gw.time, "time", _fake_time)

    sleeps = {"n": 0}

    async def _sleep(_delay):
        sleeps["n"] += 1
        if sleeps["n"] >= 4:
            runner._running = False

    monkeypatch.setattr("asyncio.sleep", _sleep)

    with caplog.at_level(logging.INFO, logger="gateway.run"):
        asyncio.run(asyncio.wait_for(runner._kanban_dispatcher_watcher(), timeout=10.0))

    messages = [r.getMessage() for r in caplog.records]
    waiting = [m for m in messages if "waiting for a free slot" in m]
    assert len(waiting) >= 2, "each tick past the throttle window must log"
    assert "1 consecutive tick" in waiting[0]
    assert "2 consecutive tick" in waiting[1], (
        "the counter must count consecutive waiting ticks, not always 1"
    )


def test_failed_tick_does_not_carry_a_stale_wait_verdict(monkeypatch, caplog):
    """A tick that raises must not keep logging the previous tick's wait.

    The verdict is per-tick evidence: a tick that blew up before the dispatch
    result was known observed no cap at all, so it must not claim the
    dispatcher is waiting for a slot.
    """
    import gateway.kanban_watchers as gw
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner._running = True

    monkeypatch.setattr(gw, "_kanban_dispatch_allowed", lambda: True)
    monkeypatch.setattr(gw, "_resolve_auto_decompose_settings", lambda _load: (False, 3))
    monkeypatch.setattr(gw, "_to_thread_process_service", _immediate)
    monkeypatch.setattr(kbd, "reap_worker_zombies", lambda: [])
    monkeypatch.setattr(
        GatewayRunner, "_kanban_dispatcher_boot",
        lambda self: (lambda: {}, kb, {"dispatch_interval_seconds": 1}),
    )

    class _FlakyDispatcher:
        """First tick reports a capped board; every later tick raises."""

        def __init__(self):
            self.calls = 0

        def tick_once(self):
            self.calls += 1
            if self.calls == 1:
                return [("default", kbd.DispatchResult(slot_wait="max_in_progress:3/running:3"))]
            raise RuntimeError("tick exploded")

        def ready_nonempty(self):
            return True

        def auto_decompose_tick(self, _per_tick):
            return 0

        def refresh_caps(self, _load_config):
            """No-op: the live-cap re-read is not what these tests exercise."""

    monkeypatch.setattr(gw, "_KanbanDispatcher", lambda _kb, _settings: _FlakyDispatcher())

    def _fake_log_spawn_results(results):
        return any(getattr(res, "spawned", None) for _slug, res in (results or []))

    monkeypatch.setattr(gw, "_log_spawn_results", _fake_log_spawn_results)

    # A fake clock that jumps past the 5-minute throttle window on every tick:
    # without it the throttle would hide a stale-verdict regression and this
    # test would pass vacuously.
    clock = {"now": 1_000_000}

    def _fake_time():
        clock["now"] += 400
        return clock["now"]

    monkeypatch.setattr(gw.time, "time", _fake_time)

    sleeps = {"n": 0}

    async def _sleep(_delay):
        sleeps["n"] += 1
        if sleeps["n"] >= gw._HEALTH_WINDOW + 3:
            runner._running = False

    monkeypatch.setattr("asyncio.sleep", _sleep)

    with caplog.at_level(logging.INFO, logger="gateway.run"):
        asyncio.run(asyncio.wait_for(runner._kanban_dispatcher_watcher(), timeout=10.0))

    messages = [r.getMessage() for r in caplog.records]
    waiting = [m for m in messages if "waiting for a free slot" in m]
    # Exactly one line: the first (real) capped tick. A tick that raises
    # before the dispatch result is known observed no cap at all, so it must
    # not claim the dispatcher is waiting for a slot.
    #
    # The reset of the per-tick verdict is defensive: the raising tick
    # unwinds out of the try block before the verdict is read, so the stale
    # value is never consumed. This test pins the observable behaviour (one
    # wait line, no more), not the presence of the reset statement.
    assert len(waiting) == 1, (
        "a failed tick must not keep claiming the dispatcher waits for a slot"
    )
    assert sleeps["n"] >= 2, "the watcher must have run more than one tick"
