"""A pending restart-when-idle holds every new kanban spawn.

``hermes gateway restart`` (SIGUSR1) puts the gateway in restart-when-idle. Before this fix the
embedded dispatcher kept ticking and spawning managed workers into it (1 -> 5 live workers in
30 min on a busy board), so the gateway never went idle and the restart only happened when it was
forced, interrupting every one of those workers.

The behaviour under test: while a restart waits for idle, ready cards stay ready (no claim, no
spawn); the one live worker finishes, the gateway goes idle and the restart fires; the dispatcher
spawns again only in the next gateway.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def board(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    monkeypatch.setenv("HERMES_KANBAN_DISPATCH_IN_GATEWAY", "1")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    from hermes_cli import profiles
    monkeypatch.setattr(profiles, "profile_exists", lambda name: True)
    monkeypatch.setattr(kbd, "_memory_pressure_level", lambda: "ok")
    kb.init_db()
    conn = kbc.connect()
    live = kb.create_task(conn, title="live worker", assignee="worker")
    kb.claim_task(conn, live)
    ready = [kb.create_task(conn, title=f"ready {i}", assignee="worker") for i in range(3)]
    conn.close()
    return live, ready


def _statuses(ids):
    conn = kbc.connect()
    try:
        return {tid: kb.get_task(conn, tid).status for tid in ids}
    finally:
        conn.close()


class _Runner:
    """The slice of GatewayRunner the dispatcher watcher and the restart wait read."""

    def __init__(self):
        from gateway.run import GatewayRunner
        self._cls = GatewayRunner
        self._running = True
        self._restart_requested = False
        self._draining = False
        self.live_workers = 1  # the one managed worker already running when the restart lands

    def __getattr__(self, name):
        # Borrow the real mixin methods (watcher, lock helpers, hold predicate) unbound.
        attr = getattr(self._cls, name)
        return attr.__get__(self, type(self)) if callable(attr) else attr


def _run_watcher(runner, monkeypatch, *, ticks: int, on_tick=None):
    """Drive the REAL embedded dispatcher watcher for ``ticks`` ticks, threads inlined."""
    import hermes_cli.config as cfg
    import gateway.kanban_watchers as kw

    monkeypatch.setattr(cfg, "load_config", lambda: {"kanban": {
        "dispatch_in_gateway": True, "dispatch_interval_seconds": 1, "auto_decompose": False}})
    spawned: list[str] = []

    def _spawn(task, workspace, *, board=None):
        spawned.append(task.id)
        runner.live_workers += 1

    monkeypatch.setattr(kbd, "_default_spawn", _spawn)
    count = {"tick": 0}

    async def _inline(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    async def _no_sleep(_s):
        return None

    async def _between(self, _interval):
        count["tick"] += 1
        if on_tick:
            on_tick(count["tick"])
        if count["tick"] >= ticks:
            self._running = False
        await asyncio.sleep(0)

    monkeypatch.setattr(kw, "_to_thread_process_service", _inline)
    monkeypatch.setattr(kw.asyncio, "sleep", _no_sleep)
    monkeypatch.setattr(type(runner), "_sleep_between_ticks", _between, raising=False)
    asyncio.run(runner._kanban_dispatcher_watcher())
    return spawned


def test_no_spawn_while_a_restart_waits_for_idle(board, monkeypatch):
    _live, ready = board
    runner = _Runner()
    runner._restart_requested = True  # SIGUSR1 landed; restart-when-idle is waiting
    spawned = _run_watcher(runner, monkeypatch, ticks=5)
    assert spawned == []
    assert set(_statuses(ready).values()) == {"ready"}
    assert runner.live_workers == 1


def test_the_same_tick_spawns_when_no_restart_is_pending(board, monkeypatch):
    """Control: the hold is the restart, not the fixture (the dispatcher does spawn here)."""
    _live, ready = board
    runner = _Runner()
    spawned = _run_watcher(runner, monkeypatch, ticks=1)
    assert sorted(spawned) == sorted(ready)


def test_restart_fires_once_the_live_worker_exits(board, monkeypatch):
    """The failure shape end to end: restart requested with 1 live worker + 3 ready cards.
    The watcher ticks while the restart waits; the worker exits on tick 3; the wait sees idle."""
    from gateway import restart_when_idle as rwi

    _live, ready = board
    runner = _Runner()
    runner._restart_requested = True

    def _worker_exits(tick):
        if tick == 3:
            runner.live_workers -= 1

    spawned = _run_watcher(runner, monkeypatch, ticks=6, on_tick=_worker_exits)
    assert spawned == []
    # The real restart wait: no live work and no background units left, so it returns idle (True)
    # instead of waiting for a force.
    runner._awaitable_work_count = lambda: runner.live_workers
    runner._describe_active_work = list
    runner._scale_to_zero_status = lambda *a, **k: None
    runner._restart_after_turn_timeout = 0.0
    monkeypatch.setattr(rwi, "background_units", lambda _r: [])
    assert asyncio.run(asyncio.wait_for(rwi.await_idle(runner), timeout=2.0)) is True
    assert set(_statuses(ready).values()) == {"ready"}


def test_no_spawn_while_an_update_owns_the_install(board, monkeypatch):
    """Workers spawned while ``hermes update`` holds the install meet an owner answering
    ``Gateway draining: update_paused`` and die of it. The hold covers that window too."""
    import hermes_cli.update_lock as ul

    _live, ready = board
    runner = _Runner()
    monkeypatch.setattr(ul, "update_in_progress", lambda *a, **k: True)
    assert _run_watcher(runner, monkeypatch, ticks=3) == []
    assert set(_statuses(ready).values()) == {"ready"}


def test_unreadable_update_marker_does_not_stop_the_dispatcher(board, monkeypatch):
    import hermes_cli.update_lock as ul

    _live, ready = board
    runner = _Runner()

    def _boom(*a, **k):
        raise OSError("marker unreadable")

    monkeypatch.setattr(ul, "update_in_progress", _boom)
    assert sorted(_run_watcher(runner, monkeypatch, ticks=1)) == sorted(ready)
