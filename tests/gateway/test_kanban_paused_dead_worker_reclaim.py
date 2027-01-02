"""Dead workers are still reclaimed while `hermes pause` (ESTOP) holds kanban dispatch.

The ESTOP gate skipped the whole dispatcher tick, and ``dispatch_once`` owns every reclaim sweep,
so a worker that died mid-pause (an OOM-killed worker scope; or the worker that engaged the pause
itself) kept its card ``running`` for as long as the pause lasted -- 11.7 h in the field, until an
operator reset it by hand. Paused ticks now run only the non-signalling dead-worker sweeps; nothing
is promoted, spawned, or killed.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import time
from pathlib import Path

import pytest

from agent import estop
from agent import secret_scope as ss
from gateway import kanban_watchers_dispatcher as kwd
from gateway.kanban_watchers_common import _to_thread_process_service
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.kanban_owner_recovery import owner_reclaim_blocked
from hermes_cli.plugins import get_plugin_manager


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    estop._logged_components.clear()
    return home


def _dispatcher(reconcile_orphans: bool = True) -> kwd._KanbanDispatcher:
    settings = kwd._DispatcherSettings(60.0, None, None, 2, 14400, reconcile_orphans, None, None)
    return kwd._KanbanDispatcher(kb, settings)


def _running_task(conn, title: str, pid: int) -> str:
    tid = kb.create_task(conn, title=title, assignee="w")
    kb.claim_task(conn, tid)
    kbd._set_worker_pid(conn, tid, pid)
    # Past the launch grace window, like a worker that ran for a while before it died.
    conn.execute("UPDATE tasks SET started_at = started_at - 9999 WHERE id=?", (tid,))
    conn.execute("UPDATE task_runs SET started_at = started_at - 9999 WHERE task_id=?", (tid,))
    conn.commit()
    return tid


def _status(conn, tid: str) -> str:
    return conn.execute("SELECT status FROM tasks WHERE id=?", (tid,)).fetchone()["status"]


def _unresolved_owner_receipt(conn, tid: str, ledger: Path) -> None:
    """Record a real ``owner_admitted`` receipt whose admission ledger cannot be read.

    A receipt the reclaim gate reads as ``unknown``: an attempt that may still be executing,
    while the worker pid recorded for the run is already dead.
    """
    run_id = conn.execute("SELECT current_run_id FROM tasks WHERE id=?", (tid,)).fetchone()[0]
    conn.execute(
        "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) VALUES (?, ?, ?, ?, ?)",
        (tid, run_id, "owner_admitted", json.dumps({
            "db": str(ledger), "session_id": "sess-1", "pid": os.getpid(),
            "request_id": f'kanban:["default","{tid}",1]',
        }), int(time.time())),
    )
    conn.commit()


def _orphaned_running_task(conn, title: str) -> str:
    """A ``running`` card with no claim bookkeeping at all (``reconcile_orphaned_running``'s shape)."""
    tid = kb.create_task(conn, title=title, assignee="w")
    conn.execute(
        "UPDATE tasks SET status = 'running', claim_lock = NULL, claim_expires = NULL, "
        "worker_pid = NULL WHERE id = ?", (tid,),
    )
    conn.commit()
    return tid


@pytest.mark.platforms("posix")
def test_paused_sweep_releases_dead_worker_and_leaves_live_one(kanban_home):
    dead = subprocess.Popen(["true"])
    dead.wait()
    live = subprocess.Popen(["sleep", "30"])
    try:
        with kbc.connect() as conn:
            dead_tid = _running_task(conn, "oom-killed mid-pause", dead.pid)
            live_tid = _running_task(conn, "still working", live.pid)
            waiting_tid = kb.create_task(conn, title="queued", assignee="w")
            kbd._record_worker_exit(dead.pid, 9)  # SIGKILL, as the OOM killer delivers

        estop.engage(reason="update window")
        released = dict(_dispatcher().paused_reclaim())

        assert released == {"default": [dead_tid]}
        with kbc.connect() as conn:
            assert _status(conn, dead_tid) == "ready"
            assert _status(conn, live_tid) == "running", "a live worker must never be touched"
            assert _status(conn, waiting_tid) == "ready"
            run = conn.execute(
                "SELECT outcome, ended_at FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1",
                (dead_tid,),
            ).fetchone()
            assert run["outcome"] == "crashed" and run["ended_at"] is not None
            # Paused means nothing new starts: the released card is not re-claimed this tick.
            assert conn.execute(
                "SELECT COUNT(*) FROM task_runs WHERE task_id=?", (dead_tid,)
            ).fetchone()[0] == 1
    finally:
        live.kill()
        live.wait()


@pytest.mark.platforms("posix")
def test_paused_sweep_worker_exit_hook_reads_launch_profile_secrets_under_multiplex(kanban_home, monkeypatch):
    """The sweep runs in a fresh Context: a worker-exit subscriber still resolves profile secrets."""
    (kanban_home / ".env").write_text("SOME_KEY=launch-profile-value\n", encoding="utf-8")
    dead = subprocess.Popen(["true"])
    dead.wait()
    with kbc.connect() as conn:
        _running_task(conn, "dead", dead.pid)
    seen: dict[str, object] = {}

    def _read_secret_in_hook(**_kwargs):
        try:
            seen["value"] = ss.get_secret("SOME_KEY")
        except ss.UnscopedSecretError as exc:
            seen["value"] = exc

    manager = get_plugin_manager()
    monkeypatch.setattr(
        manager, "_hooks", {**manager._hooks, "on_kanban_worker_exited": [_read_secret_in_hook]}
    )
    ss.set_multiplex_active(True)
    try:
        # Same hop the gateway uses: no inherited per-turn scope.
        asyncio.run(_to_thread_process_service(_dispatcher().paused_reclaim_for_board, "default"))
    finally:
        ss.set_multiplex_active(False)

    assert seen.get("value") == "launch-profile-value", seen.get("value")
    assert ss.current_secret_scope() is None


@pytest.mark.platforms("posix")
def test_paused_sweep_lists_a_breaker_tripped_card_once(kanban_home):
    dead = subprocess.Popen(["true"])
    dead.wait()
    with kbc.connect() as conn:
        tid = _running_task(conn, "out of retries", dead.pid)
        conn.execute("UPDATE tasks SET max_retries = 1 WHERE id=?", (tid,))
        conn.commit()

    assert _dispatcher().paused_reclaim_for_board("default") == [tid]
    with kbc.connect() as conn:
        assert _status(conn, tid) == "blocked", "the breaker must have tripped for this to bite"


@pytest.mark.platforms("posix")
def test_paused_sweep_skips_when_board_tick_lock_is_held(kanban_home):
    dead = subprocess.Popen(["true"])
    dead.wait()
    with kbc.connect() as conn:
        tid = _running_task(conn, "dead", dead.pid)

    with kbc._dispatch_tick_lock(kb.kanban_db_path(board="default")) as held:
        assert held
        # Another dispatcher holds the board's single-writer lock: the paused sweep writes nothing.
        assert _dispatcher().paused_reclaim_for_board("default") == []

    with kbc.connect() as conn:
        assert _status(conn, tid) == "running"
    # Once the lock is free the next paused tick releases it.
    assert _dispatcher().paused_reclaim_for_board("default") == [tid]


@pytest.mark.platforms("posix")
def test_paused_sweep_honours_env_pinned_board_db(kanban_home, tmp_path, monkeypatch):
    """Like ``tick_once_for_board``, the paused sweep resolves pin-first: a pinned DB is swept."""
    pinned = tmp_path / "pinned" / "kanban.db"
    pinned.parent.mkdir()
    monkeypatch.setenv("HERMES_KANBAN_DB", str(pinned))
    kb._INITIALIZED_PATHS.discard(str(pinned.resolve()))
    kb.init_db()
    dead = subprocess.Popen(["true"])
    dead.wait()
    with kbc.connect() as conn:
        tid = _running_task(conn, "dead on the pinned board", dead.pid)

    assert _dispatcher().paused_reclaim_for_board("default") == [tid]
    with kbc.connect() as conn:
        assert _status(conn, tid) == "ready"


def test_paused_sweep_quarantines_a_corrupt_board_db(kanban_home):
    db_path = kb.kanban_db_path(board="default")
    db_path.write_bytes(b"this is not a sqlite database" * 64)
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    dispatcher = _dispatcher()

    assert dispatcher.paused_reclaim_for_board("default") == []
    assert "default" in dispatcher.disabled_corrupt_boards


def test_paused_watcher_tick_sweeps_but_never_dispatches(kanban_home, monkeypatch):
    """The gateway loop's ESTOP branch calls the dead-worker sweep and nothing else."""
    from gateway.kanban_watchers import GatewayKanbanWatchersMixin

    calls: list[str] = []

    class _FakeDispatcher:
        def __init__(self, *_a, **_k):
            pass

        def paused_reclaim(self):
            calls.append("paused_reclaim")
            runner._running = False
            return []

        def tick_once(self):
            calls.append("tick_once")
            return []

        def auto_decompose_tick(self, _n):
            calls.append("auto_decompose")
            return 0

        def ready_nonempty(self):
            return False

    class _Runner(GatewayKanbanWatchersMixin):
        _running = True

        def _kanban_dispatcher_boot(self):
            return (dict, kb, {})

        async def _sleep_between_ticks(self, interval):
            return None

        def _release_kanban_dispatcher_lock(self):
            return None

    import gateway.kanban_watchers as kw

    async def _no_sleep(_s):
        return None

    monkeypatch.setattr(kw, "_KanbanDispatcher", _FakeDispatcher)
    monkeypatch.setattr(kw.asyncio, "sleep", _no_sleep)
    estop.engage(reason="test")
    runner = _Runner()
    asyncio.run(asyncio.wait_for(runner._kanban_dispatcher_watcher(), timeout=10))

    assert calls == ["paused_reclaim"]


def test_paused_sweep_reconciles_orphaned_running_only_when_enabled(kanban_home):
    """``reconcile_orphans`` gates the orphan sweep: off, a claim-less ``running`` card is untouched."""
    with kbc.connect() as conn:
        orphan = _orphaned_running_task(conn, "lost its claim bookkeeping")

    assert _dispatcher(reconcile_orphans=False).paused_reclaim_for_board("default") == []
    with kbc.connect() as conn:
        assert _status(conn, orphan) == "running"

    assert _dispatcher(reconcile_orphans=True).paused_reclaim_for_board("default") == [orphan]
    with kbc.connect() as conn:
        assert _status(conn, orphan) == "ready"


@pytest.mark.platforms("posix")
def test_paused_sweep_holds_a_card_whose_owner_receipt_is_unresolved(kanban_home, tmp_path):
    """A dead worker behind an ambiguous owner admission stays ``running`` during the pause."""
    dead = subprocess.Popen(["true"])
    dead.wait()
    ledger = tmp_path / "absent-owner-ledger.db"
    with kbc.connect() as conn:
        tid = _running_task(conn, "dead worker, unresolved owner attempt", dead.pid)
        _unresolved_owner_receipt(conn, tid, ledger)
        # Premise: the real gate, unmocked, holds this card for the crash sweep too.
        assert owner_reclaim_blocked(conn, tid, crash_sweep=True) is True

    estop.engage(reason="test")
    assert _dispatcher().paused_reclaim_for_board("default") == []
    with kbc.connect() as conn:
        assert _status(conn, tid) == "running"
