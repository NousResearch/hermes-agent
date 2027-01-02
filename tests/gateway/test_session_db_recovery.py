"""Regression coverage for recoverable gateway storage handle opens (#93088)."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from unittest.mock import patch

import persistence_assembly
import pytest
from gateway.session_db_recovery import RecoverableHandleCache
from persistence import DeletedWalGeneration


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_failed_open_obeys_backoff_then_recovers() -> None:
    clock = _Clock()
    cache = RecoverableHandleCache(clock=clock, initial_retry_delay=2, max_retry_delay=8)
    path = Path("profile/state.db")
    handle = object()
    calls = 0

    def opener():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("private/path/state.db is unavailable")
        return handle

    assert cache.get(path, opener) is None
    clock.now = 1.99
    assert cache.get(path, opener) is None
    assert calls == 1

    clock.now = 2.0
    assert cache.get(path, opener) is handle
    assert cache.get(path, opener) is handle
    assert calls == 2


def test_retry_is_single_flight_for_concurrent_callers() -> None:
    clock = _Clock()
    cache = RecoverableHandleCache(clock=clock, initial_retry_delay=1, max_retry_delay=8)
    path = Path("profile/state.db")
    entered = threading.Event()
    release = threading.Event()
    handle = object()
    calls = 0

    def opener():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("first open fails")
        entered.set()
        assert release.wait(timeout=5)
        return handle

    assert cache.get(path, opener) is None
    clock.now = 1.0
    result: list[object] = []
    thread = threading.Thread(target=lambda: result.append(cache.get(path, opener)))
    thread.start()
    assert entered.wait(timeout=5)

    # The opener runs outside the state lock. Other callers observe in-flight
    # and keep using the fallback rather than opening or blocking behind it.
    assert cache.get(path, opener) is None
    assert calls == 2

    release.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert result == [handle]
    assert cache.get(path, opener) is handle
    assert calls == 2


def test_runtime_health_is_sanitized_and_recovers() -> None:
    clock = _Clock()
    cache = RecoverableHandleCache(clock=clock, initial_retry_delay=1)
    path = Path("secret/profile/state.db")
    writes: list[dict] = []
    calls = 0

    def opener():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("database disk image is malformed at secret/profile/state.db")
        return object()

    with patch("gateway.status.publish_runtime_status", side_effect=lambda **kw: writes.append(kw)):
        assert cache.get(path, opener) is None
        clock.now = 1.0
        assert cache.get(path, opener) is not None

    assert writes[-1] == {"session_store": {"status": "ok"}}
    serialized = repr(writes)
    assert "secret/profile" not in serialized
    assert "malformed" not in serialized


def test_session_store_and_runner_reopen_after_failed_construction(monkeypatch, tmp_path) -> None:
    from gateway.run import GatewayRunner, _SESSION_DB_UNPINNED
    from gateway.session import SessionStore
    from gateway.session_persistence import _DB_UNPINNED

    db_path = tmp_path / "state.db"
    clock = _Clock()
    opened: list[object] = []

    def fail_once_open(scope, *, eager=False):
        if not opened:
            opened.append(None)
            raise OSError("temporary open failure")
        handle = object()
        opened.append(handle)
        return handle

    monkeypatch.setattr(persistence_assembly, "open_persistence", fail_once_open)
    monkeypatch.setenv("HERMES_HOME", str(db_path.parent))

    store = object.__new__(SessionStore)
    store._db_pinned = _DB_UNPINNED
    store._db_handles = {}
    store._db_handles_lock = threading.Lock()
    store._db_handle_cache = RecoverableHandleCache(
        handles=store._db_handles,
        lock=store._db_handles_lock,
        clock=clock,
        initial_retry_delay=1,
    )
    assert store.persistence is None
    assert store.persistence is None
    assert len(opened) == 1
    clock.now = 1.0
    assert store.persistence is opened[-1]

    runner_opened: list[object] = []

    def runner_fail_once(*args, **kwargs):
        if not runner_opened:
            runner_opened.append(None)
            raise OSError("temporary open failure")
        handle = object()
        runner_opened.append(handle)
        return handle

    monkeypatch.setattr(persistence_assembly, "open_persistence", runner_fail_once)
    runner = object.__new__(GatewayRunner)
    runner._session_db_pinned = _SESSION_DB_UNPINNED
    runner._session_db_init_error = "temporary open failure"
    runner._session_db_handles = {}
    runner._session_db_handles_lock = threading.Lock()
    runner._session_db_handle_cache = RecoverableHandleCache(
        handles=runner._session_db_handles,
        lock=runner._session_db_handles_lock,
        clock=clock,
        initial_retry_delay=1,
    )
    assert runner._session_db is None
    assert runner._session_db is None
    assert len(runner_opened) == 1
    clock.now = 2.0
    assert runner._session_db is runner_opened[-1]
    assert runner._session_db_init_error is None


@pytest.mark.parametrize(
    "surface",
    [
        "constructor",
        "store",
        "runner",
        "borrowed",
        "routing",
        "default-key",
        "named-key",
        "prewarm",
    ],
)
def test_deleted_wal_refusal_survives_gateway_acquisition(
    monkeypatch, tmp_path, surface
):
    """A terminal refusal must not become JSONL availability or a second cache's generic error."""
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner, _SESSION_DB_UNPINNED
    from gateway.run_runtime import pin_launch_store
    from gateway.session import SessionStore
    from gateway.session_persistence import _DB_UNPINNED

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    failure = DeletedWalGeneration("the old WAL generation is still held")

    def refuse(*args, **kwargs):
        raise failure

    monkeypatch.setattr(persistence_assembly, "open_persistence", refuse)
    config = GatewayConfig(sessions_dir=tmp_path / "sessions", multiplex_profiles=True)
    store = object.__new__(SessionStore)
    store.config = config
    store._db_pinned = _DB_UNPINNED
    store._routing_home = tmp_path
    store._db_handle_cache = RecoverableHandleCache()
    monkeypatch.setattr(store, "_profile_home_for_key", lambda key: tmp_path / "named")
    runner = object.__new__(GatewayRunner)
    runner._session_db_pinned = _SESSION_DB_UNPINNED
    runner._session_db_handle_cache = RecoverableHandleCache()
    if surface == "borrowed":
        runner.session_store = store
    calls = {
        "constructor": lambda: SessionStore(config.sessions_dir, config),
        "store": lambda: store.persistence,
        "runner": lambda: runner._session_db,
        "borrowed": lambda: runner._session_db,
        "routing": lambda: store._routing_persistence,
        "default-key": lambda: store._persistence_for_key("agent:main:telegram:dm:one"),
        "named-key": lambda: store._persistence_for_key("agent:named:telegram:dm:one"),
        "prewarm": pin_launch_store,
    }
    for _ in range(2):
        with pytest.raises(DeletedWalGeneration) as caught:
            calls[surface]()
        assert caught.value is failure
    assert not store._db_handle_cache.last_error(tmp_path)
    assert not runner._session_db_handle_cache.last_error(tmp_path)


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("surface", ["constructor", "runner", "prewarm"])
def test_real_deleted_wal_refuses_gateway_open(monkeypatch, tmp_path, surface):
    """A second gateway opener must report the real backend refusal before minting another WAL."""
    import sqlite3

    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner, _SESSION_DB_UNPINNED
    from gateway.run_runtime import pin_launch_store
    from gateway.session import SessionStore

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    database = tmp_path / "state.db"
    wal = tmp_path / "state.db-wal"
    writer = sqlite3.connect(database)
    try:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("CREATE TABLE held(value TEXT)")
        writer.execute("INSERT INTO held VALUES ('committed but not checkpointed')")
        writer.commit()
        assert wal.stat().st_size > 0
        wal.unlink()
        runner = object.__new__(GatewayRunner)
        runner._session_db_pinned = _SESSION_DB_UNPINNED
        runner._session_db_handle_cache = RecoverableHandleCache()
        config = GatewayConfig(sessions_dir=tmp_path / "sessions")
        calls = {
            "constructor": lambda: SessionStore(config.sessions_dir, config),
            "runner": lambda: runner._session_db,
            "prewarm": pin_launch_store,
        }
        with pytest.raises(DeletedWalGeneration):
            calls[surface]()
        assert not wal.exists()
        assert (
            writer.execute("SELECT value FROM held").fetchone()[0]
            == "committed but not checkpointed"
        )
    finally:
        writer.close()


def test_deleted_wal_init_does_not_run_housekeeping(monkeypatch, tmp_path):
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner

    failure = DeletedWalGeneration("saving is refused until the holders are retired")
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(sessions_dir=tmp_path / "sessions")
    chores = []

    def refuse(**kwargs):
        raise failure

    monkeypatch.setattr(runner, "_open_session_db_for_active_scope", refuse)
    monkeypatch.setattr(
        "gateway.run._housekeeping_chore", lambda *args: chores.append(args)
    )
    with pytest.raises(DeletedWalGeneration) as caught:
        runner._init_session_db()
    assert caught.value is failure
    assert chores == []



def test_non_cacheable_guard_is_retried_immediately() -> None:
    cache = RecoverableHandleCache()
    path = Path("state.db")
    calls = 0

    def opener():
        nonlocal calls
        calls += 1
        raise RuntimeError("live-system guard")

    for _ in range(2):
        try:
            cache.get(
                path,
                opener,
                non_cacheable=lambda exc: "live-system guard" in str(exc),
            )
        except RuntimeError:
            pass
    assert calls == 2


def test_close_all_rejects_and_closes_inflight_success() -> None:
    cache = RecoverableHandleCache()
    path = Path("state.db")
    entered = threading.Event()
    release = threading.Event()
    handle = object()
    replacement = object()
    closed: list[object] = []
    result: list[object | None] = []

    def opener():
        entered.set()
        assert release.wait(timeout=5)
        return handle

    thread = threading.Thread(target=lambda: result.append(cache.get(path, opener)))
    thread.start()
    assert entered.wait(timeout=5)
    cache.close_all(closed.append)
    assert cache.get(path, lambda: replacement) is replacement
    release.set()
    thread.join(timeout=5)

    assert not thread.is_alive()
    assert result == [None]
    assert closed == [handle]
    assert cache.get(path, lambda: object()) is replacement


def test_close_all_preserves_inflight_failure() -> None:
    cache = RecoverableHandleCache()
    path = Path("state.db")
    entered = threading.Event()
    release = threading.Event()
    errors: list[BaseException] = []
    failure = OSError("original open failure")
    replacement = object()

    def opener():
        entered.set()
        assert release.wait(timeout=5)
        raise failure

    def run() -> None:
        try:
            cache.get(path, opener, raise_on_error=True)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    assert entered.wait(timeout=5)
    cache.close_all(lambda handle: None)
    assert cache.get(path, lambda: replacement) is replacement
    release.set()
    thread.join(timeout=5)

    assert not thread.is_alive()
    assert errors == [failure]
    assert cache.get(path, lambda: object()) is replacement


def test_recovered_db_rows_survive_fallback_structural_save(monkeypatch, tmp_path) -> None:
    from gateway.config import GatewayConfig, Platform
    from gateway.session import SessionEntry, SessionSource, SessionStore
    from gateway.session_lifecycle import _now

    db_path = tmp_path / "state.db"
    sessions_dir = tmp_path / "sessions"
    scope = str(sessions_dir.resolve())
    now = _now()
    durable = SessionEntry(
        session_key="agent:main:telegram:dm:durable",
        session_id="durable-session",
        platform=Platform.TELEGRAM,
        chat_type="dm",
        created_at=now,
        updated_at=now,
        origin=SessionSource(platform=Platform.TELEGRAM, chat_id="durable"),
    )
    deleted = SessionEntry(
        session_key="agent:main:telegram:dm:deleted",
        session_id="deleted-session",
        platform=Platform.TELEGRAM,
        chat_type="dm",
        created_at=now,
        updated_at=now,
        origin=SessionSource(platform=Platform.TELEGRAM, chat_id="deleted"),
    )
    changed = SessionEntry(
        session_key="agent:main:telegram:dm:changed",
        session_id="changed-before-recovery",
        platform=Platform.TELEGRAM,
        chat_type="dm",
        created_at=now,
        updated_at=now,
        origin=SessionSource(platform=Platform.TELEGRAM, chat_id="changed"),
    )
    with persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=db_path.parent)) as database:
        for entry in (durable, deleted, changed):
            database.routing.upsert_routing_entry(
                entry.session_key,
                json.dumps(entry.to_dict()),
                routing_scope=scope,
            )
    sessions_dir.mkdir()
    (sessions_dir / "sessions.json").write_text(
        json.dumps(
            {
                deleted.session_key: deleted.to_dict(),
                changed.session_key: changed.to_dict(),
            }
        ),
        encoding="utf-8",
    )

    real_open = persistence_assembly.open_persistence
    calls = 0

    def fail_once_open(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("temporary open failure")
        return real_open(*args, **kwargs)

    monkeypatch.setattr(persistence_assembly, "open_persistence", fail_once_open)
    monkeypatch.setenv("HERMES_HOME", str(db_path.parent))
    store = SessionStore(
        sessions_dir,
        GatewayConfig(sessions_dir=sessions_dir, write_sessions_json=False),
    )
    # The failed open stays in its backoff through the load, however long the load takes.
    store._db_handle_cache._unavailable[db_path.parent].next_retry_at = float("inf")
    store._ensure_loaded()
    store._db_handle_cache._unavailable[db_path.parent].next_retry_at = 0

    current = SessionEntry(
        session_key="agent:main:telegram:dm:current",
        session_id="current-session",
        platform=Platform.TELEGRAM,
        chat_type="dm",
        created_at=now,
        updated_at=now,
        origin=SessionSource(platform=Platform.TELEGRAM, chat_id="current"),
    )
    with store._lock:
        store._entries.pop(deleted.session_key)
        store._entries[changed.session_key].session_id = "changed-during-fallback"
        store._entries[current.session_key] = current
        store._save()

    rows = store.persistence.routing.load_routing_entries(routing_scope=scope)
    assert set(rows) == {durable.session_key, changed.session_key, current.session_key}
    assert store._entries[durable.session_key].session_id == durable.session_id
    assert (
        json.loads(rows[changed.session_key])["session_id"]
        == "changed-during-fallback"
    )
    assert store._entries[current.session_key].session_id == current.session_id
    store.close_all_db_handles()
