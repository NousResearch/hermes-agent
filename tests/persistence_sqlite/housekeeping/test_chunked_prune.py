"""Bulk session prunes commit in bounded batches so concurrent writers interleave
instead of starving behind a single multi-minute writer-mutex transaction, while
keeping multi-segment local conversations atomic for ``retire_prunable``."""

from __future__ import annotations

import threading
import time

import pytest

from persistence.sqlite.housekeeping import maintenance as maint_mod


def _old_session(sid: str, *, started_at: float, ended_at: float, parent_session_id: str | None = None) -> dict:
    payload = {
        "id": sid,
        "source": "cron",
        "started_at": started_at,
        "ended_at": ended_at,
        "end_reason": "completed",
        "model": "test-model",
        "messages": [{"role": "user", "content": f"msg {sid}", "timestamp": started_at}],
    }
    if parent_session_id is not None:
        payload["parent_session_id"] = parent_session_id
    return payload


def test_prune_sessions_chunks_writes_and_allows_concurrent_writers_to_interleave(backend, scope_a, tmp_path, monkeypatch):
    store = backend.open(scope_a)
    try:
        old = time.time() - 120 * 86400
        payloads = [_old_session(f"old-{i:03d}", started_at=old + i, ended_at=old + i + 1) for i in range(60)]
        assert store.maintenance.import_sessions(payloads).imported == 60

        monkeypatch.setattr(maint_mod, "_PRUNE_TX_BATCH", 15)

        holder = store.holder()
        real_execute_write = holder._execute_write
        write_calls = 0
        interleaved_ok = threading.Event()
        first_batch_done = threading.Event()
        resume_prune = threading.Event()

        def counted_write(fn, *args, **kwargs):
            nonlocal write_calls
            res = real_execute_write(fn, *args, **kwargs)
            write_calls += 1
            if write_calls == 1:
                first_batch_done.set()
                resume_prune.wait(timeout=5.0)
            return res

        monkeypatch.setattr(holder, "_execute_write", counted_write)

        prune_result = []

        def run_prune():
            prune_result.append(store.maintenance.prune_sessions(older_than_days=30, media_root=str(tmp_path)))

        pt = threading.Thread(target=run_prune)
        pt.start()
        try:
            assert first_batch_done.wait(timeout=5.0)
            # While prune is paused between batches, a concurrent writer acquires the mutex cleanly.
            store.maintenance.register_backend_heartbeat(
                backend_id="live-gw", pid=1234, started_at=time.time(), profile="default", host="h"
            )
            interleaved_ok.set()
        finally:
            resume_prune.set()
            pt.join(timeout=10.0)

        assert interleaved_ok.is_set()
        assert len(prune_result) == 1
        assert prune_result[0].count == 60
        # 4 delete batches (60 / 15) + 1 cleanup transaction = 5 write transactions (plus 1 heartbeat).
        assert write_calls >= 5
    finally:
        pass


def test_prune_sessions_201_candidates_complete_without_leftovers(backend, scope_a, tmp_path):
    store = backend.open(scope_a)
    old = time.time() - 120 * 86400
    payloads = [_old_session(f"complete-{i:03d}", started_at=old + i, ended_at=old + i + 1) for i in range(201)]
    assert store.maintenance.import_sessions(payloads).imported == 201

    result = store.maintenance.prune_sessions(older_than_days=30, media_root=str(tmp_path))

    assert result.count == 201
    assert result.incomplete is False
    assert not store.maintenance.list_prune_candidates(older_than_days=30)
    empty = store.maintenance.prune_sessions(older_than_days=30, media_root=str(tmp_path))
    assert empty.count == 0
    assert empty.deleted_ids == ()
    assert empty.incomplete is False


def test_group_lineage_batches_keeps_multi_segment_conversations_together():
    conversations = {
        "seg-a": ("seg-a", "seg-b", "seg-c"),
        "seg-b": ("seg-a", "seg-b", "seg-c"),
        "seg-c": ("seg-a", "seg-b", "seg-c"),
    }
    ids = ["s0", "s1", "seg-a", "s2", "seg-b", "seg-c", "s3"]
    batches = maint_mod._group_lineage_batches(ids, conversations, batch_size=3)
    # All three segments must land in the SAME batch so retire_prunable sees the whole lineage.
    containing = [b for b in batches if any(x in b for x in ("seg-a", "seg-b", "seg-c"))]
    assert len(containing) == 1
    assert {"seg-a", "seg-b", "seg-c"}.issubset(set(containing[0]))
    assert sorted(x for b in batches for x in b) == sorted(ids)


def test_group_lineage_batches_keeps_parent_compression_chains_together():
    parents = {"s0": None, "s1": None, "anc": None, "mid": "anc", "leaf": "mid", "s2": None}
    batches = maint_mod._group_lineage_batches(
        ["s0", "s1", "anc", "s2", "mid", "leaf"], {}, parents=parents, batch_size=3
    )
    containing = [b for b in batches if any(x in b for x in ("anc", "mid", "leaf"))]
    assert len(containing) == 1
    assert {"anc", "mid", "leaf"}.issubset(set(containing[0]))


def test_prune_sessions_preserves_committed_ids_on_later_batch_contention(backend, scope_a, tmp_path, monkeypatch):
    import sqlite3

    store = backend.open(scope_a)
    old = time.time() - 120 * 86400
    payloads = [_old_session(f"p-{i:03d}", started_at=old + i, ended_at=old + i + 1) for i in range(30)]
    assert store.maintenance.import_sessions(payloads).imported == 30
    monkeypatch.setattr(maint_mod, "_PRUNE_TX_BATCH", 10)

    holder = store.holder()
    real_write = holder._execute_write
    calls = 0

    def fail_on_second_batch(fn, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise sqlite3.OperationalError("database is locked")
        return real_write(fn, *args, **kwargs)

    monkeypatch.setattr(holder, "_execute_write", fail_on_second_batch)
    result = store.maintenance.prune_sessions(older_than_days=30, media_root=str(tmp_path))
    assert result.count == 10
    assert len(result.deleted_ids) == 10
    assert result.incomplete is True


def test_prune_sessions_reports_real_later_batch_lock_and_keeps_remaining_rows(backend, scope_a, tmp_path, monkeypatch):
    import sqlite3

    store = backend.open(scope_a)
    old = time.time() - 120 * 86400
    payloads = [_old_session(f"locked-{i:03d}", started_at=old + i, ended_at=old + i + 1) for i in range(201)]
    assert store.maintenance.import_sessions(payloads).imported == 201

    holder = store.holder()
    original_busy_timeout = holder._conn.execute("PRAGMA busy_timeout").fetchone()[0]
    holder._conn.execute("PRAGMA busy_timeout=0")
    real_write = holder._execute_write
    write_patience = holder._WRITE_PATIENCE_S
    first_batch_done = threading.Event()
    lock_acquired = threading.Event()
    second_batch_started = threading.Event()
    second_batch_failed = threading.Event()
    lock_errors = []
    calls = 0

    def coordinated_write(fn, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            result = real_write(fn, *args, **kwargs)
            first_batch_done.set()
            assert lock_acquired.wait(timeout=5.0)
            return result
        if calls == 2:
            second_batch_started.set()
            try:
                return real_write(fn, *args, **kwargs)
            except sqlite3.OperationalError:
                second_batch_failed.set()
                raise
        return real_write(fn, *args, **kwargs)

    monkeypatch.setattr(holder, "_execute_write", coordinated_write)
    monkeypatch.setattr(holder, "_WRITE_PATIENCE_S", 0.2)

    def hold_writer_lock():
        conn = None
        try:
            assert first_batch_done.wait(timeout=5.0)
            conn = sqlite3.connect(store.store_path, timeout=0, isolation_level=None)
            conn.execute("BEGIN IMMEDIATE")
            lock_acquired.set()
            assert second_batch_started.wait(timeout=5.0)
            assert second_batch_failed.wait(timeout=5.0)
        except BaseException as exc:
            lock_errors.append(exc)
        finally:
            if conn is not None:
                try:
                    conn.rollback()
                except BaseException as exc:
                    lock_errors.append(exc)
                try:
                    conn.close()
                except BaseException as exc:
                    lock_errors.append(exc)

    lock_thread = threading.Thread(target=hold_writer_lock)
    lock_thread.start()
    try:
        result = store.maintenance.prune_sessions(older_than_days=30, media_root=str(tmp_path))
    finally:
        lock_thread.join(timeout=10.0)
        holder._conn.execute(f"PRAGMA busy_timeout={original_busy_timeout}")

    assert not lock_thread.is_alive()
    assert not lock_errors, f"lock-holder worker failed: {lock_errors}"
    assert result.count == 200
    assert result.incomplete is True
    assert {str(session_id) for session_id in result.deleted_ids} == {
        f"locked-{index:03d}" for index in range(200)
    }
    remaining_ids = [str(candidate.session_id) for candidate in
                     store.maintenance.list_prune_candidates(older_than_days=30)]
    assert remaining_ids == ["locked-200"]
    monkeypatch.setattr(holder, "_execute_write", real_write)
    monkeypatch.setattr(holder, "_WRITE_PATIENCE_S", write_patience)
    retry = store.maintenance.prune_sessions(older_than_days=30, media_root=str(tmp_path))
    assert retry.count == 1
    assert retry.incomplete is False
    assert not store.maintenance.list_prune_candidates(older_than_days=30)


def test_prune_cleanup_lock_does_not_mark_deletion_incomplete(backend, scope_a, tmp_path, monkeypatch):
    import sqlite3

    store = backend.open(scope_a)
    old = time.time() - 120 * 86400
    payloads = [_old_session(f"cleanup-{i:03d}", started_at=old + i, ended_at=old + i + 1) for i in range(3)]
    assert store.maintenance.import_sessions(payloads).imported == 3

    holder = store.holder()
    real_write = holder._execute_write
    calls = 0

    def fail_cleanup(fn, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise sqlite3.OperationalError("database is locked")
        return real_write(fn, *args, **kwargs)

    monkeypatch.setattr(holder, "_execute_write", fail_cleanup)
    result = store.maintenance.prune_sessions(older_than_days=30, media_root=str(tmp_path))

    assert result.count == 3
    assert result.incomplete is False
    assert not store.maintenance.list_prune_candidates(older_than_days=30)


def test_prune_sessions_first_batch_lock_preserves_original_exception(backend, scope_a, tmp_path, monkeypatch):
    import sqlite3

    store = backend.open(scope_a)
    old = time.time() - 120 * 86400
    payloads = [_old_session(f"initial-lock-{i:03d}", started_at=old + i, ended_at=old + i + 1) for i in range(3)]
    assert store.maintenance.import_sessions(payloads).imported == 3
    holder = store.holder()

    def fail_first(fn, *args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(holder, "_execute_write", fail_first)
    from persistence.core.errors import StoreContention

    with pytest.raises(StoreContention, match="database is locked"):
        store.maintenance.prune_sessions(older_than_days=30, media_root=str(tmp_path))


def test_prune_empty_ghost_sessions_clears_parent_ref_for_ordinary_child_and_keeps_compression_root(backend, scope_a, tmp_path, monkeypatch):
    store = backend.open(scope_a)
    old = time.time() - 3 * 86400
    payloads = [
        # Ordinary empty ghost whose surviving non-ghost child MUST be detached (parent_session_id = NULL).
        {"id": "ghost-parent", "source": "tui", "started_at": old, "ended_at": old + 1, "end_reason": "completed", "model": "m", "messages": []},
        {"id": "surviving-child", "source": "tui", "started_at": old + 2, "ended_at": old + 3, "end_reason": "completed", "model": "m", "parent_session_id": "ghost-parent", "messages": [{"role": "user", "content": "keep me", "timestamp": old + 2}]},
        # Empty compression root whose surviving continuation MUST keep the root alive.
        {"id": "comp-root", "source": "tui", "started_at": old, "ended_at": old + 1, "end_reason": "compression", "model": "m", "messages": []},
        {"id": "comp-cont", "source": "tui", "started_at": old + 2, "ended_at": old + 3, "end_reason": "completed", "model": "m", "parent_session_id": "comp-root", "messages": [{"role": "user", "content": "continued", "timestamp": old + 2}]},
    ]
    assert store.maintenance.import_sessions(payloads).imported == 4
    monkeypatch.setattr(maint_mod, "_PRUNE_TX_BATCH", 1)
    removed = store.maintenance.prune_empty_ghost_sessions(media_root=str(tmp_path))
    assert [str(x) for x in removed] == ["ghost-parent"]
    assert store.sessions.get("surviving-child").parent_session_id is None
    assert store.sessions.get("comp-root") is not None
    assert store.sessions.get("comp-cont").parent_session_id == "comp-root"
