"""``idempotency_key`` policy: one key, at most one non-archived task per board.

Every non-archived status (``done`` included) returns the existing task;
archiving releases the key; restoring an archived task onto a held key is
refused. A UNIQUE partial index enforces this, and boards that already hold
duplicates degrade (warn, keep the old index, never touch rows) instead of
failing to open.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def kanban_db_path(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return kb.kanban_db_path()


@pytest.fixture
def conn(kanban_db_path):
    c = kbc.connect(kanban_db_path)
    yield c
    c.close()


def _indexes(conn) -> set[str]:
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}


def _rows(conn, key: str) -> list[tuple[str, str]]:
    return [
        (r["id"], r["status"])
        for r in conn.execute(
            "SELECT id, status FROM tasks WHERE idempotency_key = ? ORDER BY created_at, id", (key,)
        )
    ]


def test_fresh_board_has_unique_partial_index_used_by_lookup(conn):
    names = _indexes(conn)
    assert kbc.IDEMPOTENCY_UNIQUE_INDEX in names
    assert "idx_tasks_idempotency" not in names
    sql = conn.execute(
        "SELECT sql FROM sqlite_master WHERE name = ?", (kbc.IDEMPOTENCY_UNIQUE_INDEX,)
    ).fetchone()[0]
    assert "UNIQUE" in sql and "idempotency_key IS NOT NULL AND status != 'archived'" in sql
    plan = " ".join(
        str(r[3]) for r in conn.execute(
            "EXPLAIN QUERY PLAN SELECT id FROM tasks WHERE idempotency_key = ? "
            "AND status != 'archived' ORDER BY created_at ASC, id ASC LIMIT 1", ("k",),
        )
    )
    assert kbc.IDEMPOTENCY_UNIQUE_INDEX in plan


def test_done_task_still_holds_its_key(conn):
    first = kb.create_task(conn, title="t", idempotency_key="done-key")
    conn.execute("UPDATE tasks SET status = 'done' WHERE id = ?", (first,))
    conn.commit()
    assert kb.create_task(conn, title="t", idempotency_key="done-key") == first
    assert len(_rows(conn, "done-key")) == 1


def test_archive_releases_key_and_new_task_holds_it(conn):
    first = kb.create_task(conn, title="t", idempotency_key="arch-key")
    assert kb.archive_task(conn, first)
    second = kb.create_task(conn, title="t", idempotency_key="arch-key")
    assert second != first
    assert kb.create_task(conn, title="t", idempotency_key="arch-key") == second
    assert set(_rows(conn, "arch-key")) == {(first, "archived"), (second, "ready")}


def test_restore_archived_onto_held_key_is_refused(conn):
    first = kb.create_task(conn, title="t", idempotency_key="restore-key")
    assert kb.archive_task(conn, first)
    second = kb.create_task(conn, title="t", idempotency_key="restore-key")
    with pytest.raises(kb.IdempotencyKeyHeld, match=second):
        kb.assert_idempotency_key_free(conn, first)
    # The index itself is the backstop for writers that skip the check.
    with pytest.raises(Exception, match="UNIQUE"):
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'todo' WHERE id = ?", (first,))
    assert kb.archive_task(conn, second)
    kb.assert_idempotency_key_free(conn, first)  # key free again: no raise


def test_unique_conflict_on_insert_returns_existing(conn, monkeypatch):
    held = kb.create_task(conn, title="t", idempotency_key="conflict-key")
    real = kb._live_task_for_key
    calls = {"n": 0}

    def blind_first_two(c, key):
        # Miss the fast path and the in-txn lookup, so only the index can catch it.
        calls["n"] += 1
        return None if calls["n"] <= 2 else real(c, key)

    monkeypatch.setattr(kb, "_live_task_for_key", blind_first_two)
    assert kb.create_task(conn, title="t", idempotency_key="conflict-key") == held
    assert len(_rows(conn, "conflict-key")) == 1


def _seed_preexisting_duplicate(db_path: Path) -> tuple[str, str]:
    """Simulate a board that predates the index: two done tasks on one key."""
    c = kbc.connect(db_path)
    try:
        a = kb.create_task(c, title="original", idempotency_key="dup-key")
        b = kb.create_task(c, title="twin", idempotency_key="other")
        c.execute(f"DROP INDEX {kbc.IDEMPOTENCY_UNIQUE_INDEX}")
        c.execute("UPDATE tasks SET idempotency_key = 'dup-key', created_at = created_at + 1 WHERE id = ?", (b,))
        c.execute("UPDATE tasks SET status = 'done' WHERE id IN (?, ?)", (a, b))
        c.commit()
    finally:
        c.close()
    return a, b


def test_migration_with_preexisting_duplicate_reports_and_keeps_rows(kanban_db_path, caplog):
    a, b = _seed_preexisting_duplicate(kanban_db_path)
    caplog.set_level(logging.WARNING)
    kb.init_db()  # forces the migration pass again

    c = kbc.connect(kanban_db_path)
    try:
        names = _indexes(c)
        assert kbc.IDEMPOTENCY_UNIQUE_INDEX not in names
        assert "idx_tasks_idempotency" in names
        assert _rows(c, "dup-key") == [(a, "done"), (b, "done")]  # nothing deleted or rewritten
        assert kbc.live_duplicate_idempotency_keys(c) == [("dup-key", [f"{a}:done", f"{b}:done"])]
        # Degraded mode still answers with the original reservation.
        assert kb.create_task(c, title="replay", idempotency_key="dup-key") == a
        assert len(_rows(c, "dup-key")) == 2
    finally:
        c.close()
    warnings = [r.getMessage() for r in caplog.records if "dup-key" in r.getMessage()]
    assert warnings and a in warnings[0] and b in warnings[0] and "no rows changed" in warnings[0]

    # Operator archives the superseded twin; the next open builds the index.
    c = kbc.connect(kanban_db_path)
    try:
        assert kb.archive_task(c, b)
    finally:
        c.close()
    kb.init_db()
    c = kbc.connect(kanban_db_path)
    try:
        names = _indexes(c)
        assert kbc.IDEMPOTENCY_UNIQUE_INDEX in names
        assert "idx_tasks_idempotency" not in names
        assert _rows(c, "dup-key") == [(a, "done"), (b, "archived")]
    finally:
        c.close()


def test_migration_ignores_duplicates_outside_predicate(kanban_db_path):
    c = kbc.connect(kanban_db_path)
    try:
        a = kb.create_task(c, title="t", idempotency_key="half")
        assert kb.archive_task(c, a)
        b = kb.create_task(c, title="t", idempotency_key="half")
        c.execute(f"DROP INDEX {kbc.IDEMPOTENCY_UNIQUE_INDEX}")
        c.commit()
    finally:
        c.close()
    kb.init_db()
    c = kbc.connect(kanban_db_path)
    try:
        assert kbc.IDEMPOTENCY_UNIQUE_INDEX in _indexes(c)
        assert set(_rows(c, "half")) == {(a, "archived"), (b, "ready")}
    finally:
        c.close()


def test_empty_and_blank_idempotency_keys_are_not_keys(conn):
    """``""``/blank normalize to None: no key, so no UNIQUE collision.

    Before the normalization, ``""`` was skipped by the lookups but still fell
    inside the partial index's predicate, so a second create raised
    IntegrityError where base succeeded.
    """
    first = kb.create_task(conn, title="t", idempotency_key="")
    second = kb.create_task(conn, title="t2", idempotency_key="")
    third = kb.create_task(conn, title="t3", idempotency_key="   ")
    assert len({first, second, third}) == 3

    rows = conn.execute(
        "SELECT id, idempotency_key FROM tasks ORDER BY created_at, id"
    ).fetchall()
    assert len(rows) == 3
    assert all(row["idempotency_key"] is None for row in rows)


def test_empty_key_does_not_consume_a_real_key(conn):
    real = kb.create_task(conn, title="real", idempotency_key="real-key")
    blank = kb.create_task(conn, title="blank", idempotency_key="")
    assert blank != real
    # The real key is still the one a replay returns.
    assert kb.create_task(conn, title="replay", idempotency_key="real-key") == real
