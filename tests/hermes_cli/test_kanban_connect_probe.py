"""Kanban connect health probe: bounded probe cache, one-shot index, clean-check marker (#176990)."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


def _forget_in_process(db_path: Path) -> None:
    """Drop the in-process shortcut without deleting the on-disk clean marker."""
    resolved = str(db_path.resolve())
    set.discard(kbc._INITIALIZED_PATHS, resolved)
    kbc._INITIALIZED_FILES.pop(resolved, None)


def _make_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "kanban.db"
    conn = kbc.connect(db_path=db_path)
    conn.close()
    return db_path


def test_clean_marker_skips_probe_in_a_new_process(tmp_path, monkeypatch):
    db_path = _make_db(tmp_path)
    _forget_in_process(db_path)
    assert kbc._clean_check_marker_path(db_path).is_file()

    def _must_not_probe(_path):
        raise AssertionError("clean marker should skip PRAGMA integrity_check")

    monkeypatch.setattr(kbc, "_run_integrity_check", _must_not_probe)
    conn = kbc.connect(db_path=db_path)
    conn.close()


def test_without_boot_id_marker_is_not_reused(tmp_path, monkeypatch):
    db_path = _make_db(tmp_path)
    _forget_in_process(db_path)
    calls = []
    real = kbc._run_integrity_check

    def _record(conn):
        calls.append(conn)
        return real(conn)

    monkeypatch.setattr(kbc, "_live_boot_id", lambda: None)
    monkeypatch.setattr(kbc, "_run_integrity_check", _record)
    conn = kbc.connect(db_path=db_path)
    conn.close()
    assert len(calls) == 1


def test_malformed_probe_drops_the_clean_marker(tmp_path, monkeypatch):
    db_path = _make_db(tmp_path)
    marker = kbc._clean_check_marker_path(db_path)
    assert marker.is_file()
    _forget_in_process(db_path)
    monkeypatch.setattr(kbc, "_clean_check_marker_valid", lambda _path: False)
    monkeypatch.setattr(kbc, "_probe_for_corruption", lambda _path: (["malformed"], "malformed page"))
    monkeypatch.setattr(kbc, "_backup_corrupt_db", lambda path: path.with_suffix(".bak"))

    with pytest.raises(kbc.KanbanDbCorruptError):
        kbc._guard_existing_db_is_healthy(db_path)
    assert not marker.exists()


def test_warm_process_rechecks_after_another_process_drops_marker(tmp_path, monkeypatch):
    db_path = _make_db(tmp_path)
    assert str(db_path.resolve()) in kbc._INITIALIZED_PATHS
    kbc._clean_check_marker_path(db_path).unlink()

    calls = []
    monkeypatch.setattr(kbc, "_probe_for_corruption", lambda _path: calls.append(_path) or (["malformed"], "bad"))
    monkeypatch.setattr(kbc, "_backup_corrupt_db", lambda path: path.with_suffix(".bak"))
    with pytest.raises(kbc.KanbanDbCorruptError):
        kbc.connect(db_path=db_path)
    assert calls == [db_path.resolve()]


def test_later_clean_check_supersedes_older_marker(tmp_path):
    db_path = _make_db(tmp_path)
    marker = kbc._clean_check_marker_path(db_path)
    payload = json.loads(marker.read_text(encoding="utf-8"))
    payload["checked_at"] = 1.0
    marker.write_text(json.dumps(payload), encoding="utf-8")

    result = kbc.repair_db(db_path=db_path)
    assert result.status == "ok"
    updated = json.loads(marker.read_text(encoding="utf-8"))
    assert updated["checked_at"] > 1.0
    assert time.time() - updated["checked_at"] < 60


def test_probe_runs_with_a_larger_page_cache(tmp_path, monkeypatch):
    db_path = _make_db(tmp_path)
    seen = []

    def _capture(conn: sqlite3.Connection):
        seen.append(conn.execute("PRAGMA cache_size").fetchone()[0])
        return ["ok"]

    monkeypatch.setattr(kbc, "_run_integrity_check", _capture)
    assert kbc._probe_integrity(db_path) == ["ok"]
    assert seen == [-kbc._PROBE_CACHE_SIZE_KIB]


def test_legacy_event_rename_uses_partial_index(tmp_path):
    db_path = _make_db(tmp_path)
    conn = kbc.connect(db_path=db_path)
    try:
        assert conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='index' AND name='idx_events_legacy_kind'"
        ).fetchone() is not None
        plan = " ".join(str(row[3]) for row in conn.execute(
            "EXPLAIN QUERY PLAN UPDATE task_events SET kind = ? WHERE kind = ?",
            ("promoted", "ready"),
        ))
        assert "idx_events_legacy_kind" in plan
        conn.execute(
            "INSERT INTO task_events(task_id, kind, created_at) VALUES (?, ?, ?)",
            ("t_legacy", "ready", 1),
        )
    finally:
        conn.close()

    _forget_in_process(db_path)
    conn = kbc.connect(db_path=db_path)
    try:
        kind = conn.execute(
            "SELECT kind FROM task_events WHERE task_id = ?", ("t_legacy",)
        ).fetchone()[0]
    finally:
        conn.close()
    assert kind == "promoted"


def test_invalidate_clean_markers_covers_all_boards(tmp_path, monkeypatch):
    home = tmp_path / "home"
    named = home / "kanban" / "boards" / "other"
    named.mkdir(parents=True)
    markers = [
        kbc._clean_check_marker_path(home / "kanban.db"),
        kbc._clean_check_marker_path(named / "kanban.db"),
        kbc._clean_check_marker_path(tmp_path / "pinned.db"),
    ]
    for marker in markers:
        marker.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "pinned.db"))

    dropped = kbc.invalidate_clean_check_markers([home])

    assert set(dropped) == set(markers)
    assert all(not marker.exists() for marker in markers)


def test_existing_board_gets_the_index_on_upgrade(tmp_path):
    db_path = _make_db(tmp_path)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("DROP INDEX IF EXISTS idx_events_legacy_kind")
        conn.commit()
    finally:
        conn.close()
    _forget_in_process(db_path)
    kbc._clean_check_marker_path(db_path).unlink()

    conn = kbc.connect(db_path=db_path)
    try:
        assert conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='index' AND name='idx_events_legacy_kind'"
        ).fetchone() is not None
    finally:
        conn.close()
