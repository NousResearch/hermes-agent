"""``recover_transcripts`` on healthy sources: rows, progress and an untouched source. Damaged sources are in
``tests/hermes_cli/test_session_recovery*.py``, which run the same function."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from persistence.sqlite.admin import SQLiteStoreAdmin
from tests.hermes_cli.test_session_recovery import (
    _corrupt_middle_table_leaf, _make_many_sessions_source, _make_page_spanning_source, _make_source, _sha256,
)


def _source_state(source: Path) -> tuple:
    return tuple((p.name, _sha256(p), p.stat().st_mtime_ns) for p in sorted(source.parent.glob(source.name + "*")))


def test_inspect_only_reports_the_rows_and_writes_nothing(tmp_path):
    source = tmp_path / "state.db"
    _make_source(source)
    before, listing = _source_state(source), sorted(p.name for p in tmp_path.iterdir())
    report = SQLiteStoreAdmin.recover_transcripts(source, tmp_path / "never-written.db", inspect_only=True)
    assert report["recoverable"] is True and report["tables"]["messages"]["rows"] == 21
    assert _source_state(source) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == listing


def test_recover_copies_every_row_and_leaves_the_source_untouched(tmp_path):
    source, output = tmp_path / "state.db", tmp_path / "out.db"
    expected = _make_source(source)
    before = _source_state(source)
    report = SQLiteStoreAdmin.recover_transcripts(source, output)
    assert report["complete"] is True and report["verified"] is True
    assert _source_state(source) == before
    with closing(sqlite3.connect(output)) as conn:
        assert {table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                for table in ("sessions", "messages")} == {table: expected[table] for table in ("sessions", "messages")}
        assert conn.execute("SELECT COUNT(*) FROM telegram_dm_topic_bindings").fetchone()[0] > 0


def test_recover_of_a_damaged_leaf_reports_a_failed_copy(tmp_path):
    source, output = tmp_path / "state.db", tmp_path / "out.db"
    messages_root, _ = _make_page_spanning_source(source)
    _corrupt_middle_table_leaf(source, messages_root)
    report = SQLiteStoreAdmin.recover_transcripts(source, output)
    assert report["verified"] is False and report["complete"] is False
    assert report["copy"]["messages"]["status"] in {"partial", "failed"}


@pytest.mark.parametrize("inspect_only", [False, True])
def test_a_missing_source_is_reported_and_no_output_is_created(tmp_path, inspect_only):
    output = tmp_path / "out.db"
    with pytest.raises(FileNotFoundError):
        SQLiteStoreAdmin.recover_transcripts(tmp_path / "missing.db", output, inspect_only=inspect_only)
    assert not output.exists()


def test_recover_reports_progress_by_chunk_and_empties_a_given_work_dir(tmp_path):
    source, work, events = tmp_path / "state.db", tmp_path / "work", []
    _make_many_sessions_source(source)
    work.mkdir()
    SQLiteStoreAdmin.recover_transcripts(source, tmp_path / "out.db", work_dir=work, chunk_size=7, progress_cb=events.append)
    assert len(events) > 1
    assert list(work.iterdir()) == []
