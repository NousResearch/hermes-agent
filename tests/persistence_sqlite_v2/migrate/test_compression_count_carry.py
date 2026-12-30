"""The durable compaction count (main 974c0e8c83, 3f42e3cc71) carried both ways: legacy ``sessions.compression_count`` as
``session_runtime.compaction_count``, and back. A store its gateway has not reconciled yet lacks the column
(``READER_OPTIONAL_COLUMNS``) and migrates with every count 0.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import closing

from persistence.sqlite_v2.migrate import _checks, _preflight, _reverse

from .conftest import NOW, legacy_home, stage
from .legacy_rows import COMPACTED, COMPACTIONS


def _legacy_counts(path) -> dict[str, int]:
    with closing(sqlite3.connect(path)) as conn:
        return dict(conn.execute("SELECT id, compression_count FROM sessions WHERE compression_count != 0"))


def _v2_counts(path) -> dict[str, int]:
    with closing(sqlite3.connect(path)) as conn:
        return dict(conn.execute("SELECT session_id, compaction_count FROM session_runtime WHERE compaction_count != 0"))


def _failed(report: dict) -> list[dict]:
    return [check for check in report["checks"] if not check["pass"]]


def test_the_forward_carries_the_count(migrated):
    backup, layout = migrated
    assert _legacy_counts(backup) == {COMPACTED: COMPACTIONS}
    assert _v2_counts(layout.staged("state.db")) == {COMPACTED: COMPACTIONS}


def test_the_reverse_carries_the_count_back(migrated, tmp_path):
    _backup, layout = migrated
    v2_dir = tmp_path / "v2"
    shutil.copytree(layout.staged_dir, v2_dir)
    target = tmp_path / "legacy" / "state.db"
    target.parent.mkdir()
    _reverse.reverse_build(v2_dir, target, now=NOW, chunk=3)
    assert _legacy_counts(target) == {COMPACTED: COMPACTIONS}


def test_a_lost_count_fails_the_session_check(migrated, tmp_path):
    backup, layout = migrated
    staged = tmp_path / "staged"
    shutil.copytree(layout.staged_dir, staged)
    with closing(sqlite3.connect(staged / "state.db")) as conn:
        conn.execute("UPDATE session_runtime SET compaction_count = 0 WHERE session_id = ?", (COMPACTED,))
        conn.commit()
    [failed] = _failed(_checks.run_checks(backup, staged))
    assert (failed["name"], failed["examples"]) == ("M13", [f"{COMPACTED}:compression_count"])


def test_a_store_without_the_column_migrates_with_no_count(tmp_path):
    home = legacy_home(tmp_path)
    with closing(sqlite3.connect(home / "state.db")) as conn:
        conn.execute("ALTER TABLE sessions DROP COLUMN compression_count")
        conn.commit()
    assert _preflight.drift(home / "state.db") is None    # the migration reads the store as it is, not a repaired copy
    backup, layout = stage(home)
    assert _v2_counts(layout.staged("state.db")) == {}
    report = _checks.run_checks(backup, layout.staged_dir)
    assert report["all_pass"], json.dumps(_failed(report), indent=1, default=str)
