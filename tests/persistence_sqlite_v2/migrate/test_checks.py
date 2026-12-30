"""The post-migration checks on the migrated legacy shapes fixture: every check passes, and a planted difference
fails the check that owns it."""

from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import closing

from persistence.sqlite_v2.migrate import _checks


def _failures(report: dict) -> list[dict]:
    return [check for check in report["checks"] if not check["pass"]]


def test_the_migrated_fixture_passes_every_check(migrated):
    backup, layout = migrated
    report = _checks.run_checks(backup, layout.staged_dir)
    assert [c["name"] for c in report["checks"]] == list(_checks.CHECK_NAMES)
    assert report["all_pass"], json.dumps(_failures(report), indent=1, default=str)


def test_a_changed_message_body_fails_the_row_check(migrated, tmp_path):
    backup, layout = migrated
    staged = tmp_path / "staged"
    shutil.copytree(layout.staged_dir, staged)
    with closing(sqlite3.connect(staged / "state.db")) as conn:
        conn.execute("DROP TRIGGER parts_redaction_only")
        conn.execute("UPDATE parts SET body = 'tampered' WHERE ordinal = 4 AND body LIKE '%rwkeep%'")
        conn.commit()
    failed = {c["name"] for c in _failures(_checks.run_checks(backup, staged))}
    assert "M4" in failed


def test_a_dropped_state_meta_key_fails_the_state_check(migrated, tmp_path):
    backup, layout = migrated
    staged = tmp_path / "staged"
    shutil.copytree(layout.staged_dir, staged)
    with closing(sqlite3.connect(staged / "state.db")) as conn:
        conn.execute("DELETE FROM state_meta WHERE key = 'some.unknown.key'")
        conn.commit()
    failed = {c["name"] for c in _failures(_checks.run_checks(backup, staged))}
    assert failed == {"M14"}
