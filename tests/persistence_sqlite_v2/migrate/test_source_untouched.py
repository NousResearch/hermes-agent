"""The legacy source is only ever read: no phase opens it writable, so main's open-time
upkeep (declared tables and columns, the message_uid backfill) never runs on it, the backup's bytes equal the source's
and a source written during the run is refused as ``changed``. The command runs in a subprocess (``kill_wrapper``)."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from persistence.sqlite_v2.migrate._layout import Layout
from tests.persistence_sqlite_v2.migrate import kill_wrapper as kw


def _drifted(home: Path) -> Path:
    """The fixture minus one declared table and with its uid backfill unfinished: a writable legacy open would
    create the table and mint uids, so any such open changes the file."""
    with closing(sqlite3.connect(str(home / "state.db"), isolation_level=None)) as conn:
        conn.execute("DROP TABLE resumable_subagents")
        conn.execute("DELETE FROM state_meta WHERE key IN ('message_uid_backfill', 'message_uid_backfill_id')")
        conn.execute("UPDATE messages SET message_uid = NULL WHERE id IN (SELECT id FROM messages ORDER BY id LIMIT 3)")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return home


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> Path:
    return _drifted(kw.build_template(tmp_path_factory.mktemp("untouched") / "template" / "home"))


@pytest.fixture
def home(template, tmp_path) -> Path:
    return kw.copy_home(template, tmp_path / "case" / "home")


def _tables(path: Path) -> set[str]:
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


def test_migration_never_writes_the_source_and_the_backup_is_its_bytes(home):
    """Up to the switch the source file is byte-identical (same inode, same sha256, the dropped table still absent),
    the backup's sha256 equals it and MANIFEST.json records both, equal; the run then switches and releases the
    redundant legacy link."""
    source = home / "state.db"
    original, inode = kw.sha(source), source.stat().st_ino
    done = kw.run(home, {"kind": "point", "target": "P6:done", "marker": str(home.parent / "m.json")})
    assert done.returncode == -9, done.stdout + done.stderr
    assert kw.sha(source) == original and source.stat().st_ino == inode
    assert "resumable_subagents" not in _tables(source)
    layout = Layout(home)
    assert json.loads(layout.checks_json.read_text())["all_pass"] is True
    [backup_dir] = layout.backups()
    manifest = json.loads((backup_dir / "MANIFEST.json").read_text())
    assert manifest["sha256"] == manifest["live_sha256"] == kw.sha(backup_dir / "state.db") == original
    again = kw.run(home, {})
    assert again.returncode == 0, again.stdout + again.stderr
    led = json.loads(layout.migration_json.read_text())
    assert led["backup"]["sha256"] == original and led["backup"]["byte_identical"] is True
    assert led["kept_legacy"] is None and kw.provider(home) == "sqlite-v2"


def test_a_kill_while_normalising_the_private_copy_leaves_the_source_and_reruns(home):
    """The drifted source is migrated from a private copy of its backup brought up to date by main's open-time
    upkeep; a kill there redoes P1 on the rerun, and the source stays byte-identical."""
    original = kw.sha(home / "state.db")
    done = kw.run(home, {"kind": "point", "target": "P1:normalised", "marker": str(home.parent / "m.json")})
    assert done.returncode == -9, done.stdout + done.stderr
    layout = Layout(home)
    assert "resumable_subagents" in _tables(layout.source_copy)
    assert kw.sha(home / "state.db") == original
    again = kw.run(home, {"kind": "point", "target": "P7:planned", "marker": str(home.parent / "m2.json")})
    assert again.returncode == -9, again.stdout + again.stderr
    led = json.loads(layout.migration_json.read_text())
    assert "resumable_subagents" in led["normalised"] and layout.backups() and len(layout.backups()) == 1
    assert kw.sha(home / "state.db") == original


def test_a_source_written_during_the_backup_is_refused_as_changed(home):
    """A writer that reaches the source while P1 copies it is caught by the fingerprint recheck: exit 1, reason
    ``changed``, nothing switched."""
    done = kw.run(home, {"kind": "write_live", "target": "P1:copied", "home": str(home)})
    assert done.returncode == 1, done.stdout + done.stderr
    assert "(changed)" in done.stdout
    assert kw.provider(home) == "sqlite" and kw.store_kind(home / "state.db") == "legacy"
    assert not Layout(home).staged_dir.exists()
