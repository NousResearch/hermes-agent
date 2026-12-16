import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from stat import S_IMODE
from unittest.mock import Mock

import pytest
from attach_oracle import STATEMENTS

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import View, discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, recover, run
from hermes_upgrade.passes import registry

NAME = "room-attachments"
BLOBS, ATTACHMENTS, VIEWER, CATALOG, *INDEXES = STATEMENTS
# An older family the tagged ALTERs still convert: the 0.22.1 table without its two later columns.
OLD = ATTACHMENTS.replace(
    "\n                viewer_access INTEGER NOT NULL DEFAULT 0 CHECK (viewer_access IN (0, 1)),", "")
# Expected folds, derived by hand from v0.22.1:gateway/hosted_room_attachments.py:1357-1363.
NAMES = {"Report.PDF": "report.pdf", "Écho": "echo", "Straße.txt": "strasse.txt", "ﬁle": "file",
         "ÅNGSTRÖM": "angstrom", "日本": "日本", "": ""}


def execute(root, target, name=NAME):
    install = discover(root)
    (step,) = (step for step in registry.steps(target) if step.id == name)
    source = RELEASES[RELEASES.index(target) - 1]
    return run(install, [Migration(source, target, (step,))], reporter=Mock(spec=Reporter),
               evidence=detect(install))


def sql(path, statement, args=()):
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        return db.execute(statement, args).fetchall()


def physical(path):
    info = path.stat()
    return path.read_bytes(), info.st_ino, S_IMODE(info.st_mode), info.st_mtime_ns


def catalog(path):
    return sql(path, "SELECT type,name,tbl_name,sql FROM sqlite_master"
                     " WHERE tbl_name LIKE 'hosted_room_attachment%' ORDER BY name")


def table(path):
    return sql(path, "SELECT * FROM hosted_room_attachments ORDER BY attachment_id")


def old_family(path, names, *, viewer=False):
    sql(path, "CREATE TABLE hosted_rooms(room_id TEXT PRIMARY KEY)")
    sql(path, BLOBS)
    sql(path, ATTACHMENTS if viewer else OLD)
    sql(path, "INSERT INTO hosted_room_attachment_blobs VALUES ('blob_1', 'sha', 3, 1, 1.0)")
    for i, name in enumerate(names):
        sql(path, "INSERT INTO hosted_room_attachments(attachment_id, upload_id, room_id, event_id, kind,"
                  " name, size, mime, sha256, blob_id, state, created_at, updated_at)"
                  " VALUES (?, ?, 'r', NULL, 'file', ?, 3, 'text/plain', 'sha', 'blob_1', 'committed',"
                  " 1.0, 2.0)",
            (f"att_{i:032x}", f"up{i}", name))


def oracle(path, folded):
    """The tagged initializer, applied by hand: the ALTERs as stored, then the expected folds."""
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(BLOBS)
        db.execute(ATTACHMENTS)
        columns = {row[1] for row in db.execute("PRAGMA table_info(hosted_room_attachments)")}
        if "viewer_access" not in columns:
            db.execute(VIEWER)
        if "catalog_name" not in columns:
            db.execute(CATALOG)
            for key, value in folded.items():
                db.execute("UPDATE hosted_room_attachments SET catalog_name=? WHERE name=?", (value, key))
        for statement in INDEXES:
            db.execute(statement)
        db.execute("COMMIT")


@pytest.mark.parametrize("target", ["0.22.1", "0.23.2", "0.23.3", "1.0.2"])
@pytest.mark.parametrize("viewer", [False, True])
def test_old_family_gains_columns_folded_names_and_indexes(tmp_path, target, viewer):
    path, expected = tmp_path / "shared-state.db", tmp_path / "oracle.db"
    old_family(path, list(NAMES), viewer=viewer)
    shutil.copyfile(path, expected)
    oracle(expected, NAMES)
    assert not execute(tmp_path, target).owed
    assert catalog(path) == catalog(expected)
    assert table(path) == table(expected)
    folded = sql(path, "SELECT name, catalog_name FROM hosted_room_attachments")
    assert dict(folded) == NAMES
    assert {row[0] for row in sql(path, "SELECT viewer_access FROM hosted_room_attachments")} == {0}
    assert sql(path, "SELECT * FROM hosted_room_attachment_blobs") == [("blob_1", "sha", 3, 1, 1.0)]
    before = physical(path)
    assert not execute(tmp_path, target).owed
    assert physical(path) == before


def test_fill_pages_every_row_once(tmp_path):
    path = tmp_path / "state.db"
    old_family(path, [f"Ünit {i}" for i in range(1300)])
    assert not execute(tmp_path, "1.0.2").owed
    assert sql(path, "SELECT count(*) FROM hosted_room_attachments WHERE catalog_name='unit '||"
                     "CAST(CAST(substr(upload_id, 3) AS INTEGER) AS TEXT)") == [(1300,)]


def test_existing_catalog_column_is_never_refolded(tmp_path):
    """Only the first ADD folds names (v0.22.1:...attachments.py:395-402); NULL and stale values stay."""
    path = tmp_path / "shared-state.db"
    old_family(path, ["Écho", "Second"], viewer=True)
    sql(path, CATALOG)
    sql(path, "UPDATE hosted_room_attachments SET catalog_name='stale' WHERE name='Second'")
    rows = table(path)
    assert not execute(tmp_path, "1.0.2").owed
    assert table(path) == rows
    assert {row[1] for row in catalog(path) if row[0] == "index"} >= {
        "idx_hosted_room_attachments_room_state", "idx_hosted_room_attachments_expiry",
        "idx_hosted_room_attachments_event"}


@pytest.mark.parametrize("target", ["0.22.1", "1.0.2"])
def test_family_is_never_created_and_complete_family_is_not_written(tmp_path, target):
    bare, complete = tmp_path / "state.db", tmp_path / "shared-state.db"
    sql(bare, "CREATE TABLE hosted_rooms(room_id TEXT PRIMARY KEY)")
    old_family(complete, ["A"], viewer=True)
    oracle(complete, {"A": "a"})
    sql(complete, CATALOG.replace("catalog_name TEXT", "unrelated TEXT"))
    before = physical(bare), physical(complete)
    assert not execute(tmp_path, target).owed
    assert (physical(bare), physical(complete)) == before
    assert not list(tmp_path.glob("hosted-room-attachments"))


def test_blobs_only_family_gets_its_missing_declarations(tmp_path):
    path, expected = tmp_path / "shared-state.db", tmp_path / "oracle.db"
    for p in (path, expected):
        sql(p, BLOBS)
    oracle(expected, {})
    assert not execute(tmp_path, "0.22.1").owed
    assert catalog(path) == catalog(expected)


@pytest.mark.parametrize("target", ["0.22.1", "1.0.2"])
def test_index_collision_rolls_back_the_whole_initializer(tmp_path, target):
    """The release raises out of its BEGIN IMMEDIATE (v0.22.1:...attachments.py:326-333;
    v1.0.2:_hosted_store.py:150-160), so nothing of this file's conversion remains."""
    path, sibling = tmp_path / "shared-state.db", tmp_path / "state.db"
    old_family(path, ["Écho"])
    old_family(sibling, ["Écho"])
    sql(path, "CREATE TABLE idx_hosted_room_attachments_expiry(x)")
    before = physical(path)
    result = execute(tmp_path, target)
    assert len(result.owed) == 1 and "shared-state.db" in result.owed[0].message
    assert "already a table named idx_hosted_room_attachments_expiry" in result.owed[0].message
    assert physical(path) == before
    assert sql(sibling, "SELECT catalog_name FROM hosted_room_attachments") == [("echo",)]


def test_undecodable_name_stops_before_any_change(tmp_path):
    path = tmp_path / "shared-state.db"
    old_family(path, ["ok"])
    sql(path, "UPDATE hosted_room_attachments SET name=CAST(X'FF' AS TEXT)")
    before = physical(path)
    result = execute(tmp_path, "1.0.2")
    assert len(result.owed) == 1
    assert physical(path) == before


def test_staging_failure_is_fatal_with_cause(tmp_path, monkeypatch):
    path = tmp_path / "shared-state.db"
    old_family(path, ["A"])
    before = physical(path)
    failure = OSError("attachment stage failed")

    def fail(_home, _key):
        raise failure

    monkeypatch.setattr(View, "store", fail)
    with pytest.raises(MigrationRolledBackError, match="attachment stage failed") as caught:
        execute(tmp_path, "1.0.2")
    assert caught.value.__cause__ is failure
    assert physical(path) == before


def test_crash_recover(tmp_path):
    path, expected = tmp_path / "shared-state.db", tmp_path / "oracle.db"
    old_family(path, list(NAMES))
    shutil.copyfile(path, expected)
    oracle(expected, NAMES)
    child = subprocess.run(
        [sys.executable, "-c", "import sys; from pathlib import Path; "
         "from test_room_attachments import execute; execute(Path(sys.argv[1]), sys.argv[2])",
         str(tmp_path), "0.22.6"],
        cwd=Path(__file__).parent, capture_output=True, timeout=60,
        env={**os.environ, "HERMES_UPGRADE_CRASH_IN_OP": "0"}, check=False,
    )
    assert child.returncode == 70, child.stderr
    result = recover(discover(tmp_path), reporter=Mock(spec=Reporter))
    assert result and result.outcome == "completed"
    assert catalog(path) == catalog(expected)
    assert table(path) == table(expected)
