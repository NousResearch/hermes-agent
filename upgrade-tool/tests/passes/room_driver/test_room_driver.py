import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from stat import S_IMODE
from unittest.mock import Mock

import driver_oracle as driver
import pytest
import replica_oracle as replica

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import View, discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, recover, run
from hermes_upgrade.passes import registry


def execute(root, target, name):
    install = discover(root)
    (step,) = (step for step in registry.steps(target) if step.id == name)
    source = RELEASES[RELEASES.index(target) - 1]
    return run(install, [Migration(source, target, (step,))], reporter=Mock(spec=Reporter),
               evidence=detect(install))


def sql(path, statement):
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        return db.execute(statement).fetchall()


NAMES = ("room-driver", "room-replica")
TASK = "hosted_room_driver_tasks"
STATUS_INDEX = "idx_hosted_room_driver_tasks_status"
PARENT = "CREATE TABLE hosted_rooms(room_id TEXT PRIMARY KEY)"


def physical(path):
    info = path.stat()
    return path.read_bytes(), info.st_ino, S_IMODE(info.st_mode), info.st_mtime_ns


def ddl_for(target, name):
    if name == "room-replica":
        return replica.REPLICA_FIRST if target == "0.21.0" else replica.REPLICA
    task, lease, index = ((driver.TASK_FIRST, driver.LEASE_FIRST, driver.INDEX_FIRST) if target == "0.21.0"
                          else (driver.TASK, driver.LEASE, driver.INDEX))
    return lease, task.format(table=TASK), index.format(if_not_exists="IF NOT EXISTS ")


def catalog(path, name):
    patterns = ("hosted_room_driver_%", "idx_hosted_room_driver_%") if name == "room-driver" else (
        "hosted_room_replica%", "idx_hosted_room_replica%",
    )
    return sql(path, "SELECT type,name,tbl_name,sql FROM sqlite_master WHERE "
                     f"tbl_name LIKE '{patterns[0]}' OR name LIKE '{patterns[1]}' ORDER BY name")


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("target", ["0.21.0", "0.21.1", "0.22.7", "1.0.2"])
def test_first_touch_declares_exact_tagged_tables(tmp_path, name, target):
    path, oracle = tmp_path / "shared-state.db", tmp_path / "oracle.db"
    for p in (path, oracle):
        sql(p, PARENT)
    for statement in ddl_for(target, name):
        sql(oracle, statement)
    assert not execute(tmp_path, target, name).owed
    assert catalog(path, name) == catalog(oracle, name)
    assert all(sql(path, f"SELECT * FROM {object_name}") == []
               for kind, object_name, *_ in catalog(path, name) if kind == "table")
    before = physical(path)
    assert not execute(tmp_path, target, name).owed
    assert physical(path) == before


@pytest.mark.parametrize("name", NAMES)
def test_crash_recovers_child_declarations(tmp_path, name):
    # v1.0.2:persistence/sqlite/gateway/hosted_room_driver.py:154-163 and
    # v1.0.2:persistence/sqlite/gateway/hosted_room_replicas.py:50-72.
    root, control = tmp_path / "interrupted", tmp_path / "control"
    root.mkdir()
    stores = ("state.db", "shared-state.db")
    for key in stores:
        sql(root / key, PARENT)
        sql(root / key, f"INSERT INTO hosted_rooms VALUES ('{key}')")
    shutil.copytree(root, control)
    oracle = tmp_path / "oracle.db"
    sql(oracle, PARENT)
    for statement in ddl_for("1.0.2", name):
        sql(oracle, statement)
    assert not execute(control, "1.0.2", name).owed

    child = subprocess.run(
        [sys.executable, "-c",
         "import sys; from pathlib import Path; from test_room_driver import execute; "
         "execute(Path(sys.argv[1]), '1.0.2', sys.argv[2])", str(root), name],
        cwd=Path(__file__).parent, capture_output=True, check=False, timeout=30,
        env={**os.environ, "HERMES_UPGRADE_CRASH_IN_OP": "0"},
    )
    assert child.returncode == 70, child.stderr
    result = recover(discover(root), reporter=Mock(spec=Reporter))
    assert result and result.outcome == "completed"
    for key in stores:
        path = root / key
        assert path.read_bytes() == (control / key).read_bytes()
        assert catalog(path, name) == catalog(oracle, name)
        assert sql(path, "SELECT * FROM hosted_rooms") == [(key,)]
        for kind, table, *_ in catalog(oracle, name):
            if kind == "table":
                assert sql(path, f"SELECT * FROM {table}") == []
    before = [physical(root / key) for key in stores]
    assert not execute(root, "1.0.2", name).owed
    assert [physical(root / key) for key in stores] == before


@pytest.mark.parametrize("name", NAMES)
def test_absent_store_and_plain_session_holder(tmp_path, name):
    assert not execute(tmp_path, "1.0.2", name).owed
    assert not list(tmp_path.glob("*.db"))
    path = tmp_path / "state.db"
    sql(path, "CREATE TABLE sessions(id TEXT PRIMARY KEY)")
    before = physical(path)
    assert not execute(tmp_path, "1.0.2", name).owed
    assert physical(path) == before


@pytest.mark.parametrize("name", NAMES)
def test_staging_failure_is_fatal_with_cause(tmp_path, name, monkeypatch):
    path = tmp_path / "shared-state.db"
    sql(path, PARENT)
    before = physical(path)
    failure = OSError("room child stage failed")

    def fail(_home, _key):
        raise failure

    monkeypatch.setattr(View, "store", fail)
    with pytest.raises(MigrationRolledBackError, match="room child stage failed") as caught:
        execute(tmp_path, "1.0.2", name)
    assert caught.value.__cause__ is failure
    assert physical(path) == before


@pytest.mark.parametrize("target", ["0.21.0", "0.22.7", "0.23.3", "1.0.2"])
@pytest.mark.parametrize("variant", [TASK, "hosted_room_driver_leases", STATUS_INDEX])
def test_driver_case_variant_initializes_without_rebuild(tmp_path, target, variant):
    # v2026.8.31:gateway/hosted_room_driver.py:400-473; v0.22.7:gateway/hosted_room_driver.py:273-315;
    # v1.0.2:persistence/sqlite/gateway/hosted_room_driver.py:154-224. Exact names gate the rebuild,
    # but SQLite resolves CREATE IF NOT EXISTS and validation PRAGMAs case-insensitively.
    path = tmp_path / "shared-state.db"
    sql(path, PARENT)
    lease, task, index = ddl_for(target, "room-driver")
    if variant != TASK:
        task = task.replace(", 'deferred', 'stopping'", "")  # obsolete CHECK alone isn't enough
    sql(path, lease.replace(variant, variant.upper()))
    sql(path, task.replace(variant, variant.upper()))
    sql(path, index.replace(STATUS_INDEX, STATUS_INDEX.upper()) if variant == STATUS_INDEX else index)
    sql(path, f"CREATE INDEX task_note_index ON {TASK}(task_id)")
    before = physical(path)
    assert not execute(tmp_path, target, "room-driver").owed
    expected = {"task_note_index", STATUS_INDEX.upper() if variant == STATUS_INDEX else STATUS_INDEX}
    assert {row[1] for row in sql(path, f"PRAGMA index_list({TASK})")} >= expected
    assert physical(path) == before


@pytest.mark.parametrize("target", ["0.21.0", "0.22.7", "0.23.3", "1.0.2"])
@pytest.mark.parametrize("bad_lease", [False, True])
def test_driver_rebuild_copy_and_validation_boundary(tmp_path, target, bad_lease):
    path, oracle, sibling = (tmp_path / f for f in ("shared-state.db", "oracle.db", "state.db"))
    for p in (path, sibling):
        sql(p, PARENT)
    lease, task, index = ddl_for(target, "room-driver")
    sql(path, lease.replace("released_at REAL", "not_released_at REAL") if bad_lease else lease)
    sql(path, task.replace(", 'deferred', 'stopping'", ""))
    sql(path, index)
    sql(path, f"CREATE INDEX task_note_index ON {TASK}(task_id)")
    sql(path, "INSERT INTO hosted_rooms VALUES ('r')")
    sql(path, f"""INSERT INTO {TASK}(room_id,task_id,thread_id,turn_id,source_event_seq,
             payload_json,payload_digest,status,created_at,updated_at,run_gateway_id,result_json)
             VALUES ('r','task','thread','turn',1,'{{}}','digest','queued',2,3,'old','[]')""")
    shutil.copyfile(path, oracle)
    before = physical(path)
    # v2026.8.31:gateway/hosted_room_driver.py:426-462; final:191-224.
    with closing(sqlite3.connect(oracle, autocommit=True)) as db:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE")
        db.execute("DROP INDEX IF EXISTS idx_hosted_room_driver_tasks_status")
        db.execute(task.replace(f" {TASK} (", f" {TASK}_next (", 1))
        db.execute(f"INSERT INTO {TASK}_next SELECT * FROM {TASK}")
        db.execute(f"DROP TABLE {TASK}")
        db.execute(f"ALTER TABLE {TASK}_next RENAME TO {TASK}")
        db.execute(index.replace("IF NOT EXISTS ", ""))
        db.execute("ROLLBACK" if bad_lease and target in {"0.23.3", "1.0.2"} else "COMMIT")
    result = execute(tmp_path, target, "room-driver")
    assert len(result.owed) == int(bad_lease)
    if bad_lease:
        assert "shared-state.db" in result.owed[0].message and TASK in result.owed[0].message
    assert catalog(path, "room-driver") == catalog(oracle, "room-driver")
    assert sql(path, f"SELECT * FROM {TASK}") == sql(oracle, f"SELECT * FROM {TASK}")
    assert sql(sibling, f"SELECT * FROM {TASK}") == []
    if bad_lease and target in {"0.23.3", "1.0.2"}:
        assert physical(path) == before
    if not bad_lease:
        for status in ("stopping", "deferred"):
            sql(oracle, f"UPDATE {TASK} SET status='{status}'")
        after = physical(path)
        assert not execute(tmp_path, target, "room-driver").owed
        assert physical(path) == after


@pytest.mark.parametrize("target", ["0.21.0", "0.22.7", "0.23.3", "1.0.2"])
def test_replica_commits_only_tagged_prefix_on_collision(tmp_path, target):
    path, oracle, sibling = (tmp_path / f for f in ("shared-state.db", "oracle.db", "state.db"))
    for p in (path, sibling):
        sql(p, PARENT)
    sql(path, "CREATE INDEX hosted_room_replica_events ON hosted_rooms(room_id)")
    shutil.copyfile(path, oracle)
    before = physical(path)
    statements = ddl_for(target, "room-replica")
    with closing(sqlite3.connect(oracle, autocommit=True)) as db:
        if target in {"0.23.3", "1.0.2"}:
            db.execute("BEGIN IMMEDIATE")
        db.execute(statements[0])
        with pytest.raises(sqlite3.OperationalError, match="already an index named"):
            db.execute(statements[1])
        if db.in_transaction:
            db.execute("ROLLBACK")
    result = execute(tmp_path, target, "room-replica")
    assert len(result.owed) == 1 and "shared-state.db" in result.owed[0].message
    assert "hosted_room_replica_events" in result.owed[0].message
    assert catalog(path, "room-replica") == catalog(oracle, "room-replica")
    if target in {"0.23.3", "1.0.2"}:
        assert physical(path) == before
    assert sql(sibling, "SELECT * FROM hosted_room_replica_events") == []
