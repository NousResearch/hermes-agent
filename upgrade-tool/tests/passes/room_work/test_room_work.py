import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path
from stat import S_IMODE
from unittest.mock import Mock

import harness
import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import View, discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, recover, run
from hermes_upgrade.passes import plan, registry, room_work
from hermes_upgrade.passes.api import Group, Registry, Slot, Variant

NAME = "room-work"
SRC, PEND, INV = ("hosted_room_work_records_source", "hosted_room_work_records_pending",
                  "hosted_room_work_records_invalid")
WORK = (SRC, PEND, INV)
LOCAL = "install:0123456789abcdef0123456789abcdef"
# Fields of a version-1 record (v0.22.1:gateway/hosted_room_work_records.py:34-35,143-174), built by hand.
LIMITS = ["process_local_approvals_not_captured", "field_journals_not_captured",
          "external_effects_not_captured", "absent_record_is_not_non_admission", "not_execution_checkpoint"]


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
    """Work tables, their indexes and triggers, and the authority trigger on hosted_rooms."""
    return sql(path, "SELECT type,name,tbl_name,sql FROM sqlite_master WHERE tbl_name IN (?,?,?)"
                     " OR name LIKE 'trg_work_authority_transition_%' ORDER BY name", WORK)


def record(room, *, revision=1, home=LOCAL):
    body = {"version": 1, "room_id": room, "home_install_id": home,
            "authority": {"gateway_id": home, "epoch": 1},
            "roster_sha256": "a" * 64, "history": {"seq": 0, "event_sha256": "b" * 64},
            "availability": "available", "reason": None, "tasks": [], "receipts": [],
            "stop": {"closing": False, "revocation_complete": False, "seq": 0, "cancel_id": None},
            "limitations": LIMITS}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    full = {**body, "revision": revision, "digest": hashlib.sha256(text.encode()).hexdigest()}
    return full, json.dumps(full, sort_keys=True, separators=(",", ":"))


def stage_store(tmp_path, lineage, release, name="shared-state.db"):
    """A store as the release itself left it (independent oracle for exact trigger and table text)."""
    root = harness.stage(lineage, release, tmp_path / f"stage-{release}")
    return root / name


def legacy_store(path):
    """Work tables older than the producer layout, with a cleanup trigger the rebuild must restore."""
    sql(path, "CREATE TABLE hosted_rooms(room_id TEXT PRIMARY KEY, authority_gateway_id TEXT,"
              " authority_epoch INTEGER, disbanded_at REAL)")
    sql(path, f"CREATE TABLE {SRC}(room_id TEXT PRIMARY KEY, revision INTEGER, digest TEXT,"
              " record_json TEXT)")
    sql(path, f"CREATE TABLE {PEND}(room_id TEXT, revision INTEGER, digest TEXT, record_json TEXT,"
              " target_install_id TEXT, route_generation TEXT, status TEXT,"
              " PRIMARY KEY(room_id, target_install_id))")
    sql(path, f"CREATE TRIGGER legacy_cleanup AFTER DELETE ON {SRC} BEGIN SELECT 1; END")
    sql(path, "INSERT INTO hosted_rooms VALUES ('same', ?, 1, NULL), ('moved', 'install:other', 4, NULL),"
              " ('broken', ?, 1, NULL)", (LOCAL, LOCAL))
    rows = {}
    for room in ("same", "moved", "orphan"):
        full, text = record(room)
        rows[room] = (room, 1, full["digest"], text)
    rows["broken"] = ("broken", 1, "d" * 64, "{not json")
    for row in rows.values():
        sql(path, f"INSERT INTO {SRC} VALUES (?,?,?,?)", row)
    for row, target, status in ((rows["same"], "t1", "pending"), (rows["moved"], "t1", "pending"),
                                (rows["moved"], "t2", "acked"), (rows["orphan"], "t1", "pending")):
        sql(path, f"INSERT INTO {PEND} VALUES (?,?,?,?,?,?,?)", (*row, target, "g1", status))
    return rows


@pytest.mark.parametrize("target", ["0.22.1", "1.0.0"])
def test_source_only_work_survives_earlier_target_beside_old_work(tmp_path, target):
    # v1.0.2:persistence/sqlite/gateway/_hosted_work.py:59-82,159-164
    later = tmp_path / "shared-state.db"
    sql(later, "CREATE TABLE hosted_rooms(room_id TEXT PRIMARY KEY, authority_gateway_id TEXT,"
               " authority_epoch INTEGER, disbanded_at REAL)")
    sql(later, f"CREATE TABLE {SRC}(room_id TEXT, revision INTEGER, digest TEXT, record_json TEXT,"
               " producer_gateway_id TEXT, producer_epoch INTEGER, disposition TEXT,"
               " PRIMARY KEY(room_id,producer_gateway_id,producer_epoch))")
    sql(later, "CREATE TRIGGER trg_work_authority_transition_v3 AFTER UPDATE OF authority_gateway_id,"
               f"authority_epoch ON hosted_rooms BEGIN UPDATE {SRC} SET disposition='historical'"
               " WHERE room_id=NEW.room_id AND disposition='current' AND"
               " (producer_gateway_id!=NEW.authority_gateway_id OR producer_epoch!=NEW.authority_epoch); END")
    before = physical(later)
    sibling = tmp_path / "state.db"
    legacy_store(sibling)
    # A later authority marker on this file must not veto its dormant work family at 0.22.1.
    sql(sibling, "CREATE TABLE hosted_room_owed_revokes(room_id TEXT)")
    evidence = detect(discover(tmp_path))
    assert not execute(tmp_path, target).owed
    assert physical(later) == before
    assert evidence.level("root", f"shared-state.db:{SRC}") == "1.0.1"
    assert evidence.level("root", "state.db") == "0.23.1"
    assert sql(sibling, f"SELECT producer_gateway_id FROM {SRC} WHERE room_id='same'") == [(LOCAL,)]
    assert sql(sibling, f"SELECT disposition FROM {PEND} WHERE room_id='same'") == [("current",)]


def test_legacy_family_rebuilt_with_tagged_producers_and_dispositions(tmp_path):
    """Expected rows derived from v0.22.1:gateway/hosted_room_work_storage.py:39-99 by hand."""
    path = tmp_path / "shared-state.db"
    rows = legacy_store(path)
    assert not execute(tmp_path, "0.22.1").owed
    source = sql(path, f"SELECT room_id,producer_gateway_id,producer_epoch,disposition,record_json FROM {SRC}"
                       " ORDER BY room_id")
    assert source == [("broken", "", 0, "invalid", "{not json"),
                      ("moved", LOCAL, 1, "historical", rows["moved"][3]),
                      ("same", LOCAL, 1, "current", rows["same"][3])]
    pending = sql(path, f"SELECT room_id,target_install_id,producer_gateway_id,disposition,status FROM {PEND}"
                        " ORDER BY room_id,target_install_id")
    assert pending == [("moved", "t1", LOCAL, "superseded_authority", "pending"),
                       ("moved", "t2", LOCAL, "historical", "acked"),
                       ("same", "t1", LOCAL, "current", "pending")]
    invalid = sql(path, "SELECT source_table,room_id,record_json,target_install_id,status,disposition"
                        f" FROM {INV} ORDER BY evidence_id")
    assert invalid == [(SRC, "orphan", rows["orphan"][3], None, None, "invalid"),
                       (PEND, "orphan", rows["orphan"][3], "t1", "pending", "invalid")]
    assert sql(path, "SELECT name FROM sqlite_master WHERE name='legacy_cleanup'") == [("legacy_cleanup",)]
    names = {row[1] for row in catalog(path)}
    assert {"trg_work_authority_transition_v2", "trg_work_pending_outcome_v2", "trg_work_invalid_insert",
            f"trg_{SRC}_budget_v4_insert", f"trg_{PEND}_replace_v2"} <= names
    with pytest.raises(sqlite3.IntegrityError, match="invalid work evidence is immutable"):
        sql(path, f"DELETE FROM {INV}")
    before = physical(path)
    assert not execute(tmp_path, "0.22.1").owed
    assert physical(path) == before


def test_final_era_converts_only_the_source_table(tmp_path):
    """v1.0.1:persistence/sqlite/gateway/_hosted_work.py:59-104: pending stays legacy and untouched."""
    path = tmp_path / "state.db"
    legacy_store(path)
    pending = sql(path, f"SELECT * FROM {PEND} ORDER BY room_id, target_install_id")
    pending_sql = sql(path, f"SELECT sql FROM sqlite_master WHERE name='{PEND}'")
    assert not execute(tmp_path, "1.0.2").owed
    assert sql(path, f"SELECT * FROM {PEND} ORDER BY room_id, target_install_id") == pending
    assert sql(path, f"SELECT sql FROM sqlite_master WHERE name='{PEND}'") == pending_sql
    assert sql(path, f"SELECT room_id, disposition FROM {SRC} ORDER BY room_id") == [
        ("broken", "invalid"), ("moved", "historical"), ("same", "current")]
    assert sql(path, f"SELECT source_table FROM {INV}") == [(SRC,)]
    names = {row[1] for row in catalog(path)}
    assert "trg_work_authority_transition_v3" in names and "trg_work_authority_transition_v2" not in names
    assert not any(PEND in name for name in names if name.startswith("trg_"))


@pytest.mark.parametrize("target", ["1.0.1", "1.0.2"])
def test_released_family_gets_final_budget_and_v3_authority(tmp_path, target):
    """Old family exactly as 1.0.0 left it; expected text is what the 1.0.1 release itself stored."""
    old = stage_store(tmp_path, "0.20.0", "1.0.0")
    new = stage_store(tmp_path, "0.20.0", target)
    path = tmp_path / "shared-state.db"
    shutil.copyfile(old, path)
    sql(path, "INSERT INTO hosted_rooms(room_id,name,members_json,authority_gateway_id,authority_epoch,"
              "revision,next_seq,created_at,updated_at) VALUES ('r','R','[]',?,1,1,1,0,0)", (LOCAL,))
    full, text = record("r")
    sql(path, f"INSERT INTO {SRC} VALUES ('r',1,?,?,?,1,'current')", (full["digest"], text, LOCAL))
    sql(path, f"INSERT INTO {PEND} VALUES ('r',1,?,?,?,1,'current','t','g','pending')",
        (full["digest"], text, LOCAL))
    assert not execute(tmp_path, target).owed
    assert catalog(path) == catalog(new)
    sql(path, "UPDATE hosted_rooms SET authority_gateway_id='install:next', authority_epoch=2"
              " WHERE room_id='r'")
    assert sql(path, f"SELECT disposition FROM {SRC}") == [("historical",)]
    assert sql(path, f"SELECT disposition FROM {PEND}") == [("current",)]


@pytest.mark.parametrize("target", ["0.22.1", "1.0.0", "1.0.2"])
def test_absent_and_complete_families_are_not_written(tmp_path, target):
    bare = tmp_path / "state.db"
    sql(bare, "CREATE TABLE hosted_rooms(room_id TEXT PRIMARY KEY)")
    complete = tmp_path / "shared-state.db"
    shutil.copyfile(stage_store(tmp_path, "0.20.0", target), complete)
    before = physical(bare), physical(complete)
    assert not execute(tmp_path, target).owed
    assert (physical(bare), physical(complete)) == before


@pytest.mark.parametrize("target", ["0.22.1", "1.0.2"])
def test_guarded_invalid_table_rolls_back_the_whole_initializer(tmp_path, target):
    """The tagged orphan insert meets the release's own immutable-evidence guard."""
    path, sibling = tmp_path / "shared-state.db", tmp_path / "state.db"
    legacy_store(path)
    legacy_store(sibling)
    sql(path, f"CREATE TABLE {INV}(evidence_id INTEGER PRIMARY KEY, source_table TEXT NOT NULL,"
              " room_id TEXT NOT NULL, revision INTEGER NOT NULL, digest TEXT NOT NULL,"
              " record_json TEXT NOT NULL, target_install_id TEXT, route_generation TEXT, status TEXT,"
              " disposition TEXT NOT NULL CHECK(disposition='invalid'))")
    sql(path, f"CREATE TRIGGER trg_work_invalid_insert BEFORE INSERT ON {INV}"
              " BEGIN SELECT RAISE(ABORT, 'invalid work evidence is immutable'); END")
    before = physical(path)
    result = execute(tmp_path, target)
    assert len(result.owed) == 1
    if target == "0.22.1":
        assert "shared-state.db" in result.owed[0].message
        assert "invalid work evidence is immutable" in result.owed[0].message
    else:
        assert "rooms-work-source-schema (IntegrityError)" in result.owed[0].message
        assert "invalid work evidence is immutable" not in result.owed[0].message
    assert physical(path) == before
    assert sql(sibling, f"SELECT count(*) FROM {INV}") != [(0,)]


@pytest.mark.parametrize("target", ["1.0.1", "1.0.2"])
def test_caught_orphan_preservation_leaves_caller_facts_and_does_not_retry(tmp_path, target):
    # v1.0.2:persistence/sqlite/gateway/_hosted_work.py:45-55,83-88,349-375
    path = tmp_path / "shared-state.db"
    legacy_store(path)
    sql(path, f"CREATE TABLE {INV}(source_table, room_id, revision, digest, record_json, disposition)")
    sql(path, f"CREATE TRIGGER refuse BEFORE INSERT ON {INV}"
              " BEGIN SELECT RAISE(ABORT, 'private evidence'); END")
    sql(path, "CREATE TABLE caller(facts INTEGER)")
    sql(path, "INSERT INTO caller VALUES (0)")
    before = catalog(path), sql(path, f"SELECT * FROM {SRC} ORDER BY room_id")
    attempts = []

    @contextmanager
    def opener(ctx, member, write, machine):
        with room_work.BINDING.open_work(ctx, member, write, machine) as (db, memory):
            if write:
                db.set_trace_callback(lambda statement: attempts.append(statement))
            yield db, memory

    # Like test_caught.py: force a fixed-point reopen with independent caller work.
    def pending(db, state):
        return db.execute("SELECT facts FROM caller").fetchone()[0] < 2

    def advance(db, state):
        if pending(db, state):
            db.execute("UPDATE caller SET facts=facts+1")

    slots = (*plan.PLANS[target][NAME], Slot("caller", None, target))
    binding = replace(room_work.BINDING, open_work=opener, groups={
        target: (Group(slots[0].name, "caller", "atomic", "fixture"),),
    })
    compiled = Registry({target: {NAME: slots}}, plan.PASSES, {NAME: binding}, (
        *(v for v in room_work.VARIANTS if v.since == "1.0.1"),
        Variant("caller", target, pending, run=advance),
    ))
    install = discover(tmp_path)
    source = RELEASES[RELEASES.index(target) - 1]
    result = run(install, [Migration(source, target, compiled.steps(target))],
                 reporter=Mock(spec=Reporter), evidence=detect(install))
    assert sql(path, "SELECT facts FROM caller") == [(2,)]
    assert attempts.count(f"DROP TABLE {SRC}") == 1
    assert (catalog(path), sql(path, f"SELECT * FROM {SRC} ORDER BY room_id")) == before
    assert not sql(path, f"SELECT * FROM {INV}")
    assert [(o.kind, o.message) for o in result.owed] == [
        ("damaged", "room-work: Left unconverted, as the release leaves it: "
         "rooms-work-source-schema (IntegrityError), rooms-work-authority-v3 (IntegrityError)"),
    ]


def test_late_authority_failure_unwinds_source_and_converts_sibling(tmp_path):
    # v1.0.2:persistence/sqlite/gateway/_hosted_work.py:45-55,158-164,349-375
    path, sibling = tmp_path / "shared-state.db", tmp_path / "state.db"
    sql(path, f"CREATE TABLE {SRC}(room_id, revision, digest, record_json)")
    # Empty source rebuild succeeds, but no hosted_rooms exists for CREATE TRIGGER.
    legacy_store(sibling)
    before = physical(path)
    result = execute(tmp_path, "1.0.2")
    assert physical(path) == before
    assert sql(sibling, f"SELECT room_id FROM {INV}") == [("orphan",)]
    assert [(o.kind, o.message) for o in result.owed] == [
        ("damaged", "room-work: Left unconverted, as the release leaves it: "
         "rooms-work-source-schema (OperationalError), rooms-work-authority-v3 (OperationalError)"),
    ]


def test_staging_failure_is_fatal_with_cause(tmp_path, monkeypatch):
    path = tmp_path / "shared-state.db"
    legacy_store(path)
    before = physical(path)
    failure = OSError("work stage failed")

    def fail(_home, _key):
        raise failure

    monkeypatch.setattr(View, "store", fail)
    with pytest.raises(MigrationRolledBackError, match="work stage failed") as caught:
        execute(tmp_path, "1.0.2")
    assert caught.value.__cause__ is failure
    assert physical(path) == before


def test_crash_recover(tmp_path):
    path = tmp_path / "shared-state.db"
    legacy_store(path)
    expected = tmp_path / "expected"
    expected.mkdir()
    legacy_store(expected / "shared-state.db")
    assert not execute(expected, "0.22.1").owed
    child = subprocess.run(
        [sys.executable, "-c", "import sys; from pathlib import Path; from test_room_work import execute; "
         "execute(Path(sys.argv[1]), sys.argv[2])", str(tmp_path), "0.22.1"],
        cwd=Path(__file__).parent, capture_output=True, timeout=60,
        env={**os.environ, "HERMES_UPGRADE_CRASH_IN_OP": "0",
             "PYTHONPATH": os.pathsep.join([str(Path(harness.__file__).parent),
                                            os.environ.get("PYTHONPATH", "")])},
        check=False,
    )
    assert child.returncode == 70, child.stderr
    result = recover(discover(tmp_path), reporter=Mock(spec=Reporter))
    assert result and result.outcome == "completed"
    assert catalog(path) == catalog(expected / "shared-state.db")
    for table in WORK:
        assert sql(path, f"SELECT * FROM {table} ORDER BY 1,2") == sql(
            expected / "shared-state.db", f"SELECT * FROM {table} ORDER BY 1,2")
