import shutil
import sqlite3
from contextlib import closing
from stat import S_IMODE
from unittest.mock import Mock

import pytest
from policy_oracle import BY_TAG

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import View, discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, run
from hermes_upgrade.passes import registry

NAME = "room-policy"
PARENT = """CREATE TABLE hosted_rooms(room_id TEXT PRIMARY KEY);
CREATE TABLE hosted_room_events(room_id TEXT, seq INTEGER, event_id TEXT, kind TEXT, actor_json TEXT,
    authority_epoch INTEGER, payload_json TEXT, created_at REAL, PRIMARY KEY(room_id, seq))"""
# v0.22.6:gateway/hosted_room_policy_checkpoint.py:126-128 (same in v1.0.2 hosted_room_policy.py:101-103).
UPSERT = """INSERT INTO hosted_room_policy_capacity(singleton, max_active_events) VALUES (1, 64)
    ON CONFLICT(singleton) DO UPDATE SET
    max_active_events=MAX(max_active_events, excluded.max_active_events)"""
TARGETS = ["0.21.0", "0.21.1", "0.22.2", "0.22.1", "0.22.5", "0.22.6", "0.23.2", "0.23.3", "1.0.2"]


def after(target, first):
    return RELEASES.index(target) >= RELEASES.index(first)


def cell(target):
    """Independent per-target choice of the tagged statement list (DATA order, not version order)."""
    if target == "0.21.0":
        return BY_TAG["0.21.0"]
    if after(target, "0.22.6"):
        assert BY_TAG["0.22.6"] == BY_TAG["1.0.2"]
        return BY_TAG["0.22.6"]
    if after(target, "0.22.1"):
        return BY_TAG["0.22.1"]
    return BY_TAG["0.21.1"]


def execute(root, target, name=NAME):
    install = discover(root)
    (step,) = (step for step in registry.steps(target) if step.id == name)
    source = RELEASES[RELEASES.index(target) - 1]
    return run(install, [Migration(source, target, (step,))], reporter=Mock(spec=Reporter),
               evidence=detect(install))


def sql(path, statement, args=()):
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        return db.execute(statement, args).fetchall()


def script(path, text):
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.executescript(text)


def physical(path):
    info = path.stat()
    return path.read_bytes(), info.st_ino, S_IMODE(info.st_mode), info.st_mtime_ns


def catalog(path):
    return sql(path, "SELECT type,name,tbl_name,sql FROM sqlite_master WHERE name LIKE '%policy%'"
                     " OR name='idx_hosted_room_user_thread' ORDER BY name")


def capacity(path):
    try:
        return sql(path, "SELECT * FROM hosted_room_policy_capacity")
    except sqlite3.OperationalError:
        return None


def oracle(path, target):
    for statement in cell(target):
        sql(path, statement)
    if after(target, "0.22.6"):
        sql(path, UPSERT)


@pytest.mark.parametrize("key", ["shared-state.db", "state.db"])
@pytest.mark.parametrize("target", TARGETS)
def test_first_touch_declares_exact_tagged_tables(tmp_path, key, target):
    path, expected = tmp_path / key, tmp_path / "oracle.db"
    for p in (path, expected):
        script(p, PARENT)
    oracle(expected, target)
    assert not execute(tmp_path, target).owed
    assert catalog(path) == catalog(expected)
    assert ("idx_hosted_room_user_thread" in str(catalog(path))) == after(target, "0.22.1")
    assert capacity(path) == ([(1, 64)] if after(target, "0.22.6") else None)
    tables = [name for kind, name, *_ in catalog(path)
              if kind == "table" and name != "hosted_room_policy_capacity"]
    assert len(tables) == 7 and all(sql(path, f"SELECT * FROM {t}") == [] for t in tables)
    before = physical(path)
    assert not execute(tmp_path, target).owed
    assert physical(path) == before


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize(("stored", "kept"), [(100, 100), (2**63 - 2, 2**63 - 2), (10, 64)])
def test_capacity_is_never_lowered_or_guessed_upward(tmp_path, stored, kept, late):
    """`late`: a missing tagged index makes the initializer run, so the UPSERT's MAX is exercised."""
    path = tmp_path / "shared-state.db"
    script(path, PARENT)
    oracle(path, "0.22.5")
    sql(path, BY_TAG["0.22.6"][0])
    sql(path, "INSERT INTO hosted_room_policy_capacity VALUES (1, ?)", (stored,))
    if late:
        sql(path, "DROP INDEX idx_hosted_room_user_thread")
    before = physical(path)
    assert not execute(tmp_path, "1.0.2").owed
    assert capacity(path) == [(1, kept)]
    if late:
        assert sql(path, "SELECT name FROM sqlite_master WHERE name='idx_hosted_room_user_thread'")
    elif stored == kept:
        assert physical(path) == before


def test_existing_rows_and_late_declaration_are_kept(tmp_path):
    path = tmp_path / "shared-state.db"
    script(path, PARENT)
    oracle(path, "0.22.2")
    sql(path, "INSERT INTO hosted_rooms VALUES ('r')")
    sql(path, "INSERT INTO hosted_room_events VALUES ('r', 1, 'e', 'message.user', '{}', 1, ?, 1)",
        ('{"thread_id":"t"}',))
    sql(path, "INSERT INTO hosted_room_policy_cursors VALUES ('r', 1, 0, 5)")
    sql(path, "INSERT INTO hosted_room_policy_transcript_state VALUES ('r', 1)")
    rows = {t: sql(path, f"SELECT * FROM {t}") for t in ("hosted_room_policy_cursors",
                                                         "hosted_room_policy_transcript_state")}
    assert not execute(tmp_path, "0.22.1").owed
    assert {t: sql(path, f"SELECT * FROM {t}") for t in rows} == rows
    plan = sql(path, "EXPLAIN QUERY PLAN SELECT seq FROM hosted_room_events WHERE kind='message.user' "
                     "AND room_id='r' AND json_extract(payload_json, '$.thread_id')='t'")
    assert "idx_hosted_room_user_thread" in str(plan)


@pytest.mark.parametrize("target", ["0.21.0", "1.0.2"])
def test_absent_store_and_plain_session_holder(tmp_path, target):
    assert not execute(tmp_path, target).owed
    assert not list(tmp_path.glob("*.db"))
    path = tmp_path / "state.db"
    sql(path, "CREATE TABLE sessions(id TEXT PRIMARY KEY)")
    before = physical(path)
    assert not execute(tmp_path, target).owed
    assert physical(path) == before


def test_staging_failure_is_fatal_with_cause(tmp_path, monkeypatch):
    path = tmp_path / "shared-state.db"
    script(path, PARENT)
    before = physical(path)
    failure = OSError("room policy stage failed")

    def fail(_home, _key):
        raise failure

    monkeypatch.setattr(View, "store", fail)
    with pytest.raises(MigrationRolledBackError, match="room policy stage failed") as caught:
        execute(tmp_path, "1.0.2")
    assert caught.value.__cause__ is failure
    assert physical(path) == before


@pytest.mark.parametrize(("target", "key"), [
    ("0.22.1", "shared-state.db"), ("0.22.6", "state.db"), ("0.23.2", "state.db"),
    ("0.23.3", "shared-state.db"), ("0.23.3", "state.db"), ("1.0.2", "state.db"),
])
def test_malformed_user_payload_keeps_the_tagged_committed_prefix(tmp_path, target, key):
    """The index over message.user payloads raises on malformed JSON. Through 0.23.2 (and on the
    shared file later) every earlier CREATE has already committed; from 0.23.3 the profile holder's
    BEGIN IMMEDIATE rolls the whole preparation back (v1.0.2:persistence/sqlite/_holder.py:976-986)."""
    path, expected = tmp_path / key, tmp_path / "oracle.db"
    other = tmp_path / ("state.db" if key == "shared-state.db" else "shared-state.db")
    for p in (path, other):
        script(p, PARENT)
    sql(path, "INSERT INTO hosted_room_events VALUES ('r', 1, 'e', 'message.user', '{}', 1, '{not json', 1)")
    shutil.copyfile(path, expected)
    before = physical(path)
    atomic = after(target, "0.23.3") and key == "state.db"
    statements = cell(target)
    with closing(sqlite3.connect(expected, autocommit=True)) as db:
        if atomic:
            db.execute("BEGIN IMMEDIATE")
        for statement in statements[:-1]:
            db.execute(statement)
        with pytest.raises(sqlite3.OperationalError, match="malformed JSON"):
            db.execute(statements[-1])
        if atomic:
            db.execute("ROLLBACK")
    result = execute(tmp_path, target)
    assert len(result.owed) == 1
    assert key in result.owed[0].message and "idx_hosted_room_user_thread" in result.owed[0].message
    assert catalog(path) == catalog(expected)
    if atomic:
        assert physical(path) == before
    else:
        assert capacity(path) == ([] if after(target, "0.22.6") else None)
    expected_other = tmp_path / "other-oracle.db"
    script(expected_other, PARENT)
    oracle(expected_other, target)
    assert catalog(other) == catalog(expected_other)


@pytest.mark.parametrize("target", ["0.21.0", "0.22.6", "1.0.2"])
def test_same_named_index_holder_stops_with_one_debt(tmp_path, target):
    path, sibling = tmp_path / "shared-state.db", tmp_path / "state.db"
    for p in (path, sibling):
        script(p, PARENT)
    sql(path, "CREATE INDEX hosted_room_policy_watermarks ON hosted_rooms(room_id)")
    result = execute(tmp_path, target)
    assert len(result.owed) == 1 and "hosted_room_policy_watermarks" in result.owed[0].message
    holder = sql(path, "SELECT type FROM sqlite_master WHERE name='hosted_room_policy_watermarks'")
    assert holder == [("index",)]
    assert sql(sibling, "SELECT count(*) FROM hosted_room_policy_watermarks") == [(0,)]


FK_CONSTRAINTS = {
    "immediate": "NOT DEFERRABLE INITIALLY IMMEDIATE",
    "deferred": "DEFERRABLE INITIALLY DEFERRED",
}


@pytest.mark.parametrize("key", ["state.db", "shared-state.db"])
@pytest.mark.parametrize("constraint", ["immediate", "deferred"])
@pytest.mark.parametrize("target", ["0.23.2", "0.23.3", "1.0.2"])
def test_growth_upsert_runs_on_the_tagged_foreign_key_setting(tmp_path, target, constraint, key):
    """RR-03: from 0.23.3 the writer has foreign keys on (v1.0.2:persistence/sqlite/_holder.py:546-565;
    gateway/_hosted_store.py:72-76) and commits the unit (_holder.py:938-980; _hosted_store.py:143-158),
    so a trigger's orphan row refuses the capacity growth at the UPSERT (immediate) or at COMMIT
    (deferred). Through 0.23.2 foreign keys are off and the same growth commits (here with the
    parent present, so the engine's own foreign-key check has nothing new to refuse)."""
    path = tmp_path / key
    script(path, PARENT)
    oracle(path, "0.22.6")
    sql(path, "UPDATE hosted_room_policy_capacity SET max_active_events=10")
    script(path, f"""CREATE TABLE audit_parent(id INTEGER PRIMARY KEY);
        CREATE TABLE audit(id INTEGER REFERENCES audit_parent(id) {FK_CONSTRAINTS[constraint]});
        CREATE TRIGGER audited AFTER UPDATE ON hosted_room_policy_capacity
        BEGIN INSERT INTO audit VALUES(1); END;""")
    refused = after(target, "0.23.3")
    if not refused:
        sql(path, "INSERT INTO audit_parent VALUES(1)")
    before = catalog(path)
    result = execute(tmp_path, target)
    assert catalog(path) == before
    assert sql(path, "PRAGMA foreign_key_check") == []
    if refused:
        failed = {"immediate": "hosted_room_policy_capacity", "deferred": "commit"}[constraint]
        assert [o.message for o in result.owed] == [
            f"rooms-policy-schema: {key}: {failed}: FOREIGN KEY constraint failed"
        ]
        assert capacity(path) == [(1, 10)]
        assert sql(path, "SELECT * FROM audit") == []
    else:
        assert not result.owed
        assert capacity(path) == [(1, 64)]
        assert sql(path, "SELECT * FROM audit") == [(1,)]
