import json
from functools import cache
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import PassState, StopMember
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.owner_boot_memory import Boot, Memory
from hermes_upgrade.routines.gateway_release_handed_off_receipts import VARIANTS, unresolved_lane_receipts

POLICY = "gateway.local_policy.v1:"
LEGACY = "gateway.local_legacy.v1:"
LANE = ("remote", "telegram", "principal", "room", "group", None, "name", '{}', "profile")


@pytest.fixture(autouse=True)
def disposable_store(db):
    # These row/rollback tests need real transactions, not disk flushes for each fixture INSERT.
    db.execute("PRAGMA synchronous=OFF")


@cache
def machine():
    return Machine.current()


def boot(target, served=True):
    return PassState(target, Mock(spec=HomeView), "state.db", Memory(), Mock(spec=StepContext),
                     Machine.current(), invocation=Boot(served, "default", "/abs/home"))


def seed(db):
    db.execute("CREATE TABLE state_meta(key TEXT PRIMARY KEY, value TEXT)")
    db.execute("""CREATE TABLE sessions(
        id TEXT PRIMARY KEY, session_key TEXT, source TEXT, user_id TEXT, chat_id TEXT,
        chat_type TEXT, thread_id TEXT, display_name TEXT, origin_json TEXT, transport_profile TEXT,
        title TEXT UNIQUE, title_source TEXT, hidden INTEGER, end_reason TEXT)""")
    db.execute("""INSERT INTO sessions VALUES
        ('O','local','gui','old','O','direct','thread','me','old','old','Mine','user',1,NULL)""")
    db.execute("INSERT INTO sessions VALUES ('T',?,?,?,?,?,?,?,?,?,'Auto','llm',0,NULL)", LANE)
    db.executemany("INSERT INTO state_meta VALUES (?,?)", [
        (POLICY + "O", '{"route":"local","entry":{"session_id":"T"},"lineage":["O","T"]}'),
        (LEGACY + "O", "binding"), (POLICY + "Other", '{}'), (LEGACY + "Other", "other"),
    ])


@pytest.fixture(params=VARIANTS, ids=lambda variant: variant.since)
def variant(request):
    return request.param


def test_carry_before_release(db, variant):
    seed(db)
    state = boot(variant.since)
    assert variant.pending(db, state)
    with sqlitex.transaction(db):
        variant.run(db, state)
    assert db.execute("SELECT * FROM sessions ORDER BY id").fetchall() == [
        ("O", *LANE, None, "user", 1, None), ("T", *LANE, "Mine", "user", 1, None),
    ]
    assert dict(db.execute("SELECT * FROM state_meta")) == {POLICY + "Other": '{}', LEGACY + "Other": "other"}
    changes = db.total_changes
    assert not variant.pending(db, boot(variant.since))
    variant.run(db, boot(variant.since))
    assert db.total_changes == changes


def receipt(db, **values):
    body = {"route": "local", "entry": {"session_id": "T"}, **values}
    db.execute("UPDATE state_meta SET value=? WHERE key=?", (json.dumps(body), POLICY + "O"))


@pytest.mark.parametrize(("index", "targets", "yuanbao", "padded", "feishu"), [
    (0, ("0.22.6", "0.22.7", "0.23.0"), True, True, True),
    (1, ("0.23.1", "0.23.2"), False, True, True),
    (2, ("0.23.3", "0.23.4", "0.23.5"), False, False, True),
    (3, ("0.23.6", "1.0.0", "1.0.1", "1.0.2"), False, False, False),
])
def test_target_vocabulary_and_notice(db, index, targets, yuanbao, padded, feishu):
    variant = VARIANTS[index]
    assert variant.since == targets[0]
    with sqlitex.transaction(db):
        check_labels(db, variant, targets, yuanbao, padded, feishu)


def check_labels(db, variant, targets, yuanbao, padded, feishu):
    for target in targets:
        state = boot(target)
        for label, yes, unknown in [
            ("telegram", True, False), (" TELEGRAM ", padded, False), ("irc-platform", True, False),
            ("yuanbao", yuanbao, not yuanbao), ("feishu", feishu, not feishu),
            ("api_server", False, False), ("local", False, False), ("cron", False, False),
            ("webui", False, False), ("", False, False), (None, False, False),
            # No release shipped these: only a plugin's registration, which nothing stored proves.
            ("example_lane", False, True), ("homeassistant", False, True),
        ]:
            seed(db)
            db.execute("UPDATE sessions SET source=? WHERE id='T'", (label,))
            before = db.serialize()
            db.execute("PRAGMA query_only=ON")
            assert variant.pending(db, state) is yes
            assert unresolved_lane_receipts(db, target) == (["O"] if unknown else [])
            db.execute("PRAGMA query_only=OFF")
            variant.run(db, state)
            if yes:
                assert db.execute("SELECT source FROM sessions WHERE id='O'").fetchone() == (label,)
                assert db.execute("SELECT count(*) FROM state_meta").fetchone() == (2,)
            else:
                assert db.serialize() == before
            db.execute("DROP TABLE state_meta")
            db.execute("DROP TABLE sessions")


@pytest.mark.parametrize("case", ["unserved", "same", "missing", "invalid", "scalar", "mixed", "null"])
def test_no_release(db, variant, case):
    seed(db)
    state = boot(variant.since, case != "unserved")
    if case == "same":
        receipt(db, route="remote")
    elif case == "missing":
        receipt(db, entry={"session_id": "gone"}, lineage=["O", "T"])
    elif case == "invalid":
        db.execute("UPDATE state_meta SET value='{' WHERE key=?", (POLICY + "O",))
    elif case == "scalar":
        receipt(db, lineage=42)
    elif case == "mixed":
        receipt(db, lineage=["O", 1])
    elif case == "null":
        db.execute("UPDATE sessions SET session_key=NULL WHERE id='T'")
    before = db.serialize()
    assert not variant.pending(db, state)
    variant.run(db, state)
    assert db.serialize() == before
    if case != "unserved":
        db.execute("UPDATE sessions SET source='yuanbao' WHERE id='T'")
        assert unresolved_lane_receipts(db, "1.0.2") == []


@pytest.mark.parametrize("version", ["0.23.6", "1.0.0", "1.0.1", "1.0.2"])
def test_numeric_json_id_and_absent_lineage(db, version):
    seed(db)
    db.execute("UPDATE sessions SET id='42' WHERE id='T'")
    receipt(db, entry={"session_id": 42})
    variant = VARIANTS[3]
    state = boot(version)
    assert variant.pending(db, state)
    variant.run(db, state)
    assert db.execute("SELECT title FROM sessions WHERE id='42'").fetchone() == ("Mine",)
    assert not variant.pending(db, state)


@pytest.mark.parametrize(("source", "other", "move"), [
    (None, "llm", True), ("user", None, False), ("user", "user", False),
    ("llm", "derived", True), ("derived", "unknown", False), ("unknown", "llm", False),
])
def test_compression_head_rank_and_duplicate_segments(db, variant, source, other, move):
    seed(db)
    db.execute("UPDATE sessions SET title_source=? WHERE id='O'", (source,))
    db.execute("INSERT INTO sessions(id,title,title_source,hidden,end_reason) "
               "VALUES ('H','Head',?,0,'compression')", (other,))
    receipt(db, lineage=["O", "H", "O", "T", "H"])
    variant.run(db, boot(variant.since))
    assert db.execute("SELECT * FROM sessions WHERE id='H'").fetchone() == (
        "H", *LANE, *(('Mine', source, 1) if move else ('Head', other, 0)), "compression",
    )
    assert db.execute("SELECT title FROM sessions WHERE id='T'").fetchone() == ("Auto",)
    assert db.execute("SELECT title FROM sessions WHERE id='O'").fetchone() == (None if move else "Mine",)
    assert db.execute("SELECT count(*) FROM state_meta").fetchone() == (2,)


def test_missing_schema(db, variant):
    state = boot(variant.since)
    assert not variant.pending(db, state)
    assert unresolved_lane_receipts(db, state.target) == []
    with pytest.raises(StopMember):
        variant.run(db, state)
    seed(db)
    db.execute("ALTER TABLE sessions DROP COLUMN transport_profile")
    assert not variant.pending(db, state)
    with pytest.raises(StopMember):
        variant.run(db, boot(state.target))
    db.execute("UPDATE sessions SET source='yuanbao' WHERE id='T'")
    assert unresolved_lane_receipts(db, "1.0.2") == []


def test_delete_failure_stops_and_rolls_back_whole_group(db, variant):
    seed(db)
    db.execute("""CREATE TRIGGER reject BEFORE DELETE ON state_meta
                  BEGIN SELECT RAISE(ABORT, 'rejected'); END""")
    state = boot(variant.since)
    before = db.serialize()
    with pytest.raises(StopMember), sqlitex.transaction(db):
        variant.run(db, state)
    assert state.held
    assert db.serialize() == before


def test_mixed_batch_keeps_unresolved_and_malformed_neighbors(db):
    seed(db)
    with sqlitex.transaction(db):
        db.execute("INSERT INTO sessions(id,source,session_key,title) VALUES ('U','feishu','chat','Stay')")
        db.executemany("INSERT INTO state_meta VALUES (?,?)", [
            (POLICY + "A", '{"entry":{"session_id":"U"}}'), (LEGACY + "A", "kept"),
            (POLICY + "B", '{"entry":{"session_id":"T"},"lineage":null}'),
            (POLICY + "C", '{"entry":{"session_id":"U"},"lineage":[null]}'),
        ])
        saved = dict(db.execute("SELECT * FROM state_meta"))
        del saved[POLICY + "O"], saved[LEGACY + "O"]
        assert unresolved_lane_receipts(db, "1.0.2") == ["A"]
        VARIANTS[3].run(db, boot("1.0.2"))
        assert dict(db.execute("SELECT * FROM state_meta")) == saved
        assert unresolved_lane_receipts(db, "1.0.2") == ["A"]
        assert not VARIANTS[3].pending(db, boot("1.0.2"))


def test_compression_back_to_owner_preserves_both_titles(db, variant):
    seed(db)
    db.execute("UPDATE sessions SET end_reason='compression' WHERE id='O'")
    variant.run(db, boot(variant.since))
    assert db.execute("SELECT title FROM sessions ORDER BY id").fetchall() == [("Mine",), ("Auto",)]
    assert db.execute("SELECT count(*) FROM state_meta").fetchone() == (2,)

def test_no_predecessor_does_not_read_end_reason(db, variant):
    seed(db)
    receipt(db)
    db.execute("ALTER TABLE sessions DROP COLUMN end_reason")
    state = boot(variant.since)
    assert variant.pending(db, state)
    variant.run(db, state)
    assert db.execute("SELECT title FROM sessions WHERE id='T'").fetchone() == ("Mine",)

@pytest.mark.parametrize(("target", "due"), [("0.23.6", False), ("1.0.0", True)])
def test_cast_is_observable_on_nonstandard_id_affinity(db, target, due):
    seed(db)
    # CREATE AS strips the declared id affinity when the column is an expression.
    db.execute("ALTER TABLE sessions RENAME TO original")
    db.execute("""CREATE TABLE sessions AS SELECT +id AS id, session_key, source, user_id, chat_id,
                  chat_type, thread_id, display_name, origin_json, transport_profile, title,
                  title_source, hidden, end_reason FROM original""")
    db.execute("UPDATE sessions SET id='42' WHERE id='T'")
    receipt(db, entry={"session_id": 42})
    state = boot(target)
    assert VARIANTS[3].pending(db, state) is due
    VARIANTS[3].run(db, state)
    assert db.execute("SELECT title FROM sessions WHERE id='42'").fetchone() == ("Mine" if due else "Auto",)
