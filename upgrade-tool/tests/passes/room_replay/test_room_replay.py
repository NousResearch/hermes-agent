import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from stat import S_IMODE
from unittest.mock import Mock

import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import View, discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, recover, run
from hermes_upgrade.passes import plan, registry

TARGETS = [t for t, passes in plan.PLANS.items() if "room-replay" in passes]


def execute(root, target):
    install = discover(root)
    steps = tuple(s for s in registry.steps(target) if s.id == "room-replay")
    assert len(steps) == 1, "room-replay must be registered"
    previous = RELEASES[RELEASES.index(target) - 1]
    reporter = Mock(spec=Reporter)
    result = run(install, [Migration(previous, target, steps)], evidence=detect(install), reporter=reporter)
    return [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list], result.owed


def sql(path, statement, params=()):
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        return db.execute(statement, params).fetchall()


def fixture(root, key="state.db", *, prepared=True):
    path = root / key
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.executescript("""
          CREATE TABLE hosted_rooms(room_id TEXT PRIMARY KEY, authority_gateway_id TEXT,
            authority_epoch INT, next_seq INT, disbanded_at REAL);
          CREATE TABLE hosted_room_events(room_id TEXT,seq INT,event_id TEXT,kind TEXT,actor_json TEXT,
            authority_epoch INT,payload_json TEXT,created_at REAL,PRIMARY KEY(room_id,seq));
          CREATE TABLE hosted_room_policy_cursors(room_id TEXT PRIMARY KEY,through_seq INT,
            stopped_through_seq INT,updated_at REAL);
          CREATE TABLE hosted_room_policy_transcript_state(room_id TEXT PRIMARY KEY,schema_version INT);
          CREATE TABLE hosted_room_policy_transcript(room_id TEXT,thread_id TEXT,seq INT,kind TEXT,
            settled_seq INT, PRIMARY KEY(room_id,thread_id,seq));
          CREATE TABLE hosted_room_policy_threads(room_id TEXT,thread_id TEXT,discussion_event_id TEXT,
            latest_user_seq INT,completed INT,PRIMARY KEY(room_id,thread_id));
          CREATE TABLE hosted_room_policy_events(room_id TEXT,thread_id TEXT,discussion_event_id TEXT,
            seq INT,event_json TEXT, PRIMARY KEY(room_id,seq));
          CREATE TABLE hosted_room_policy_watermarks(room_id TEXT,thread_id TEXT,member_id TEXT,
            seen_through_seq INT,PRIMARY KEY(room_id,thread_id,member_id));
          CREATE TABLE hosted_room_policy_publications(room_id TEXT,task_id TEXT,kind TEXT,
            execution_generation INT,seq INT,PRIMARY KEY(room_id,task_id,kind,execution_generation));
          CREATE TABLE hosted_room_legacy_imports(source TEXT PRIMARY KEY);
          INSERT INTO hosted_room_legacy_imports VALUES('state.db');
        """)
        if prepared:
            db.executescript("""
              CREATE INDEX idx_hosted_room_policy_pending ON hosted_room_policy_threads(
                room_id,completed,latest_user_seq,thread_id);
              CREATE INDEX idx_hosted_room_policy_events_active ON hosted_room_policy_events(
                room_id,discussion_event_id,seq);
              CREATE INDEX idx_hosted_room_user_thread ON hosted_room_events(
                room_id,json_extract(payload_json,'$.thread_id'),seq) WHERE kind='message.user';
              CREATE TABLE hosted_room_policy_capacity(
                singleton INTEGER PRIMARY KEY,max_active_events INTEGER);
              INSERT INTO hosted_room_policy_capacity VALUES(1,64);
            """)
    return path


def room(path, room_id, tip, *, cursor=None, stamp=None, disbanded=None, owner="legacy"):
    sql(path, "INSERT INTO hosted_rooms VALUES(?,?,1,?,?)", (room_id, owner, tip + 1, disbanded))
    if cursor is not None:
        sql(path, "INSERT INTO hosted_room_policy_cursors VALUES(?,?,0,0)", (room_id, cursor))
    if stamp is not None:
        sql(path, "INSERT INTO hosted_room_policy_transcript_state VALUES(?,?)", (room_id, stamp))


def event(path, room_id, seq, kind, event_id, payload):
    sql(
        path,
        "INSERT INTO hosted_room_events VALUES(?,?,?,?,?,1,?,?)",
        (room_id, seq, event_id, kind, '{"id":"a","kind":"system"}', json.dumps(payload), seq * 2),
    )


def fingerprint(path):
    stat = path.stat()
    return path.read_bytes(), stat.st_ino, S_IMODE(stat.st_mode), stat.st_mtime_ns


@pytest.mark.parametrize("target", TARGETS)
def test_projection_and_second_start(tmp_path, target):
    path = fixture(tmp_path)
    room(path, "a", 5, cursor=0)
    room(path, "untouched", 1)
    event(path, "a", 1, "message.user", "u", {"thread_id": "t"})
    context = {"thread_id": "t", "discussion_event_id": "u", "member_id": "m"}
    event(path, "a", 2, "message.member", "m", context)
    event(path, "a", 3, "turn.settled", "s", {**context, "message_event_id": "m", "task_id": "job"})
    event(path, "a", 4, "room.activity", "c", context)
    event(path, "a", 5, "room.stop_requested", "x", {})
    event(path, "untouched", 1, "message.user", "other", {"thread_id": "t"})
    assert execute(tmp_path, target) == ([False], ())
    assert sql(path, "SELECT * FROM hosted_room_policy_cursors") == [("a", 5, 5, 10)]
    assert sql(path, "SELECT seq,settled_seq FROM hosted_room_policy_transcript ORDER BY seq") == [
        (1, None),
        (2, 3),
    ]
    assert sql(path, "SELECT task_id,kind,execution_generation,seq FROM hosted_room_policy_publications") == [
        ("job", "turn.settled", 0, 3),
    ]
    assert sql(path, "SELECT * FROM hosted_room_policy_threads") == []
    assert sql(path, "SELECT * FROM hosted_room_policy_events") == []
    stamp = (
        5
        if RELEASES.index(target) >= RELEASES.index("0.23.1")
        else (4 if RELEASES.index(target) >= RELEASES.index("0.22.1") else 1)
    )
    assert sql(path, "SELECT * FROM hosted_room_policy_transcript_state") == [("a", stamp)]
    before = fingerprint(path)
    assert execute(tmp_path, target) == ([True], ())
    assert fingerprint(path) == before


@pytest.mark.parametrize("cursor", [0, 1, 2, 3])
def test_cursor_preserves_observed_publication_at_each_position(tmp_path, cursor):
    path = fixture(tmp_path)
    room(path, "a", 3, cursor=cursor, stamp=1)
    event(path, "a", 1, "room.created", "r", {})
    event(path, "a", 2, "turn.failed", "f", {"task_id": "first", "thread_id": "t"})
    event(path, "a", 3, "turn.cancelled", "c", {"task_id": "second", "thread_id": "t"})
    skipped, owed = execute(tmp_path, "0.21.1")
    assert skipped == [cursor == 3] and not owed
    expected = [(s, k) for s, k in [(2, "first"), (3, "second")] if s > cursor]
    assert sql(path, "SELECT seq,task_id FROM hosted_room_policy_publications ORDER BY seq") == expected


@pytest.mark.parametrize(
    ("target", "publication", "extra_history"),
    [
        ("0.21.0", [], []),
        ("0.21.1", [("job", 2, 3)], []),
        ("0.22.1", [("job", 2, 3)], [(3,)]),
    ],
)
def test_late_deferred_receipts_do_not_reopen_thread(tmp_path, target, publication, extra_history):
    path = fixture(tmp_path)
    room(path, "a", 3, cursor=0)
    args = {"thread_id": "t", "discussion_event_id": "u"}
    event(path, "a", 1, "message.user", "u", args)
    event(path, "a", 2, "room.activity", "done", args)
    event(path, "a", 3, "turn.deferred", "retry", {**args, "task_id": "job", "execution_generation": 2})
    assert execute(tmp_path, target) == ([False], ())
    assert (
        sql(path, "SELECT task_id,execution_generation,seq FROM hosted_room_policy_publications")
        == publication
    )
    assert sql(path, "SELECT seq FROM hosted_room_policy_transcript ORDER BY seq") == [(1,), *extra_history]
    assert sql(path, "SELECT * FROM hosted_room_policy_threads") == []


@pytest.mark.parametrize(
    ("target", "old_again", "active"),
    [
        ("0.22.6", None, [(4,)]),
        ("0.22.7", None, [(4,)]),
        ("0.23.0", "u", [(1,), (2,), (3,), (4,), (6,)]),
        ("0.23.1", "new", [(4,)]),
    ],
)
def test_assignment_routing_and_overtaking_continue(tmp_path, target, old_again, active):
    path = fixture(tmp_path)
    room(path, "a", 6, cursor=0)
    old = {"thread_id": "t", "discussion_event_id": "u"}
    event(path, "a", 1, "message.user", "u", old)
    event(path, "a", 2, "room.assignment", "assign", old)
    event(path, "a", 3, "room.routed", "route", old)
    event(path, "a", 4, "message.user", "new", {"thread_id": "t"})
    event(path, "a", 5, "room.activity", "done", old)
    event(path, "a", 6, "room.continued", "continue", old)
    assert execute(tmp_path, target) == ([False], ())
    assert sql(path, "SELECT discussion_event_id FROM hosted_room_policy_threads") == (
        [(old_again,)] if old_again else []
    )
    assert sql(path, "SELECT seq FROM hosted_room_policy_events ORDER BY seq") == active


@pytest.mark.parametrize(("tip", "cursor"), [(4, 5), (4, 0)])
def test_ahead_or_empty_below_tip_does_not_claim_completion(tmp_path, tip, cursor):
    path = fixture(tmp_path)
    room(path, "a", tip, cursor=cursor, stamp=5)
    before = fingerprint(path)
    _, owe = execute(tmp_path, "0.23.1")
    assert any("G15" in item.message for item in owe)
    assert fingerprint(path) == before


def test_absent_stores_are_not_created(tmp_path):
    assert execute(tmp_path, "1.0.2") == ([True], ())
    assert not list(tmp_path.glob("*.db"))


def test_foreign_room_with_old_projection_is_untouched(tmp_path):
    path = fixture(tmp_path)
    room(path, "foreign", 1, cursor=0, stamp=5, owner="install:" + "2" * 32)
    event(path, "foreign", 1, "room.created", "r", {})
    (tmp_path / "install_id").write_text("1" * 32)
    before = fingerprint(path)
    assert execute(tmp_path, "1.0.2") == ([True], ())
    assert fingerprint(path) == before


def test_staging_failure_is_fatal(tmp_path, monkeypatch):
    path = fixture(tmp_path)
    room(path, "local", 1, cursor=0, stamp=5)
    event(path, "local", 1, "room.created", "r", {})
    before = fingerprint(path)
    failure = OSError("room replay staging failure")

    def fail(_home, _key):
        raise failure

    monkeypatch.setattr(View, "store", fail)
    with pytest.raises(MigrationRolledBackError, match="room replay staging failure") as caught:
        execute(tmp_path, "1.0.2")
    assert caught.value.__cause__ is failure
    assert fingerprint(path) == before


def test_bad_page_leaves_store_and_sibling_proceeds(tmp_path):
    path = fixture(tmp_path)
    room(path, "a", 1, cursor=0, stamp=5)
    event(path, "a", 1, "room.created", "r", {})
    sql(path, "UPDATE hosted_room_events SET payload_json='['")
    sibling = fixture(tmp_path, "shared-state.db")
    room(sibling, "b", 1, cursor=0, stamp=5)
    event(sibling, "b", 1, "room.created", "r", {})
    before = fingerprint(path)
    _, owe = execute(tmp_path, "1.0.2")
    assert len(owe) == 1 and "G15" in owe[0].message
    assert fingerprint(path) == before
    assert sql(sibling, "SELECT through_seq FROM hosted_room_policy_cursors") == [(1,)]


def test_bad_page_keeps_preceding_committed_page(tmp_path):
    path = fixture(tmp_path)
    room(path, "a", 502, cursor=0, stamp=5)
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.executemany(
            "INSERT INTO hosted_room_events VALUES ('a',?,?,'room.created','{}',1,?,?)",
            [(seq, str(seq), "[" if seq == 502 else "{}", seq) for seq in range(1, 503)],
        )
    _, owe = execute(tmp_path, "1.0.2")
    assert any("G15" in item.message for item in owe)
    assert sql(path, "SELECT through_seq FROM hosted_room_policy_cursors") == [(500,)]


@pytest.mark.parametrize("target", ["0.22.6", "0.22.7"])
def test_only_assignment_era_materializes_active_assignment(tmp_path, target):
    path = fixture(tmp_path)
    room(path, "a", 2, cursor=0)
    event(path, "a", 1, "message.user", "u", {"thread_id": "t"})
    event(path, "a", 2, "room.assignment", "assign", {"thread_id": "t", "discussion_event_id": "u"})
    assert execute(tmp_path, target) == ([False], ())
    assert sql(path, "SELECT seq FROM hosted_room_policy_events ORDER BY seq") == (
        [(1,), (2,)] if target == "0.22.7" else [(1,)]
    )


def test_old_stamp_backfills_only_the_last_24_visible_messages_through_cursor(tmp_path):
    path = fixture(tmp_path)
    room(path, "a", 27, cursor=26)
    for seq in range(1, 27):
        event(path, "a", seq, "message.user", str(seq), {"thread_id": "t"})
    event(path, "a", 27, "room.created", "r", {})
    assert execute(tmp_path, "0.21.0") == ([False], ())
    assert sql(path, "SELECT seq FROM hosted_room_policy_transcript ORDER BY seq") == [
        (seq,) for seq in range(3, 27)
    ]
    assert sql(path, "SELECT * FROM hosted_room_policy_threads") == []


def test_later_room_is_independent_of_earlier_sibling(tmp_path):
    path = fixture(tmp_path)
    room(path, "later", 3, cursor=0, stamp=5)
    room(path, "old", 2, cursor=0, stamp=1)
    event(path, "old", 2, "room.created", "r", {})  # A sequence gap is not a tagged rejection.
    assert execute(tmp_path, "0.22.1") == ([False], ())
    assert sql(path, "SELECT room_id,through_seq FROM hosted_room_policy_cursors ORDER BY 1") == [
        ("later", 0),
        ("old", 2),
    ]


def test_shared_without_forward_receipt_is_not_projected(tmp_path):
    path = fixture(tmp_path, "shared-state.db")
    room(path, "a", 1, cursor=0)
    sql(path, "DELETE FROM hosted_room_legacy_imports WHERE source='state.db'")
    before = fingerprint(path)
    _, owe = execute(tmp_path, "0.21.4")
    assert any("G11" in item.message for item in owe)
    assert fingerprint(path) == before


def test_recovery_publishes_whole_page(tmp_path):
    path = fixture(tmp_path)
    room(path, "a", 1, cursor=0)
    event(path, "a", 1, "message.user", "u", {"thread_id": "t"})
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; from test_room_replay import execute; "
            "execute(Path(sys.argv[1]), '0.21.0')",
            str(tmp_path),
        ],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=30,
        check=False,
        env={**os.environ, "HERMES_UPGRADE_CRASH_IN_OP": "0"},
    )
    assert child.returncode == 70, child.stderr
    result = recover(discover(tmp_path), reporter=Mock(spec=Reporter))
    assert result and result.outcome == "completed"
    assert sql(path, "SELECT through_seq FROM hosted_room_policy_cursors") == [(1,)]
    assert sql(path, "SELECT seq FROM hosted_room_policy_events") == [(1,)]
    assert execute(tmp_path, "0.21.0") == ([True], ())


def prepare_and_replay(root, target):
    install = discover(root)
    steps = tuple(s for s in registry.steps(target) if s.id in {"room-policy", "room-replay"})
    assert [s.id for s in steps] == ["room-policy", "room-replay"]
    previous = RELEASES[RELEASES.index(target) - 1]
    return run(install, [Migration(previous, target, steps)], evidence=detect(install),
               reporter=Mock(spec=Reporter)).owed


@pytest.mark.parametrize("target", ["0.22.6", "1.0.2"])
@pytest.mark.parametrize("damage", ["prep-blocked", "bad-capacity", "no-growth-refused"])
def test_failed_preparation_blocks_only_this_placement(tmp_path, target, damage):
    # v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:97-107,415-429,499-502
    # v0.22.6:gateway/hosted_room_policy_checkpoint.py:122-130
    # no-growth-refused (RR-03): the stored 64 already equals the request, yet the tagged upsert
    # still runs its UPDATE and SQLite refuses it, so the constructor raises before any sync.
    path = fixture(tmp_path, "shared-state.db", prepared=damage != "prep-blocked")
    healthy = fixture(tmp_path)
    stamp = 5 if damage == "bad-capacity" and target != "0.22.6" else 4
    room(path, "a", 1, cursor=0, stamp=stamp)
    room(healthy, "b", 1, cursor=0)
    event(healthy, "b", 1, "room.stop_requested", "e", {})
    sql(path, "INSERT INTO hosted_room_policy_transcript VALUES('a','t',7,'message.user',NULL)")
    if damage == "prep-blocked":
        event(path, "a", 1, "message.user", "e", {})
        sql(path, "UPDATE hosted_room_events SET payload_json='{' ")
    elif damage == "bad-capacity":
        event(path, "a", 1, "room.stop_requested", "e", {})
        sql(path, "UPDATE hosted_room_policy_capacity SET max_active_events='bad'")
    else:
        event(path, "a", 1, "room.stop_requested", "e", {})
        sql(path, """CREATE TRIGGER refuse BEFORE UPDATE ON hosted_room_policy_capacity
                     BEGIN SELECT RAISE(ABORT,'fixture refusal'); END""")
    owed = prepare_and_replay(tmp_path, target)
    assert sql(path, "SELECT through_seq,stopped_through_seq FROM hosted_room_policy_cursors") == [(0, 0)]
    assert sql(path, "SELECT schema_version FROM hosted_room_policy_transcript_state") == [(stamp,)]
    assert sql(path, "SELECT seq FROM hosted_room_policy_transcript") == [(7,)]
    assert sql(path, "SELECT max_active_events FROM hosted_room_policy_capacity") == (
        {"prep-blocked": [], "bad-capacity": [("bad",)]}.get(damage, [(64,)])
    )
    assert len(owed) == 1 and "shared-state.db" in owed[0].message
    if damage == "no-growth-refused":
        assert owed[0].message == (
            "rooms-policy-schema: shared-state.db#a: hosted_room_policy_capacity: fixture refusal"
        )
    assert sql(healthy, "SELECT through_seq,stopped_through_seq FROM hosted_room_policy_cursors") == [(1, 1)]


@pytest.mark.parametrize(("target", "settings", "proof", "expected"), [
    ("0.22.6", "max_rounds: 8", "start", 97),
    ("0.22.7", "", "start", 64),
    ("0.23.0", "", "start", 234),
    ("0.23.0", "", "refused", 64),
    ("1.0.2", "", "refused-settled", 234),
    ("1.0.2", "", "start", 234),
    ("1.0.2", "max_rounds: 8", "start", 594),
    ("1.0.2", "max_rounds: 8, max_messages: false", "start", 234),
    ("1.0.2", 'max_rounds: "${UNSET_ROUNDS}"', "start", 64),
    ("1.0.2", "", "blocked", 64),
    ("1.0.2", "", "unowned", 64),
    ("1.0.2", "", "absent", 64),
])
def test_scoped_service_budget(tmp_path, target, settings, proof, expected):
    # v0.22.6:tui_gateway/hosted_room_service.py:53-76,117; v0.23.0:tui_gateway/hosted_room_service.py:142-146
    # v1.0.2:tui_gateway/hosted_room_service.py:98-121,190-213,724-726
    path = fixture(tmp_path, prepared=proof == "refused-settled")
    (tmp_path / "install_id").write_text("1" * 32)
    (tmp_path / "config.yaml").write_text("hosted_rooms: {discussion: {" + settings + "}}\n")
    if proof != "absent":
        (tmp_path / "sessions").mkdir()
        (tmp_path / "sessions/sessions.json").write_text(json.dumps({"agent:main:main": {
            "session_key": "agent:main:main", "session_id": "fixture", "created_at": "2026-01-01T00:00:00",
            "updated_at": "2026-01-01T00:00:00",
        }}))
    if proof == "blocked":
        (tmp_path / "profiles_run_elsewhere").mkdir()
        (tmp_path / "profiles_run_elsewhere/default.json").write_text("{}")
    room(path, "a", 1, owner="install:" + "1" * 32)
    event(path, "a", 1, "room.stop_requested", "e", {})
    sql(path, "CREATE TABLE state_meta(key TEXT PRIMARY KEY,value TEXT)")
    if proof != "unowned":
        sql(path, "INSERT INTO state_meta VALUES('gateway.hosted.owner.v1:a','uid:7')")
    if proof == "refused":
        # v0.23.0:gateway/hosted_room_policy_checkpoint.py:118-132: an existing
        # floor row is not proof of success when the service needs an increase.
        sql(path, "CREATE TABLE hosted_room_policy_capacity("
                  "singleton INTEGER PRIMARY KEY,max_active_events INT)")
        sql(path, "INSERT INTO hosted_room_policy_capacity VALUES(1,64)")
        sql(path, """CREATE TRIGGER refuse BEFORE UPDATE ON hosted_room_policy_capacity
                     BEGIN SELECT RAISE(ABORT,'no increase'); END""")
    if proof == "refused-settled":
        # RR-03: the proved service budget is already stored, so room-policy has nothing to
        # change, but the constructor's no-growth upsert is still refused: no replay.
        sql(path, "UPDATE hosted_room_policy_capacity SET max_active_events=234")
        sql(path, """CREATE TRIGGER refuse BEFORE UPDATE ON hosted_room_policy_capacity
                     BEGIN SELECT RAISE(ABORT,'no update'); END""")
    owed = prepare_and_replay(tmp_path, target)
    if proof.startswith("refused"):
        assert len(owed) == 1 and "state.db" in owed[0].message
        assert not sql(path, "SELECT * FROM hosted_room_policy_cursors")
    else:
        assert not owed
    assert sql(path, "SELECT max_active_events FROM hosted_room_policy_capacity") == [(expected,)]
    if proof == "start":
        assert sql(path, "SELECT through_seq FROM hosted_room_policy_cursors") == [(1,)]


@pytest.mark.parametrize("target", ["0.23.2", "0.23.3", "1.0.2"])
def test_negative_cursor_reader_boundary(tmp_path, target):
    # v0.23.2:gateway/hosted_rooms.py:1393-1405; v0.23.3:persistence/sqlite/gateway/hosted_rooms.py:319-348
    path = fixture(tmp_path)
    room(path, "a", 1, cursor=-1, stamp=5)
    event(path, "a", 1, "room.stop_requested", "e", {})
    _, owed = execute(tmp_path, target)
    old = target == "0.23.2"
    assert sql(path, "SELECT through_seq,stopped_through_seq FROM hosted_room_policy_cursors") == (
        [(-1, 0)] if old else [(1, 1)]
    )
    if old:
        assert len(owed) == 1 and "G15" in owed[0].message and "state.db#a" in owed[0].message
    else:
        assert not owed


def test_bad_epoch_after_committed_initialization(tmp_path):
    # v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:366-389,435-448
    # v1.0.2:persistence/sqlite/gateway/hosted_rooms.py:325-330
    path = fixture(tmp_path)
    room(path, "a", 1, stamp=4)
    sql(path, "UPDATE hosted_rooms SET authority_epoch='bad'")
    sql(path, "INSERT INTO hosted_room_policy_transcript VALUES('a','t',7,'message.user',NULL)")
    room(path, "b", 1, cursor=0, stamp=5)
    for name in ("a", "b"):
        event(path, name, 1, "room.stop_requested", "e", {})
    _, owed = execute(tmp_path, "1.0.2")
    assert sql(path, "SELECT room_id,through_seq FROM hosted_room_policy_cursors ORDER BY 1") == [
        ("a", 0), ("b", 1),
    ]
    stamp = sql(path, "SELECT schema_version FROM hosted_room_policy_transcript_state WHERE room_id='a'")
    assert stamp == [(5,)]
    assert not sql(path, "SELECT * FROM hosted_room_policy_transcript")
    assert len(owed) == 1 and "G15" in owed[0].message and "state.db#a" in owed[0].message


def test_early_settlement_decodes_all_active_evidence(tmp_path):
    # v2026.8.31:gateway/hosted_room_policy_checkpoint.py:373-395
    path = fixture(tmp_path)
    room(path, "a", 4, cursor=3, stamp=1)
    payload = {"thread_id": "t", "discussion_event_id": "u", "member_id": "m"}
    member = {"room_id": "a", "seq": 2, "kind": "message.member", "event_id": "m", "payload": payload}
    sql(path, "INSERT INTO hosted_room_policy_events VALUES('a','t','u',2,?),('a','t','u',3,'{')",
        (json.dumps(member),))
    event(path, "a", 4, "turn.settled", "s", {**payload, "task_id": "job", "message_event_id": "m"})
    _, owed = execute(tmp_path, "0.21.0")
    assert sql(path, "SELECT through_seq FROM hosted_room_policy_cursors") == [(3,)]
    assert sql(path, "SELECT seq FROM hosted_room_policy_events ORDER BY seq") == [(2,), (3,)]
    assert not sql(path, "SELECT * FROM hosted_room_policy_transcript")
    assert not sql(path, "SELECT * FROM hosted_room_policy_publications")
    assert not sql(path, "SELECT * FROM hosted_room_policy_watermarks")
    assert len(owed) == 1 and "G15" in owed[0].message and "state.db#a" in owed[0].message


def test_case_distinct_declaration_admitted_as_preparation_admits_it(tmp_path):
    # RR-03: CREATE TABLE IF NOT EXISTS follows SQLite's case-insensitive names, so the tagged
    # unit succeeds over an uppercase cursor table (v1.0.2:persistence/sqlite/gateway/
    # hosted_room_policy.py:42-109,415-429) and the sync then consumes the valid page.
    from hermes_upgrade.routines.rooms_policy_schema import ddl, since_0_22_6

    path = tmp_path / "state.db"
    statements, upsert = since_0_22_6.STATEMENTS, ddl.UPSERT
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.executescript("""
          CREATE TABLE hosted_rooms(room_id TEXT PRIMARY KEY, authority_gateway_id TEXT,
            authority_epoch INT, next_seq INT, disbanded_at REAL);
          CREATE TABLE hosted_room_events(room_id TEXT,seq INT,event_id TEXT,kind TEXT,actor_json TEXT,
            authority_epoch INT,payload_json TEXT,created_at REAL,PRIMARY KEY(room_id,seq));
        """)
        for statement in statements:
            db.execute(statement.replace("EXISTS hosted_room_policy_cursors",
                                         "EXISTS HOSTED_ROOM_POLICY_CURSORS"))
        db.execute(upsert, (64,))
    assert sql(path, "SELECT name FROM sqlite_master WHERE name GLOB 'HOSTED_ROOM_POLICY_CURSORS'")
    room(path, "a", 1, cursor=0, stamp=5)
    event(path, "a", 1, "room.stop_requested", "e", {})
    assert prepare_and_replay(tmp_path, "1.0.2") == ()
    assert sql(path, "SELECT through_seq,stopped_through_seq FROM hosted_room_policy_cursors") == [(1, 1)]


FK_CONSTRAINTS = {
    "immediate": "NOT DEFERRABLE INITIALLY IMMEDIATE",
    "deferred": "DEFERRABLE INITIALLY DEFERRED",
}


def audited(path, constraint, *, table="hosted_room_policy_capacity", parent=False):
    """An AFTER UPDATE trigger writes a child row; its parent exists only with ``parent``. The
    preimage has no foreign-key violation, so only the write itself can be refused."""
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.executescript(f"""
          CREATE TABLE audit_parent(id INTEGER PRIMARY KEY);
          CREATE TABLE audit(id INTEGER REFERENCES audit_parent(id) {FK_CONSTRAINTS[constraint]});
          CREATE TRIGGER audited AFTER UPDATE ON {table} BEGIN INSERT INTO audit VALUES(1); END;
        """)
        if parent:
            db.execute("INSERT INTO audit_parent VALUES(1)")
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []


def tagged_preparation(path, target, key, budget=64):
    """Independent oracle on a copy: the tagged unit on the tagged writer's connection, to its own
    COMMIT. v1.0.2:persistence/sqlite/_holder.py:546-565,938-980 (state.db: foreign keys on, one
    BEGIN IMMEDIATE); v1.0.2:persistence/sqlite/gateway/_hosted_store.py:72-76,143-158 (shared:
    foreign keys on, legacy implicit begin, commit at ``with conn``); through 0.23.2 foreign keys
    off (v0.23.2:hermes_cli/sqlite_util.py:18-24,58). Returns where it failed, or None."""
    from hermes_upgrade.routines.rooms_policy_schema import ddl, since_0_22_6

    new = RELEASES.index(target) >= RELEASES.index("0.23.3")
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute(f"PRAGMA foreign_keys={int(new)}")
        atomic = new and key == "state.db"
        if atomic:
            db.execute("BEGIN IMMEDIATE")
        at = "upsert"
        try:
            for statement in since_0_22_6.STATEMENTS:
                db.execute(statement)
            if not atomic:
                db.execute("BEGIN")
            db.execute(ddl.UPSERT, (budget,))
            int(db.execute("SELECT max_active_events FROM hosted_room_policy_capacity").fetchone()[0])
            at = "commit"
            db.execute("COMMIT")
        except sqlite3.IntegrityError:
            if db.in_transaction:
                db.execute("ROLLBACK")
            return at
    return None


def projection(path):
    return (sql(path, "SELECT through_seq,stopped_through_seq FROM hosted_room_policy_cursors"),
            sql(path, "SELECT schema_version FROM hosted_room_policy_transcript_state"),
            sql(path, "SELECT seq FROM hosted_room_policy_transcript"))


@pytest.mark.parametrize("key", ["state.db", "shared-state.db"])
@pytest.mark.parametrize("constraint", ["immediate", "deferred"])
@pytest.mark.parametrize("target", ["0.23.3", "1.0.2"])
def test_foreign_key_refusal_at_the_tagged_commit_boundary(tmp_path, target, constraint, key):
    # RR-03: the stored 64 already equals the request; the no-growth UPDATE's trigger writes a row
    # without its parent. The tagged writer has foreign keys on and refuses it at the UPSERT
    # (immediate) or at its COMMIT (deferred), before any sync
    # (v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:97-107,415-429,499-502).
    path = fixture(tmp_path, key)
    healthy = fixture(tmp_path, "shared-state.db" if key == "state.db" else "state.db")
    room(path, "a", 1, cursor=0, stamp=4)
    event(path, "a", 1, "room.stop_requested", "e", {})
    sql(path, "INSERT INTO hosted_room_policy_transcript VALUES('a','t',7,'message.user',NULL)")
    room(healthy, "b", 1, cursor=0)
    event(healthy, "b", 1, "room.stop_requested", "e", {})
    audited(path, constraint)
    before = projection(path)
    reference = tmp_path / "reference.db"
    reference.write_bytes(path.read_bytes())
    boundary = tagged_preparation(reference, target, key)
    assert boundary == {"immediate": "upsert", "deferred": "commit"}[constraint]
    assert projection(reference) == before == ([(0, 0)], [(4,)], [(7,)])
    owed = prepare_and_replay(tmp_path, target)
    assert projection(path) == before
    assert sql(path, "SELECT max_active_events FROM hosted_room_policy_capacity") == [(64,)]
    assert sql(path, "SELECT * FROM audit") == []
    assert sql(path, "PRAGMA foreign_key_check") == []
    failed = {"immediate": "hosted_room_policy_capacity", "deferred": "commit"}[constraint]
    assert [o.message for o in owed] == [
        f"rooms-policy-schema: {key}#a: {failed}: FOREIGN KEY constraint failed"
    ]
    assert sql(healthy, "SELECT through_seq,stopped_through_seq FROM hosted_room_policy_cursors") == [(1, 1)]


@pytest.mark.parametrize("constraint", ["immediate", "deferred"])
def test_foreign_keys_off_through_0_23_2_accept_the_same_write(tmp_path, constraint):
    # Control: through 0.23.2 the checkpoint connection has foreign keys off
    # (v0.23.2:gateway/hosted_room_policy_checkpoint.py:163-172), so the same orphan child row
    # commits and the sync runs. The engine's own check then refuses the new violation, as for any
    # step: the run rolls back and no original changes.
    path = fixture(tmp_path)
    room(path, "a", 1, cursor=0, stamp=4)
    event(path, "a", 1, "room.stop_requested", "e", {})
    audited(path, constraint)
    reference = tmp_path / "reference.db"
    reference.write_bytes(path.read_bytes())
    assert tagged_preparation(reference, "0.23.2", "state.db") is None
    assert sql(reference, "SELECT * FROM audit") == [(1,)]
    before = fingerprint(path)
    with pytest.raises(MigrationRolledBackError, match="new foreign key violation"):
        prepare_and_replay(tmp_path, "0.23.2")
    assert fingerprint(path) == before


@pytest.mark.parametrize("target", ["0.23.2", "1.0.2"])
def test_accepted_no_growth_upsert_is_kept_once_per_placement(tmp_path, target):
    # RR-03 control: a write the tagged writer accepts is no refusal, and it commits as there: the
    # trigger's row is kept, once for the placement (the service prepares a file once per process,
    # v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:97-107), not once per room.
    path = fixture(tmp_path)
    audited(path, "deferred", parent=True)
    for name in ("a", "b"):
        room(path, name, 1, cursor=0, stamp=4)
        event(path, name, 1, "room.stop_requested", "e", {})
    assert prepare_and_replay(tmp_path, target) == ()
    assert sql(path, "SELECT through_seq,stopped_through_seq FROM hosted_room_policy_cursors") == [
        (1, 1), (1, 1),
    ]
    assert sql(path, "SELECT max_active_events FROM hosted_room_policy_capacity") == [(64,)]
    assert sql(path, "SELECT * FROM audit") == [(1,)]
    assert sql(path, "PRAGMA foreign_key_check") == []


def growing(path, room_id="a", *, stamp=4):
    """A lagging room on a placement whose recorded capacity 10 is below every budget."""
    room(path, room_id, 1, cursor=0, stamp=stamp)
    event(path, room_id, 1, "room.stop_requested", "e", {})
    sql(path, "INSERT INTO hosted_room_policy_transcript VALUES(?,'t',7,'message.user',NULL)", (room_id,))
    sql(path, "UPDATE hosted_room_policy_capacity SET max_active_events=10")


@pytest.mark.parametrize("key", ["state.db", "shared-state.db"])
@pytest.mark.parametrize("second", ["accepted", "refused"])
@pytest.mark.parametrize("target", ["0.22.6", "0.23.2", "0.23.3", "1.0.2"])
def test_replay_reuses_the_preparation_room_policy_committed(tmp_path, target, second, key):
    # RR-03-REPEAT: the release initializes a file once for a budget and then only syncs
    # (v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:415-429,499-502; through 0.23.2 the
    # one constructor, v0.23.2:gateway/hosted_room_policy_checkpoint.py:145-159). room-policy commits
    # the growth, so replay must not run the upsert again: its trigger would write a second row
    # (accepted), or an orphan only then (refused: a false hold with foreign keys on, a rolled-back
    # migration with them off).
    path = fixture(tmp_path, key)
    growing(path)
    row = "CASE WHEN EXISTS(SELECT 1 FROM audit) THEN 2 ELSE 1 END" if second == "refused" else "1"
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.executescript(f"""
          CREATE TABLE audit_parent(id INTEGER PRIMARY KEY);
          INSERT INTO audit_parent VALUES(1);
          CREATE TABLE audit(id INTEGER REFERENCES audit_parent(id) DEFERRABLE INITIALLY DEFERRED);
          CREATE TRIGGER audited AFTER UPDATE ON hosted_room_policy_capacity
            BEGIN INSERT INTO audit VALUES({row}); END;
        """)
    reference = tmp_path / "reference.db"
    reference.write_bytes(path.read_bytes())
    assert tagged_preparation(reference, target, key) is None
    assert sql(reference, "SELECT * FROM audit") == [(1,)]
    # Control: a second initialization is what would differ.
    again = tagged_preparation(reference, target, key)
    foreign_keys = RELEASES.index(target) >= RELEASES.index("0.23.3")
    assert again == ("commit" if second == "refused" and foreign_keys else None)
    assert prepare_and_replay(tmp_path, target) == ()
    assert sql(path, "SELECT max_active_events FROM hosted_room_policy_capacity") == [(64,)]
    assert sql(path, "SELECT * FROM audit") == [(1,)]
    assert sql(path, "PRAGMA foreign_key_check") == []
    stamp = 4 if target == "0.22.6" else 5
    # At 0.22.6 the stamp is current, so the sync only appends; from 0.23.1 it resets first.
    assert projection(path) == ([(1, 1)], [(stamp,)], [(7,)] if stamp == 4 else [])


def test_each_migration_prepares_again(tmp_path):
    # Every release is another process with an empty cache: an outcome serves its own migration only.
    path = fixture(tmp_path)
    growing(path, stamp=1)
    audited(path, "deferred", parent=True)
    install = discover(tmp_path)
    targets = ("0.23.0", "0.23.1")
    migrations = [
        Migration(RELEASES[RELEASES.index(t) - 1], t,
                  tuple(s for s in registry.steps(t) if s.id in {"room-policy", "room-replay"}))
        for t in targets
    ]
    assert migrations[0].target == migrations[1].source
    assert run(install, migrations, evidence=detect(install), reporter=Mock(spec=Reporter)).owed == ()
    assert sql(path, "SELECT * FROM audit") == [(1,), (1,)]
    assert projection(path) == ([(1, 1)], [(5,)], [])


@pytest.mark.parametrize(("target", "budgets", "runs"), [
    ("1.0.2", (64, 64), 1),
    ("1.0.2", (234, 64), 1),  # the cached capacity covers a smaller budget
    ("1.0.2", (64, 234), 2),
    ("0.23.2", (64, 64), 1),
    ("0.23.2", (64, 234), 2),
])
def test_committed_outcome_serves_its_budget(tmp_path, monkeypatch, target, budgets, runs):
    # v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:424-429: again only for a larger budget.
    from types import SimpleNamespace

    from hermes_upgrade.passes import room_policy_memory as policy
    from hermes_upgrade.routines.rooms_policy_schema import preparation

    path = fixture(tmp_path)
    audited(path, "immediate", parent=True)
    ctx = SimpleNamespace(root=object())
    asked = iter(budgets)
    monkeypatch.setattr(policy, "budget", lambda _db, _state: next(asked))
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        for _ in budgets:
            state = SimpleNamespace(key="state.db", target=target, ctx=ctx)
            assert policy.prepare(db, state, *preparation(target)) is None
    assert sql(path, "SELECT * FROM audit") == [(1,)] * runs
    assert sql(path, "SELECT max_active_events FROM hosted_room_policy_capacity") == [(max(budgets),)]


def test_refused_preparation_is_never_an_outcome(tmp_path):
    # The refused COMMIT leaves the stored 64 equal to the request; only a real commit counts.
    from types import SimpleNamespace

    from hermes_upgrade.passes.room_policy_memory import prepare
    from hermes_upgrade.routines.rooms_policy_schema import preparation

    path = fixture(tmp_path, "shared-state.db")
    audited(path, "deferred")
    state = SimpleNamespace(key="shared-state.db", target="1.0.2", ctx=SimpleNamespace(root=object()))
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        for _ in range(2):
            assert prepare(db, state, *preparation("1.0.2")) == "commit: FOREIGN KEY constraint failed"
        db.execute("INSERT INTO audit_parent VALUES(1)")
        for _ in range(2):
            assert prepare(db, state, *preparation("1.0.2")) is None
    assert sql(path, "SELECT * FROM audit") == [(1,)]


@pytest.mark.parametrize("key", ["state.db", "shared-state.db"])
@pytest.mark.parametrize(("target", "old", "new"), [("0.22.6", 1, 4), ("0.23.2", 4, 5), ("1.0.2", 4, 5)])
@pytest.mark.parametrize("moved", ["stamp", "cursor", "unreadable"])
def test_position_is_read_after_the_preparation_commits(tmp_path, moved, target, old, new, key):
    # RR-03-POSITION: the sync reads cursor and stamp in its own transaction, after the preparation
    # committed (v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:366-389,431-437,499-502;
    # v0.22.6:gateway/hosted_room_policy_checkpoint.py:300-303). A no-growth preparation whose
    # trigger settles the position leaves nothing to reset or replay.
    path = fixture(tmp_path, key)
    before = {"stamp": (1, old), "cursor": (0, new), "unreadable": ("bad", old)}[moved]
    room(path, "a", 1, cursor=before[0], stamp=before[1])
    event(path, "a", 1, "message.user", "e", {"thread_id": "t"})
    sql(path, "INSERT INTO hosted_room_policy_transcript VALUES('a','t',1,'message.user',NULL)")
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.executescript(f"""
          CREATE TABLE track(what TEXT);
          CREATE TRIGGER settle AFTER UPDATE ON hosted_room_policy_capacity BEGIN
            UPDATE hosted_room_policy_cursors SET through_seq=1;
            UPDATE hosted_room_policy_transcript_state SET schema_version={new};
          END;
          CREATE TRIGGER deleted AFTER DELETE ON hosted_room_policy_transcript
            BEGIN INSERT INTO track VALUES('delete'); END;
          CREATE TRIGGER threaded AFTER INSERT ON hosted_room_policy_threads
            BEGIN INSERT INTO track VALUES('replay'); END;
        """)
    assert prepare_and_replay(tmp_path, target) == ()
    assert sql(path, "SELECT * FROM track") == []
    assert projection(path) == ([(1, 0)], [(new,)], [(1,)])


def test_position_moved_back_by_the_preparation_is_replayed(tmp_path):
    # The other direction: a stamp the preparation lowers is reset although it was current before.
    path = fixture(tmp_path)
    room(path, "a", 1, cursor=0, stamp=5)
    event(path, "a", 1, "room.stop_requested", "e", {})
    sql(path, "INSERT INTO hosted_room_policy_transcript VALUES('a','t',7,'message.user',NULL)")
    sql(path, """CREATE TRIGGER lower AFTER UPDATE ON hosted_room_policy_capacity
                 BEGIN UPDATE hosted_room_policy_transcript_state SET schema_version=4; END""")
    assert prepare_and_replay(tmp_path, "1.0.2") == ()
    assert projection(path) == ([(1, 1)], [(5,)], [])


@pytest.mark.parametrize("constraint", ["immediate", "deferred"])
def test_sync_writes_run_on_the_tagged_foreign_key_setting(tmp_path, constraint):
    # The sync's reset updates the cursor inside its own committed write
    # (v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:366-389,431-438); with foreign keys on
    # an orphan row written by a cursor trigger refuses that write, so the room keeps its projection.
    path = fixture(tmp_path)
    room(path, "a", 1, cursor=0, stamp=4)
    event(path, "a", 1, "room.stop_requested", "e", {})
    sql(path, "INSERT INTO hosted_room_policy_transcript VALUES('a','t',7,'message.user',NULL)")
    audited(path, constraint, table="hosted_room_policy_cursors")
    owed = prepare_and_replay(tmp_path, "1.0.2")
    assert projection(path) == ([(0, 0)], [(4,)], [(7,)])
    assert sql(path, "SELECT * FROM audit") == []
    assert len(owed) == 1 and "G15" in owed[0].message and "state.db#a" in owed[0].message


@pytest.mark.parametrize("outcome", ["committed", "statement", "commit"])
def test_tagged_connection_restores_the_engine_setting(tmp_path, outcome):
    # Foreign keys are on only for the tagged writes; the stage connection returns to the engine's
    # setting (engine/api.py StepContext.store: autocommit, foreign keys off) for later steps, also
    # after a refused statement or a refused COMMIT.
    from hermes_upgrade.lib.sqlitex import transaction
    from hermes_upgrade.passes.room_policy_memory import tagged_connection

    with closing(sqlite3.connect(tmp_path / "s.db", autocommit=True)) as db:
        db.executescript("""CREATE TABLE p(id INTEGER PRIMARY KEY);
            CREATE TABLE c(id INTEGER REFERENCES p(id) DEFERRABLE INITIALLY DEFERRED);
            CREATE TABLE i(id INTEGER REFERENCES p(id));""")
        db.execute("PRAGMA foreign_keys=OFF")
        statement = {"committed": "INSERT INTO p VALUES(1)", "statement": "INSERT INTO i VALUES(2)",
                     "commit": "INSERT INTO c VALUES(2)"}[outcome]
        try:
            with tagged_connection(db, "1.0.2"), transaction(db):
                assert db.execute("PRAGMA foreign_keys").fetchone()[0] == 1
                db.execute(statement)
        except sqlite3.IntegrityError:
            assert outcome != "committed"
        else:
            assert outcome == "committed"
        assert not db.in_transaction
        assert db.execute("PRAGMA foreign_keys").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM c").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM i").fetchone()[0] == 0
        with tagged_connection(db, "0.23.2"):
            assert db.execute("PRAGMA foreign_keys").fetchone()[0] == 0
