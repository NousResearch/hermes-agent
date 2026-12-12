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


def fixture(root, key="state.db"):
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
