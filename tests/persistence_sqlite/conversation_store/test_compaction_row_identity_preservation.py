"""Tests for compaction carried-row identity preservation (#139210 / #148114).

Scope: the identity seam in ``_stamp_kept_live_prefix`` and ``replace_messages(archive_dropped=True)``.
Uses a throwaway profile via conftest's sandbox, never the production ~/.hermes.
"""
import pytest

from agent.message_metadata import MESSAGE_UID
from persistence.sqlite.conversation._store.messages import (
    _insert_message_rows,
    _stamp_kept_live_prefix,
    replace_messages,
)
from persistence.sqlite.conversation._store.sessions import create_session
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder


@pytest.fixture()
def db(tmp_path):
    handle = open_persistence(profile_scope(home=tmp_path), eager=True)
    holder = raw_holder(handle)
    create_session(holder, "s-identity", source="cli")
    yield holder
    handle.close()


def _seed(db, session_id="s-identity", msgs=None):
    if session_id != "s-identity":
        create_session(db, session_id, source="cli")
    if msgs is None:
        msgs = [
            {"role": "user", "content": "q1", "timestamp": 1000.0, "message_uid": "uid-q1"},
            {"role": "assistant", "content": "a1", "timestamp": 1001.0, "message_uid": "uid-a1"},
            {"role": "user", "content": "q2", "timestamp": 2000.0, "message_uid": "uid-q2"},
        ]
    db._execute_write(lambda conn: _insert_message_rows(db, conn, session_id, msgs))
    return db._conn.execute(
        "SELECT id, role, content, tool_call_id, tool_calls, message_uid, timestamp "
        "FROM messages WHERE session_id = ? AND active = 1 ORDER BY id",
        (session_id,),
    ).fetchall()


def _active_rows(db, session_id="s-identity"):
    return db._conn.execute(
        "SELECT id, role, content, message_uid, timestamp, active "
        "FROM messages WHERE session_id = ? AND active = 1 ORDER BY id",
        (session_id,),
    ).fetchall()


def test_control_leading_prefix_restores_uid(db):
    live = _seed(db)
    carried = [dict(role="user", content="q1"), dict(role="assistant", content="a1")]
    kept = _stamp_kept_live_prefix(db, live, carried)
    assert kept == 2
    assert [m.get(MESSAGE_UID) for m in carried] == ["uid-q1", "uid-a1"]


def test_red_carried_row_after_a_new_row_restores_uid(db):
    """A carried row beyond the contiguous prefix must keep its durable uid and timestamp."""
    live = _seed(db)
    # Row 0 is carried, row 1 is genuinely new, row 2 is carried. All wire-stripped.
    carried = [
        dict(role="user", content="q1"),
        dict(role="assistant", content="NEW_TURN"),
        dict(role="user", content="q2"),
    ]
    kept = _stamp_kept_live_prefix(db, live, carried)
    assert kept == 1
    assert carried[0].get(MESSAGE_UID) == "uid-q1"
    assert carried[0].get("timestamp") == 1000.0
    assert carried[1].get(MESSAGE_UID) is None
    assert carried[2].get(MESSAGE_UID) == "uid-q2"
    assert carried[2].get("timestamp") == 2000.0
    assert carried[2].get("_row_id") == live[2][0]


def test_new_row_with_no_identity_match_gets_fresh_uid(db):
    """A genuinely new row receives a fresh uid while carried rows after it keep theirs."""
    live = _seed(db)
    carried = [
        dict(role="user", content="q1"),
        dict(role="assistant", content="NEW_TURN"),
        dict(role="user", content="q2"),
    ]
    replace_messages(db, "s-identity", carried, active_only=True, archive_dropped=True)

    active = _active_rows(db)
    assert [r["content"] for r in active] == ["q1", "NEW_TURN", "q2"]
    assert active[0]["id"] == live[0]["id"]
    assert active[0]["message_uid"] == "uid-q1"
    assert active[0]["timestamp"] == 1000.0

    fresh_uid = active[1]["message_uid"]
    assert fresh_uid and fresh_uid not in {"uid-q1", "uid-a1", "uid-q2"}

    assert active[2]["message_uid"] == "uid-q2"
    assert active[2]["timestamp"] == 2000.0


def test_repeated_prompt_at_different_timestamp_not_collapsed(db):
    """Repeated identical prompts at different times stay distinct and are not content-collapsed."""
    _seed(
        db,
        session_id="s-repeat",
        msgs=[
            {"role": "user", "content": "repeat", "timestamp": 1000.0, "message_uid": "uid-r1"},
            {"role": "assistant", "content": "a1", "timestamp": 1001.0, "message_uid": "uid-a1"},
            {"role": "user", "content": "repeat", "timestamp": 2000.0, "message_uid": "uid-r2"},
        ],
    )
    carried = [
        dict(role="user", content="repeat"),
        dict(role="assistant", content="NEW_REPLY"),
        dict(role="user", content="repeat"),
        dict(role="user", content="repeat", timestamp=3000.0),
    ]
    replace_messages(db, "s-repeat", carried, active_only=True, archive_dropped=True)

    active = _active_rows(db, "s-repeat")
    assert [r["content"] for r in active] == ["repeat", "NEW_REPLY", "repeat", "repeat"]
    assert active[0]["message_uid"] == "uid-r1"
    assert active[0]["timestamp"] == 1000.0
    assert active[2]["message_uid"] == "uid-r2"
    assert active[2]["timestamp"] == 2000.0
    assert active[3]["message_uid"] not in {"uid-r1", "uid-a1", "uid-r2"}
    assert active[3]["timestamp"] == 3000.0


def test_new_repeated_prompt_after_summary_does_not_steal_earlier_uid(db):
    """A new prompt with explicit newer timestamp does not adopt an earlier live row's uid."""
    _seed(
        db,
        session_id="s-repeat-ts",
        msgs=[
            {"role": "user", "content": "repeat", "timestamp": 1000.0, "message_uid": "uid-r1"},
            {"role": "assistant", "content": "a1", "timestamp": 1001.0, "message_uid": "uid-a1"},
        ],
    )
    carried = [
        dict(role="assistant", content="SUMMARY"),
        dict(role="user", content="repeat", timestamp=2500.0),
    ]
    replace_messages(db, "s-repeat-ts", carried, active_only=True, archive_dropped=True)

    active = _active_rows(db, "s-repeat-ts")
    assert [r["content"] for r in active] == ["SUMMARY", "repeat"]
    assert active[1]["message_uid"] != "uid-r1"
    assert active[1]["timestamp"] == 2500.0


def test_out_of_order_carried_rows_do_not_steal_earlier_identity(db):
    """Order guard: a carried row may not adopt a live row that sits before an already-matched one."""
    _seed(
        db,
        session_id="s-order",
        msgs=[
            {"role": "user", "content": "A", "timestamp": 1000.0, "message_uid": "uid-A"},
            {"role": "assistant", "content": "B", "timestamp": 1001.0, "message_uid": "uid-B"},
        ],
    )
    live = db._conn.execute(
        "SELECT id, role, content, tool_call_id, tool_calls, message_uid, timestamp "
        "FROM messages WHERE session_id='s-order' AND active=1 ORDER BY id"
    ).fetchall()
    carried = [dict(role="assistant", content="B"), dict(role="user", content="A")]
    _stamp_kept_live_prefix(db, live, carried)
    assert carried[0].get(MESSAGE_UID) == "uid-B"
    assert carried[1].get(MESSAGE_UID) is None


def test_carried_tail_beyond_replacement_length_preserves_uid_and_inactive_stay_archived(db):
    """All active live rows are eligible even when len(messages) < len(live); inactive rows stay untouched."""
    live = _seed(
        db,
        session_id="s-tail",
        msgs=[
            {"role": "user", "content": "m0", "timestamp": 100.0, "message_uid": "uid-0"},
            {"role": "assistant", "content": "m1", "timestamp": 101.0, "message_uid": "uid-1"},
            {"role": "user", "content": "m2", "timestamp": 102.0, "message_uid": "uid-2"},
            {"role": "assistant", "content": "m3", "timestamp": 103.0, "message_uid": "uid-3"},
            {"role": "user", "content": "m4", "timestamp": 104.0, "message_uid": "uid-4"},
        ],
    )
    # Archive m0 beforehand so we also verify archived rows cannot be matched or re-activated.
    db._execute_write(
        lambda conn: conn.execute("UPDATE messages SET active = 0 WHERE id = ?", (live[0]["id"],))
    )
    carried = [
        dict(role="assistant", content="SUMMARY"),
        dict(role="user", content="m0"),
        dict(role="assistant", content="m3"),
        dict(role="user", content="m4"),
    ]
    replace_messages(db, "s-tail", carried, active_only=True, archive_dropped=True)

    active = _active_rows(db, "s-tail")
    assert [r["content"] for r in active] == ["SUMMARY", "m0", "m3", "m4"]
    assert active[1]["message_uid"] != "uid-0"  # m0 was inactive, so it was not matched
    assert active[2]["message_uid"] == "uid-3" and active[2]["timestamp"] == 103.0
    assert active[3]["message_uid"] == "uid-4" and active[3]["timestamp"] == 104.0
    archived_m0 = db._conn.execute(
        "SELECT active FROM messages WHERE id = ?", (live[0]["id"],)
    ).fetchone()
    assert archived_m0["active"] == 0


def test_compacted_tail_beyond_limit_window_preserves_uid_and_timestamp(db):
    """Compaction shrinking len(messages) below len(live) must still match carried tail rows."""
    live = _seed(
        db,
        session_id="s-long-compaction",
        msgs=[
            {
                "role": "user" if i % 2 == 0 else "assistant",
                "content": f"m{i}",
                "timestamp": 100.0 + i,
                "message_uid": f"uid-{i}",
            }
            for i in range(12)
        ],
    )
    carried = [
        dict(role="assistant", content="SUMMARY"),
        dict(role="user", content="m10"),
        dict(role="assistant", content="m11"),
    ]
    replace_messages(db, "s-long-compaction", carried, active_only=True, archive_dropped=True)

    active = _active_rows(db, "s-long-compaction")
    assert [r["content"] for r in active] == ["SUMMARY", "m10", "m11"]
    seeded_uids = {f"uid-{i}" for i in range(12)}
    assert active[0]["message_uid"] and active[0]["message_uid"] not in seeded_uids
    assert active[1]["message_uid"] == "uid-10" and active[1]["timestamp"] == 110.0
    assert active[2]["message_uid"] == "uid-11" and active[2]["timestamp"] == 111.0
    archived = db._conn.execute(
        f"SELECT active FROM messages WHERE id IN ({','.join('?' for _ in live)})",
        [r["id"] for r in live],
    ).fetchall()
    assert all(r["active"] == 0 for r in archived)


def test_prefix_plus_compacted_tail_beyond_limit_window_preserves_all_identities(db):
    """Kept leading prefix plus carried tail beyond len(messages)+1 both retain original identities."""
    live = _seed(
        db,
        session_id="s-prefix-tail",
        msgs=[
            {
                "role": "user" if i % 2 == 0 else "assistant",
                "content": f"m{i}",
                "timestamp": 200.0 + i,
                "message_uid": f"uid-{i}",
            }
            for i in range(10)
        ],
    )
    carried = [
        dict(role="user", content="m0"),
        dict(role="assistant", content="SUMMARY"),
        dict(role="user", content="m8"),
        dict(role="assistant", content="m9"),
    ]
    replace_messages(db, "s-prefix-tail", carried, active_only=True, archive_dropped=True)

    active = _active_rows(db, "s-prefix-tail")
    assert [r["content"] for r in active] == ["m0", "SUMMARY", "m8", "m9"]
    assert active[0]["id"] == live[0]["id"]
    assert active[0]["message_uid"] == "uid-0" and active[0]["timestamp"] == 200.0
    seeded_uids = {f"uid-{i}" for i in range(10)}
    assert active[1]["message_uid"] and active[1]["message_uid"] not in seeded_uids
    assert active[2]["message_uid"] == "uid-8" and active[2]["timestamp"] == 208.0
    assert active[3]["message_uid"] == "uid-9" and active[3]["timestamp"] == 209.0


def test_empty_replacement_archives_all_active_rows(db):
    """Replacing with [] under archive_dropped=True archives all active rows."""
    live = _seed(
        db,
        session_id="s-empty-archive",
        msgs=[
            {
                "role": "user" if i % 2 == 0 else "assistant",
                "content": f"m{i}",
                "timestamp": 300.0 + i,
                "message_uid": f"uid-{i}",
            }
            for i in range(4)
        ],
    )
    replace_messages(db, "s-empty-archive", [], active_only=True, archive_dropped=True)

    assert _active_rows(db, "s-empty-archive") == []
    archived = db._conn.execute(
        f"SELECT active FROM messages WHERE id IN ({','.join('?' for _ in live)})",
        [r["id"] for r in live],
    ).fetchall()
    assert all(r["active"] == 0 for r in archived)
