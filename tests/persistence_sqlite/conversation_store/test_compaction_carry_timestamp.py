"""A compaction never writes a message twice, and a transcript already doubled paints it once (#155151).

The agent hands compaction its live rows without a ``timestamp``. The store adopts it from the durable
row, but on main it looked for that row only after deactivating it, so every carried copy was
re-stamped with the compaction time. That gave it a second display slot: the desktop transcript and
the resumed display painted an already delivered reply twice.
"""

from collections import Counter
from pathlib import Path

from persistence.sqlite._holder import StoreHolder

from persistence.sqlite.conversation._store.messages import (
    _display_rows_from_conn,
    append_message,
    archive_and_compact,
    get_messages,
    get_messages_as_conversation,
    replace_messages,
)
from persistence.sqlite.conversation._store.sessions import create_session


def _live_without_timestamps(db, sid):
    return [{k: v for k, v in m.items() if k != "timestamp"} for m in get_messages_as_conversation(db, sid)]


def test_repeated_in_place_compaction_paints_each_message_once(tmp_path):
    db = StoreHolder(Path(tmp_path) / "state.db")
    sid, ts = "carry", 1727000000.0
    create_session(db, sid, source="desktop")
    turns = []
    for n in range(4):
        append_message(db, sid, "user", f"ask {n}", timestamp=ts + 10 * n)
        append_message(db, sid, "assistant", f"reply {n}", timestamp=ts + 10 * n + 1)
        turns.append(n)
        if n in (1, 3):  # two compactions; each carries the last two turns as the agent holds them
            live = _live_without_timestamps(db, sid)
            archive_and_compact(db, sid, [{"role": "user", "content": f"[summary {n}]"}] + live[-4:], tail_count=4)

    shown = [m for m in get_messages(db, sid, include_compacted=True) if not str(m.get("content")).startswith("[summary")]
    painted = Counter(m["content"] for m in shown)
    assert {text: count for text, count in painted.items() if count > 1} == {}, painted
    assert set(painted) == {f"{kind} {n}" for n in turns for kind in ("ask", "reply")}
    # Every stored generation of a message keeps the timestamp it was first written with.
    stamps = {}
    for row in db._read_all(
            "SELECT message_uid, timestamp FROM messages WHERE session_id = ? AND message_uid IS NOT NULL", (sid,)):
        stamps.setdefault(row[0], set()).add(row[1])
    assert all(len(values) == 1 for values in stamps.values()), stamps

    # A concurrent active-only rewrite between the compactor's snapshot and its commit re-issues the row ids
    # its held dicts name; the commit must still claim those rows by uid, never leave two live copies.
    race = "race"
    create_session(db, race, source="desktop")
    for n in range(4):
        append_message(db, race, "user", f"ask {n}", timestamp=ts + 10 * n)
        append_message(db, race, "assistant", f"reply {n}", timestamp=ts + 10 * n + 1)
    held = get_messages_as_conversation(db, race, include_row_ids=True)
    replace_messages(db, race, [{k: v for k, v in m.items() if k != "_row_id"} for m in held], active_only=True)
    compacted = [{"role": "user", "content": "[summary]"}] + [dict(m) for m in held[-4:]]
    archive_and_compact(db, race, compacted, watermark=max(m["_row_id"] for m in held), tail_count=4,
                        carried_messages=compacted[1:])
    live = Counter(row[0] for row in db._read_all(
        "SELECT message_uid FROM messages WHERE session_id = ? AND active = 1 AND message_uid IS NOT NULL", (race,)))
    assert {uid: count for uid, count in live.items() if count > 1} == {}, live


def test_a_doubled_transcript_paints_each_message_once_and_a_new_duplicate_still_shows(tmp_path):
    """Read-side heal for state.db files a re-stamping writer already doubled: a copy with the same uid AND
    content folds onto its first row (earliest timestamp shown), on every display read. Stored rows are never
    touched, and a same-uid row with different content (a new writer duplicate) still shows."""
    db = StoreHolder(Path(tmp_path) / "state.db")
    sid, ts = "healed", 1727000000.0
    create_session(db, sid, source="desktop")
    for n in range(3):
        append_message(db, sid, "user", f"ask {n}", timestamp=ts + 10 * n)
        append_message(db, sid, "assistant", f"reply {n}", timestamp=ts + 10 * n + 1)
    archive_and_compact(db, sid, [{"role": "user", "content": "[summary]"}] + get_messages_as_conversation(db, sid)[-2:],
                        tail_count=2)
    archive_and_compact(db, sid, [{"role": "user", "content": "[summary 2]"}] + get_messages_as_conversation(db, sid)[-2:],
                        tail_count=2)

    # The field shape (#155151): an archived carried copy re-stamped with its compaction time, in its own slot.
    def restamp(conn):
        first = conn.execute("SELECT message_uid FROM messages WHERE session_id = ? AND content = 'reply 2' "
                             "ORDER BY id LIMIT 1", (sid,)).fetchone()[0]
        conn.execute("INSERT INTO messages (session_id, role, content, timestamp, message_uid, active, compacted) "
                     "VALUES (?, 'assistant', 'reply 2', 1797000000.0, ?, 0, 1)", (sid, first))
        conn.execute("UPDATE messages SET display_order = id WHERE session_id = ? AND display_order IS NULL", (sid,))
        return first

    uid = db._execute_write(restamp)
    stored = db._read_all("SELECT * FROM messages WHERE session_id = ? ORDER BY id", (sid,))

    def shown():
        indexed = db._read_retrying_ioerr(lambda conn: _display_rows_from_conn(conn, sid))
        return {"get_messages": [(m["content"], m["timestamp"]) for m in get_messages(db, sid, include_compacted=True)],
                "indexed page": [(r["content"], r["timestamp"]) for r in indexed]}

    for surface, rows in shown().items():
        assert [ts_ for text, ts_ in rows if text == "reply 2"] == [ts + 21], (surface, rows)
    def kept(rows):  # nothing deleted or rewritten (a read may still backfill the display_identity index column)
        return [(r["id"], r["content"], r["timestamp"], r["active"], r["compacted"], r["message_uid"]) for r in rows]

    assert kept(db._read_all("SELECT * FROM messages WHERE session_id = ? ORDER BY id", (sid,))) == kept(stored)

    # Control: a same-uid row with DIFFERENT content is a new writer duplicate, and must stay visible.
    db._execute_write(lambda conn: conn.execute(
        "INSERT INTO messages (session_id, role, content, timestamp, message_uid, active, compacted) "
        "VALUES (?, 'assistant', 'reply 2, rewritten', ?, ?, 0, 1)", (sid, ts + 21, uid)))
    db._execute_write(lambda conn: conn.execute(
        "UPDATE messages SET display_order = id WHERE session_id = ? AND display_order IS NULL", (sid,)))
    for surface, rows in shown().items():
        assert "reply 2, rewritten" in [text for text, _ in rows], (surface, rows)
