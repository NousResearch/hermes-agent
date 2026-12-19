"""Carried copies keep their original timestamp across in-place compactions (#155151).

The agent hands compaction its live rows without a ``timestamp``. The store adopts it from the durable
row, but on main it looked for that row only after deactivating it, so every carried copy was
re-stamped with the compaction time. That gave it a second display slot: the desktop transcript and
the resumed display painted an already delivered reply twice.
"""

from collections import Counter
from pathlib import Path

from persistence.sqlite._holder import StoreHolder

from persistence.sqlite.conversation._store.messages import (
    append_message,
    archive_and_compact,
    get_messages,
    get_messages_as_conversation,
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
