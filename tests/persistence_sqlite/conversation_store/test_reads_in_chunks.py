"""Beside working threads every row a read steps to is a wait of several milliseconds. A chat list, a chat's history and
the page the app opens a chat with must ask for their rows in chunks then, and answer what they always answer."""

import json
import sqlite3
from contextlib import closing

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state import packed_rows
from persistence.sqlite.conversation._store.local import POLICY_PREFIX
from persistence.sqlite.conversation._store.messages import append_messages_batch, get_messages, get_messages_as_conversation
from persistence.sqlite.conversation._store.sessions import create_session, list_sessions_rich

READS = {
    "chat list": lambda holder: list_sessions_rich(
        holder, limit=200, compact_rows=True, order_by_last_active=True, include_pinned=True),
    "history": lambda holder: get_messages_as_conversation(holder, "chat"),
    "opened chat": lambda holder: get_messages(holder, "chat", include_compacted=True, tool_preview_chars=100),
    "plain page": lambda holder: get_messages(holder, "chat"),
}


def _store(path, size):
    with StoreHolder(path) as holder:
        create_session(holder, "chat", "cli")
        append_messages_batch(holder, "chat", [{"role": "user", "content": f"message {n}"} for n in range(size)])
        for n in range(size):
            create_session(holder, f"c{n}", "cli")
            create_session(holder, f"fork{n}", "cli", parent_session_id=f"c{n}", model_config={"_branched_from": f"c{n}"})
            create_session(holder, f"reset{n}", "cli")
    with closing(sqlite3.connect(path)) as raw, raw:
        raw.executemany("INSERT INTO state_meta VALUES(?, ?)", [
            (f"{POLICY_PREFIX}o{n}", json.dumps({"session_id": f"o{n}", "lineage": [f"o{n}", f"reset{n}"]})) for n in range(size)])


def _statements(path, read):
    """*read*'s answer and the statements it ran, on a reader that has not cached anything yet."""
    statements = []
    with StoreHolder(path, read_only=True) as holder:
        holder._conn.set_trace_callback(statements.append)
        return read(holder), statements


@pytest.mark.parametrize("name", READS)
def test_rows_that_wait_are_read_in_chunks(tmp_path, monkeypatch, name):
    for size in (3, 50):
        _store(tmp_path / f"{size}" / "state.db", size)
    plain, _ = _statements(tmp_path / "50" / "state.db", READS[name])
    monkeypatch.setattr(packed_rows, "_WAIT_S", -1.0)
    monkeypatch.setattr(packed_rows, "_worth_asking_again", lambda waits, *_: waits >= 1)
    waited, many = _statements(tmp_path / "50" / "state.db", READS[name])
    _, few = _statements(tmp_path / "3" / "state.db", READS[name])
    assert waited == plain
    assert any("json_group_array(json_array(position" in sql for sql in many)
    assert len(many) == len(few)  # nothing is asked once per chat or message


@pytest.mark.parametrize("damage, damaged_id, preview", (
    ("started_at = 'damaged'", "by_row", "first of by_row"),  # a fork by row does not need its start
    ("id = x'ff'", b"\xff", None),
))
def test_a_damaged_fork_leaves_the_chat_list_whole(tmp_path, damage, damaged_id, preview):
    path = tmp_path / "state.db"
    with StoreHolder(path) as holder:
        create_session(holder, "parent", "cli")
        for name, boundary in (("by_row", {"_fork_after_row_id": 0}), ("by_time", {})):
            create_session(holder, name, "cli", parent_session_id="parent",
                           model_config={"_branched_from": "parent", **boundary})
            append_messages_batch(holder, name, [{"role": "user", "content": f"first of {name}"}])
        create_session(holder, "b'\\xff'", "cli")  # what the damaged id looks like as text
        append_messages_batch(holder, "b'\\xff'", [{"role": "user", "content": "of another chat"}])
    with closing(sqlite3.connect(path)) as raw, raw:
        raw.execute(f"UPDATE sessions SET {damage} WHERE id = 'by_row'")
    with StoreHolder(path, read_only=True) as holder:
        listed = {row["id"]: row.get("first_branch_message") for row in list_sessions_rich(holder, limit=10)}
    assert listed == {"parent": None, "b'\\xff'": None, damaged_id: preview, "by_time": "first of by_time"}
