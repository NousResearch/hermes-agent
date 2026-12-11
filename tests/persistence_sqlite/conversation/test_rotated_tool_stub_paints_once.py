"""#162928: a compression rotation that carries a tool result into the child as a pruned stub paints that tool
result once, in place, as the parent's original.

The in-place compaction twin is ``test_compacted_tool_paints_once``. A rotation instead ends the parent and
publishes a child session: the parent's original stays ``active`` (its session is closed, not compacted), so
the same-session "later tool copy" rule never sees it. The stub's content differs from the original, so its
display key differs too, and the lineage read sent it as a second message, ordered by the child row's id:
after the turn's final answer. The Desktop then drew every carried stub as a tool call trailing that answer,
so the finished turn folded the answer away under "Worked for", and the turn's work time ran back to the
oldest carried tool result (hours, not minutes).
"""

import pytest

from persistence.conversation.messages import TranscriptView
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.compression import publish_compression_child
from persistence.sqlite.conversation._store.messages import append_messages_batch
from persistence.sqlite.conversation._store.sessions import create_session
from persistence.sqlite.conversation._store.transcript_paging import get_messages_page

FULL = "FULL " * 1000
STUB = "[terminal] ran `ls` -> pruned"
CALL = {"id": "call-1", "type": "function", "function": {"name": "terminal", "arguments": "{\"command\": \"ls\"}"}}
EXPECTED = [("user", "first ask"), ("assistant", ""), ("tool", FULL), ("assistant", "first answer"),
            ("user", "second ask"), ("assistant", "FINAL ANSWER")]


@pytest.fixture()
def db(tmp_path):
    holder = StoreHolder(tmp_path / "rotated.db")
    yield holder
    holder.close()


def _rotate(db: StoreHolder, carry_tool) -> None:
    """A parent with one tool turn and a later answer, rotated into ``child`` with every row carried;
    *carry_tool* rewrites the carried tool result."""
    create_session(db, "parent", source="desktop")
    append_messages_batch(db, "parent", [
        {"role": "user", "content": "first ask", "timestamp": 100.0},
        {"role": "assistant", "content": "", "timestamp": 101.0, "tool_calls": [CALL]},
        {"role": "tool", "content": FULL, "tool_call_id": "call-1", "tool_name": "terminal", "timestamp": 102.0},
        {"role": "assistant", "content": "first answer", "timestamp": 103.0},
        {"role": "user", "content": "second ask", "timestamp": 200.0},
        {"role": "assistant", "content": "FINAL ANSWER", "timestamp": 201.0},
    ])
    carried = [dict(row) for row in db._read_all(
        "SELECT role, content, tool_call_id, tool_calls, tool_name, timestamp, message_uid FROM messages "
        "WHERE session_id = 'parent' ORDER BY id", ())]
    for message in carried:
        if message["tool_calls"]:
            message["tool_calls"] = [CALL]
        if message["role"] == "tool":
            carry_tool(message)
    publish_compression_child(db, parent_session_id="parent", child_session_id="child", source="desktop",
                              messages=carried, require_compression_lease=False)


def _prune(message) -> None:
    message["content"] = STUB  # the compressor prunes the old tool output it carries forward


def _restamp(message) -> None:
    message["timestamp"] = 150.0  # a copy whose timestamp the rotation rewrote (#162887)


def _read(db: StoreHolder, view=TranscriptView.ACTIVE, latest=False, ancestors=True) -> list:
    rows, _more, _cursor = get_messages_page(db, "child", view=view, limit=500, latest=latest,
                                             include_ancestors=ancestors)
    return rows


@pytest.mark.parametrize("view", [TranscriptView.ACTIVE, TranscriptView.DISPLAY], ids=["active", "display"])
@pytest.mark.parametrize("latest", [False, True], ids=["oldest", "latest"])
@pytest.mark.parametrize("carry_tool", [_prune, _restamp], ids=["pruned", "restamped"])
def test_a_rotated_tool_copy_paints_once_in_place_as_its_original(db, view, latest, carry_tool):
    _rotate(db, carry_tool)
    rows = _read(db, view=view, latest=latest)
    assert [(row["role"], row["content"]) for row in rows] == EXPECTED
    assert next(row for row in rows if row["role"] == "tool")["session_id"] == "parent"


def test_an_identical_rotated_copy_keeps_the_row_it_was_shown_under(db):
    """Unchanged: an identical carried copy already folds by its display key onto the live, newest row."""
    _rotate(db, lambda message: None)
    rows = _read(db)
    assert [(row["role"], row["content"]) for row in rows] == EXPECTED
    assert next(row for row in rows if row["role"] == "tool")["session_id"] == "child"


def test_the_child_alone_still_shows_its_stub(db):
    """Without the parent in the read there is no original to stand for the stub: it stays."""
    _rotate(db, _prune)
    assert [row["content"] for row in _read(db, ancestors=False) if row["role"] == "tool"] == [STUB]


def test_results_of_two_calls_stay_two_rows(db):
    """Unchanged: a child tool result of another call is no copy, even with the same output text."""
    _rotate(db, _prune)
    append_messages_batch(db, "child", [
        {"role": "user", "content": "third ask", "timestamp": 300.0},
        {"role": "assistant", "content": "", "timestamp": 301.0,
         "tool_calls": [{**CALL, "id": "call-2"}]},
        {"role": "tool", "content": FULL, "tool_call_id": "call-2", "tool_name": "terminal", "timestamp": 302.0},
    ])
    assert [row["tool_call_id"] for row in _read(db) if row["role"] == "tool"] == ["call-1", "call-2"]
