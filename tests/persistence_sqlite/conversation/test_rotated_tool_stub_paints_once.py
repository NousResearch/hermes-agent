"""A rotated chat reloads each tool result once, as its original (#168423).

A rotating ``/compress`` carries the kept turns into the child session, and the lean tail rewrites the
stale tool results it keeps into one-line stubs (``[terminal output demoted at compaction …]``) under the
originals' ``message_uid`` and timestamp. The parent keeps those originals live. The display read
showed both: the stub's content misses the original's display key, and the later-copy rule only looked
within one session, so every stub was painted at its child row id, after the parent's last reply, where
Desktop folded it into the latest turn's "Worked for" line. Real SQLite store, real
``publish_compression_child``, the paged read Desktop opens a chat with.
"""

import pytest

from persistence.conversation.messages import TranscriptView
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.compression import publish_compression_child
from persistence.sqlite.conversation._store.messages import append_messages_batch, get_messages_as_conversation
from persistence.sqlite.conversation._store.sessions import create_session
from persistence.sqlite.conversation._store.transcript_paging import get_messages_page

OUTPUT = "step output line\n" * 120
STUB = "[terminal output demoted at compaction — 2,040 chars preserved in session history]"


def _call(call_id: str) -> list[dict]:
    return [{"id": call_id, "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]


@pytest.fixture
def rotated(tmp_path):
    db = StoreHolder(tmp_path / "rotated.db")
    create_session(db, "parent", source="desktop")
    append_messages_batch(db, "parent", [
        {"role": "user", "content": "first build", "timestamp": 100.0},
        {"role": "assistant", "content": "", "tool_calls": _call("call_a"), "timestamp": 101.0},
        {"role": "tool", "content": OUTPUT, "tool_call_id": "call_a", "tool_name": "terminal", "timestamp": 102.0},
        {"role": "assistant", "content": "FIRST REPLY", "timestamp": 103.0},
        {"role": "user", "content": "latest build", "timestamp": 200.0},
        {"role": "assistant", "content": "", "tool_calls": _call("call_b"), "timestamp": 201.0},
        {"role": "tool", "content": OUTPUT, "tool_call_id": "call_b", "tool_name": "terminal", "timestamp": 202.0},
        {"role": "assistant", "content": "LATEST REPLY", "timestamp": 203.0},
    ])
    kept = [dict(row) for row in db._read_all(
        "SELECT role, content, timestamp, message_uid, tool_call_id, tool_calls, tool_name FROM messages "
        "WHERE session_id = 'parent' ORDER BY id")]
    kept[2]["content"] = STUB  # the lean tail demotes the stale result it carries
    publish_compression_child(db, parent_session_id="parent", child_session_id="child", source="desktop",
                              messages=kept, require_compression_lease=False)
    try:
        yield db
    finally:
        db.close()


def _shown(rows) -> list[tuple[str, str]]:
    return [(row["role"], "OUTPUT" if row["content"] == OUTPUT else row["content"]) for row in rows]


EXPECTED = [
    ("user", "first build"), ("assistant", ""), ("tool", "OUTPUT"), ("assistant", "FIRST REPLY"),
    ("user", "latest build"), ("assistant", ""), ("tool", "OUTPUT"), ("assistant", "LATEST REPLY"),
]


def test_reload_page_paints_a_rotated_stub_once_as_its_original(rotated):
    rows, _has_more, _cursor = get_messages_page(rotated, "child", view=TranscriptView.DISPLAY, limit=120,
                                                 latest=True, include_ancestors=True)
    assert _shown(rows) == EXPECTED


def test_whole_lineage_display_read_paints_a_rotated_stub_once(rotated):
    rows = get_messages_as_conversation(rotated, "child", include_ancestors=True, include_compacted=True)
    assert _shown(rows) == EXPECTED
