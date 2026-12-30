"""A rotated chat reloads each tool result once, as its original.

Ported from legacy's ``tests/persistence_sqlite/conversation/test_rotated_tool_stub_paints_once.py`` (main
920965fb0c5): a rotating ``/compress`` carries the kept turns into the child with a stale tool result demoted to a
one-line stub under the original's uid and timestamp, the parent keeps the original live, and the display page
Desktop opens and the whole-lineage display read each paint that result once, as the original.
"""

from __future__ import annotations

from typing import Any

import pytest

from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession
from persistence.core.identity import SessionId
from tests.persistence_sqlite_v2.test_stmt_budgets import store  # noqa: F401 -- the sqlite-v2 store fixture

OUTPUT = "step output line\n" * 120
STUB = "[terminal output demoted at compaction \u2014 2,040 chars preserved in session history]"
PARENT, CHILD = SessionId("parent"), SessionId("child")


def _call(call_id: str) -> tuple[dict, ...]:
    return ({"id": call_id, "type": "function", "function": {"name": "terminal", "arguments": "{}"}},)


@pytest.fixture
def rotated(store: Any) -> Any:
    store.sessions.create(NewSession(PARENT, "desktop"))
    store.messages.append_batch(PARENT, [
        NewMessage("user", "first build", timestamp=100.0),
        NewMessage("assistant", "", tool_calls=_call("call_a"), timestamp=101.0),
        NewMessage("tool", OUTPUT, tool_call_id="call_a", tool_name="terminal", timestamp=102.0),
        NewMessage("assistant", "FIRST REPLY", timestamp=103.0),
        NewMessage("user", "latest build", timestamp=200.0),
        NewMessage("assistant", "", tool_calls=_call("call_b"), timestamp=201.0),
        NewMessage("tool", OUTPUT, tool_call_id="call_b", tool_name="terminal", timestamp=202.0),
        NewMessage("assistant", "LATEST REPLY", timestamp=203.0),
    ])
    kept = [NewMessage(r.role, STUB if i == 2 else r.content, timestamp=r.timestamp, message_uid=r.message_uid,
                       tool_call_id=r.tool_call_id, tool_name=r.tool_name,
                       tool_calls=tuple(c.tool_calls or ()))
            for i, (r, c) in enumerate(zip(store.messages.read_transcript(PARENT),
                                           store.messages.read_conversation(PARENT)))]
    store.lineage.publish_compression_child(PARENT, CompressionChild(session_id=CHILD, source="desktop"), kept,
                                            require_compression_lease=False)
    return store


def _shown(rows: Any) -> list[tuple[str, Any]]:
    return [(row.role, "OUTPUT" if row.content == OUTPUT else row.content) for row in rows]


EXPECTED = [
    ("user", "first build"), ("assistant", ""), ("tool", "OUTPUT"), ("assistant", "FIRST REPLY"),
    ("user", "latest build"), ("assistant", ""), ("tool", "OUTPUT"), ("assistant", "LATEST REPLY"),
]


def test_reload_page_paints_a_rotated_stub_once_as_its_original(rotated: Any):
    page = rotated.messages.read_transcript_page(CHILD, TranscriptRead(view=TranscriptView.DISPLAY, limit=120,
                                                                       latest=True, include_lineage=True))
    assert _shown(page.rows) == EXPECTED


def test_whole_lineage_display_read_paints_a_rotated_stub_once(rotated: Any):
    rows = rotated.messages.read_conversation(CHILD, ConversationRequest(view=TranscriptView.DISPLAY,
                                                                         include_lineage=True))
    assert _shown(rows) == EXPECTED
