"""``read_resume_with_prefix`` carries the ancestor display prefix from its own lineage read.

Ported from legacy's ``tests/persistence_sqlite/conversation/test_resume_prefix_one_read.py`` (main f200aa39893,
8a690e72b93): the prefix equals the separate ``ancestor_display_prefix`` read for a compression lineage, a /branch
fork, a plain and a missing session, editing it leaves the displayed history as read, the prefix is opt-in, and a
deeply nested ancestor payload reaches it intact. Legacy's decode-count and gateway fetch-count checks patch legacy
internals and have no v2 counterpart.
"""

from __future__ import annotations

from typing import Any

import pytest

from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, SessionLineageKind
from persistence.core.identity import SessionId
from tests.persistence_sqlite_v2.test_stmt_budgets import store  # noqa: F401 -- the sqlite-v2 store fixture


def _seed(store: Any) -> None:
    prev = None
    for i in range(3):
        sid = SessionId(f"seg-{i}")
        store.sessions.create(NewSession(sid, "tui", parent_session_id=prev))
        store.messages.append_batch(sid, [
            NewMessage("user", [{"type": "text", "text": f"{sid} q"},
                                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]),
            NewMessage("assistant", "", tool_calls=({"id": f"c{i}", "type": "function",
                                                     "function": {"name": "terminal", "arguments": "{}"}},)),
            NewMessage("tool", f"out {i}", tool_call_id=f"c{i}"),
            NewMessage("assistant", f"{sid} a", reasoning="r")])
        if i == 1:
            kept = store.messages.read_transcript(sid)[-2:]
            store.messages.compact(sid, [NewMessage("user", "[CONTEXT COMPACTION] s", compressed_summary=True),
                                         *(NewMessage(r.role, r.content, message_uid=r.message_uid,
                                                      timestamp=r.timestamp) for r in kept)])
        if i < 2:
            store.sessions.end(sid, "compression")
        prev = sid
    store.sessions.create(NewSession(SessionId("fork"), "tui", parent_session_id=SessionId("seg-2"),
                                     lineage_kind=SessionLineageKind.BRANCH))
    store.messages.append_batch(SessionId("fork"), [NewMessage("user", "f"), NewMessage("assistant", "g")])
    store.sessions.create(NewSession(SessionId("plain"), "tui"))
    store.messages.append_batch(SessionId("plain"), [NewMessage("user", "p")])


@pytest.mark.parametrize("target", ["seg-2", "seg-1", "fork", "plain", "nope"])
def test_resume_read_carries_the_separate_prefix_read(store: Any, target: str):
    _seed(store)
    resume = store.messages.read_resume_with_prefix(SessionId(target))
    assert resume.ancestor_prefix == store.lineage.ancestor_display_prefix(SessionId(target))
    assert store.messages.read_resume_conversations(SessionId(target)).ancestor_prefix is None
    if target == "seg-2":
        assert len(resume.ancestor_prefix) > 0
        first = resume.ancestor_prefix[0].as_openai_message()["content"]
        first[0]["text"] = "changed"
        assert resume.display[0].as_openai_message()["content"][0]["text"] == "seg-0 q"


def test_prefix_is_opt_in_and_leaves_model_and_display_as_the_plain_read(store: Any):
    _seed(store)
    plain = store.messages.read_resume_conversations(SessionId("seg-2"))
    full = store.messages.read_resume_with_prefix(SessionId("seg-2"))
    assert plain.ancestor_prefix is None
    assert (full.model, full.display) == (plain.model, plain.display) and full.ancestor_prefix


def test_deeply_nested_stored_ancestor_payload_reads_into_the_prefix(store: Any):
    nested: list = ["leaf"]
    for _ in range(540):
        nested = [nested]
    store.sessions.create(NewSession(SessionId("deep-0"), "tui"))
    store.messages.append_batch(SessionId("deep-0"), [
        NewMessage("user", "q"),
        NewMessage("assistant", "a", reasoning_details=[{"type": "reasoning.text", "text": "t", "x": nested}])])
    store.sessions.end(SessionId("deep-0"), "compression")
    store.sessions.create(NewSession(SessionId("deep-1"), "tui", parent_session_id=SessionId("deep-0")))
    store.messages.append_batch(SessionId("deep-1"), [NewMessage("user", "q2")])
    resume = store.messages.read_resume_with_prefix(SessionId("deep-1"))
    assert resume.ancestor_prefix == store.lineage.ancestor_display_prefix(SessionId("deep-1"))
    assert resume.ancestor_prefix[1].as_openai_message()["reasoning_details"][0]["x"] == nested
