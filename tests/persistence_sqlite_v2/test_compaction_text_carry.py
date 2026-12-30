"""A restored prompt carried through compaction keeps its durable bytes and still precedes the progress it prompted.

Ported from legacy's ``tests/persistence_sqlite/conversation_store/test_compaction_text_carry.py`` (main c187e96d5ca,
c7af1b21152). Not ported: the ``covered`` mode (legacy's ``covered_ids`` argument), and the two cases that forge a
legacy display split or null display slots with SQL on legacy's ``messages`` table.
"""

from __future__ import annotations

from typing import Any

import pytest

from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession
from tests.persistence_sqlite_v2.test_stmt_budgets import store  # noqa: F401 -- the sqlite-v2 store fixture


@pytest.mark.parametrize("mode", ["watermark", "rotation"])
def test_restored_text_keeps_its_durable_bytes_without_changing_model_input(store: Any, mode: str):
    store.sessions.create(NewSession("s", "cli"))
    prompt = "\tcheck the build\r\n"
    for ts, (role, text) in enumerate([("user", prompt), ("assistant", "working"), ("assistant", "done\n")], start=1):
        store.messages.append("s", NewMessage(role, text, timestamp=ts))
    original, _, answer = store.messages.read_conversation("s", ConversationRequest(include_row_ids=True))
    carried = [original, answer]
    handoff = [NewMessage.from_live(m.as_openai_message()) for m in carried]
    if mode == "rotation":
        tip = "child"
        store.lineage.publish_compression_child(
            "s", CompressionChild(session_id=tip, source="cli"), handoff, require_compression_lease=False,
            watermark=store.messages.active_watermark("s").last_active)
    else:
        tip = "s"
        store.messages.compact(tip, handoff, watermark=store.messages.active_watermark("s"), carried_tail_count=1)
    assert [r.content for r in store.messages.read_transcript(tip)] == [prompt, "done\n"]
    resume = store.messages.read_resume_conversations(tip)
    assert [m.content for m in carried] == [m.content for m in resume.model] == [prompt.strip(), "done"]
    assert [m.content for m in resume.display] == [prompt.strip(), "working", "done"]


def test_existing_split_is_folded_before_paging_but_repeats_and_edits_survive(store: Any):
    m = store.messages
    store.sessions.create(NewSession("s", "cli"))
    m.append("s", NewMessage("user", "check\n", timestamp=1, message_uid="a" * 32))
    m.append("s", NewMessage("assistant", "working", timestamp=2))
    m.compact("s", [], watermark=m.active_watermark("s"))
    m.append("s", NewMessage("user", "check", timestamp=1, message_uid="a" * 32))
    m.append("s", NewMessage("assistant", "done", timestamp=3))
    m.append("s", NewMessage("user", "check", timestamp=4))
    expected = ["check", "working", "done", "check"]
    pages = [m.read_transcript_page("s", TranscriptRead(view=TranscriptView.DISPLAY, latest=True, limit=2,
                                                        offset=offset)).rows for offset in (2, 0)]
    assert [r.content.strip() for page in pages for r in page] == expected
    assert m.display_count("s") == len(expected)
    assert [e.timestamp for e in m.read_session_timeline("s").entries] == [1, 4]
    resume = m.read_resume_conversations("s")
    assert [x.content for x in resume.display] == expected
    assert [x.content for x in resume.model] == ["check", "done", "check"]
    m.compact("s", [NewMessage("user", "edited", timestamp=1, message_uid="a" * 32)],
              watermark=m.active_watermark("s"))
    # The original and edit remain on disk. With the SAME uid, the edit is the actionable
    # version of the first prompt, not a second prompt at the end of the page (#155151).
    assert [r.content for r in m.read_transcript("s", TranscriptRead(view=TranscriptView.ALL))] == [
        "check\n", "working", "check", "done", "check", "edited"]
    assert [r.content.strip() for r in m.read_transcript("s", TranscriptRead(view=TranscriptView.DISPLAY))] == [
        "edited", *expected[1:]]


def test_rotation_only_folds_old_stripped_copies_for_display(store: Any):
    store.sessions.create(NewSession("s", "cli"))
    store.messages.append("s", NewMessage("user", "ask\n", timestamp=1, message_uid="a" * 32))
    store.lineage.publish_compression_child("s", CompressionChild(session_id="child", source="cli"),
                                            [NewMessage("assistant", "working", timestamp=2)],
                                            require_compression_lease=False)
    store.messages.append("child", NewMessage("user", "ask", timestamp=1, message_uid="a" * 32))
    for view in (TranscriptView.ACTIVE, TranscriptView.ALL, TranscriptView.DISPLAY):
        rows = store.messages.read_transcript_page("child", TranscriptRead(view=view, include_lineage=True)).rows
        expected = ["ask\n", "working"]
        if view != TranscriptView.DISPLAY:
            expected.append("ask")
        assert [r.content for r in rows] == expected, view
