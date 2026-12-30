"""A held message is its ``message_uid``, not its text, when an in-place compaction decides what it summarized.

Ported from legacy's ``tests/persistence_sqlite/conversation_store/test_held_repeat_coverage.py`` (main b913049e2f3)
through the storage protocol: the chat is appended and reloaded through ``messages``, the edit made after the load is
``set_user_message_content`` (legacy's in-place ``UPDATE``), the commit is ``commit_compaction`` on the store, and the
live and archived rows are read through ``read_transcript``.
"""

from __future__ import annotations

from typing import Any

import pytest

from agent.compaction.conversation_compression_archive import commit_compaction, coverage_for_commit
from gateway.run import _build_gateway_agent_history
from persistence import RowVisibility
from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession
from tests.persistence_sqlite_v2.test_stmt_budgets import store  # noqa: F401 -- the sqlite-v2 store fixture

SID = "sid"
SUMMARY = {"role": "user", "content": "SUMMARY"}
CHAT = [("user", "first"), ("assistant", "start"), *[("user", "again"), ("assistant", "same")] * 2]


def _loaded(store: Any) -> list[dict]:
    store.sessions.create(NewSession(SID, "telegram"))
    for role, content in CHAT:
        store.messages.append(SID, NewMessage(role, content))
    conversation = [m.as_openai_message() for m in store.messages.read_conversation(
        SID, ConversationRequest(repair_alternation=True))]
    held, _ = _build_gateway_agent_history(conversation, inject_timestamps=True)
    assert held[0]["content"] != "first"  # the replay renders a timestamp into the prompt
    return held


def _compact(store: Any, held: list[dict], tail_count: int) -> None:
    covered, unresolved = coverage_for_commit(None, SID, held, persistence=store)
    commit_compaction(None, store, SID, [dict(SUMMARY), *map(dict, held[len(held) - tail_count:])],
                      tail_count=tail_count, watermark=store.messages.active_watermark(SID).last_active,
                      covered_ids=covered, unresolved_held=unresolved)


def _live(store: Any) -> list[Any]:
    return list(store.messages.read_transcript(SID))


@pytest.mark.parametrize("edited", [None, 0, 4], ids=["no_edit", "edit_in_summary", "edit_in_kept_tail"])
def test_repeated_text_keeps_what_another_surface_wrote_after_the_load(store: Any, edited: Any):
    held = _loaded(store)
    rows = _live(store)
    store.messages.append(SID, NewMessage("user", "BRIEF"))
    if edited is not None:
        assert store.messages.set_user_message_content(SID, rows[edited].id, "EDITED")

    _compact(store, held, tail_count=2)

    live = [row.content for row in _live(store)]
    assert live == ["SUMMARY", held[-2]["content"], "same", *(["EDITED"] if edited is not None else []), "BRIEF"]
    # Every summarized message stays in recall: none is hidden in place of a kept message's original.
    every = store.messages.read_transcript(SID, TranscriptRead(view=TranscriptView.ALL))
    archived = {row.id for row in every if row.visibility is RowVisibility.COMPACTION_ARCHIVED}
    assert archived == {row.id for index, row in enumerate(rows[:4]) if index != edited}


def test_an_unsaved_prompt_repeating_earlier_text_keeps_the_proof(store: Any):
    held = [*_loaded(store), {"role": "user", "content": "again", "message_uid": "not-saved-yet"}]
    store.messages.append(SID, NewMessage("user", "BRIEF"))

    _compact(store, held, tail_count=0)

    assert [row.content for row in _live(store)] == ["SUMMARY", "BRIEF"]
