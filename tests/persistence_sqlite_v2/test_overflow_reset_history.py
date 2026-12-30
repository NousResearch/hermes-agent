"""A local chat Hermes itself moved to an empty session, because it no longer fitted its model, still shows its earlier
messages; the model starts from the empty session. Every other reset is a boundary.

Ported from legacy's ``tests/gateway/test_overflow_reset_history_readable.py`` (main 91f651d26fa, f1e0ce37a27) onto the
storage verbs the gateway calls there.
"""

from __future__ import annotations

from typing import Any

import pytest

from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptRead, TranscriptView
from persistence.core.identity import SessionId
from tests.persistence_sqlite_v2.test_runtime_v2 import P, begin, local, receipt
from tests.persistence_sqlite_v2.test_stmt_budgets import store

MOVED = ("20261228_101112_0a1b2c3d", "20261228_111213_1a2b3c4d")


def _say(store: Any, sid: str, *texts: str) -> None:
    for role, text in zip(("user", "assistant"), texts):
        store.messages.append(SessionId(sid), NewMessage(role, text))


def _ran_out_of_room(store: Any, epoch: int, owner: str, sid: str) -> None:
    """Settle a turn of the chat that ran in ``sid`` and could not be compressed to fit its model."""
    store.admissions.admit(epoch=epoch, principal_id=P, session_id=owner, request_id=f"overflow-{sid}",
                           payload={"text": "is it done?"})
    turn = store.admissions.claim(epoch=epoch, session_id=owner)
    store.admissions.settle(epoch=epoch, admission_id=turn.admission_id, generation=turn.generation, outcome="failed",
                            result={"result": {"session_id": sid, "failed": True, "compression_exhausted": True}})


def _move(store: Any, epoch: int, owner: str, parent: str, child: str) -> None:
    store.bindings.reset_target(epoch=epoch, parent_session_id=SessionId(parent),
                                entry={**receipt(store, owner)["entry"], "session_id": child})


def _texts(messages: Any) -> list[Any]:
    return [m.content for m in messages]


def test_a_chat_emptied_by_an_overflow_shows_its_earlier_messages_but_the_model_does_not_get_them(store: Any):
    epoch = begin(store)
    owner = local(store)
    _say(store, owner, "the thesis", "chapter one")
    tip = owner
    for moved, prompt in zip(MOVED, ("continue", "and now?")):   # twice: a chat that overflowed again was moved again
        _ran_out_of_room(store, epoch, owner, tip)
        _move(store, epoch, owner, tip, moved)
        tip = moved
        _say(store, tip, prompt)
    sid, shown = SessionId(tip), ["the thesis", "chapter one", "continue", "and now?"]
    assert store.lineage.resume_lineage_ids(sid) == (owner, *MOVED)
    opened = store.messages.read_resume_with_prefix(sid)
    assert (_texts(opened.display), _texts(opened.model)) == (shown, ["and now?"])
    assert opened.ancestor_prefix == store.lineage.ancestor_display_prefix(sid)
    assert _texts(opened.ancestor_prefix) == shown[:-1]
    display = ConversationRequest(view=TranscriptView.DISPLAY, include_lineage=True)
    assert _texts(store.messages.read_conversation(sid, display)) == shown
    assert _texts(store.messages.read_conversation(sid, ConversationRequest(include_lineage=True))) == ["and now?"]
    assert store.messages.assert_resume_safe(sid, max_messages=9) == len(shown)
    assert [e.preview for e in store.messages.read_session_timeline(sid).entries] == [shown[0], *shown[2:]]
    pages, cursor = [], None
    while True:
        page = store.messages.read_transcript_page(sid, TranscriptRead(
            view=TranscriptView.DISPLAY, latest=True, limit=1, before_cursor=cursor, include_lineage=True))
        pages = [*_texts(page.rows), *pages]
        if (cursor := page.next_cursor) is None:
            break
    assert pages == shown


@pytest.mark.parametrize("child, ran_out", [("9f8e7d6c5b4a39281706f5e4d3c2b1a0", True), (MOVED[0], False)],
                         ids=["the user cleared it", "the turn had room"])
def test_every_other_reset_stays_a_boundary(store: Any, child: str, ran_out: bool):
    epoch = begin(store)
    owner = local(store)
    _say(store, owner, "the thesis")
    if ran_out:
        _ran_out_of_room(store, epoch, owner, owner)
    _move(store, epoch, owner, owner, child)
    _say(store, child, "something else")
    assert store.lineage.resume_lineage_ids(SessionId(child)) == (child,)
    assert _texts(store.messages.read_resume_conversations(SessionId(child)).display) == ["something else"]


def test_the_timeline_previews_an_image_turns_ask_as_typed(store: Any):
    """Context added to an image turn after the ask stays out of its preview (main 5cc2d6a24a)."""
    owner = local(store)
    store.messages.append(SessionId(owner), NewMessage(
        "user", [{"type": "text", "text": "what is this?"}, {"type": "text", "text": "[recalled memory]"}],
        display_metadata={"typed_ask": "what is this?"}))
    assert [e.preview for e in store.messages.read_session_timeline(SessionId(owner)).entries] == ["what is this?"]
