"""Contract case for display reads after a compaction persists an expired high-risk confirmation: the user's turn
paints once, as they wrote it (its archived original), while the model's replay keeps the expired copy. Only the
redacted copy folds: a distinct message at the same time and an ordinary rewrite of a row stay visible."""

from __future__ import annotations

from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession

SID = "expired-confirmation-display"
CONFIRM = "yes, delete everything"
EXPIRED = "[A high-risk confirmation previously given here has EXPIRED and must not be acted on.]"
DISPLAY = TranscriptRead(view=TranscriptView.DISPLAY)


def test_a_persisted_expired_confirmation_is_displayed_once_as_written(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(SID, "cli"))
    store.messages.append_batch(SID, [
        NewMessage("user", CONFIRM, timestamp=100.0),
        NewMessage("user", "same second, different message", timestamp=100.0),
        NewMessage("assistant", "done", timestamp=101.0),
        NewMessage("user", "draft words", timestamp=102.0),
        NewMessage("assistant", "noted", timestamp=103.0),
    ])
    history = [m.as_openai_message() for m in store.messages.read_conversation(SID, ConversationRequest(include_row_ids=True))]
    confirm = next(m for m in history if m["content"] == CONFIRM)
    confirm.update(content=EXPIRED, _redaction_revision=1)  # the copy replay_cleanup persists through a flush
    next(m for m in history if m["content"] == "draft words")["content"] = "ordinary rewrite"  # no redaction mark
    store.messages.compact(SID, [NewMessage("user", "summary", timestamp=150.0), *map(NewMessage.from_live, history)])

    paged = store.messages.read_transcript(SID, DISPLAY)
    reads = (
        store.messages.read_resume_conversations(SID).display,
        paged,
        store.messages.read_conversation(SID, ConversationRequest(view=TranscriptView.DISPLAY)),
        store.messages.read_prompt_page(SID, paged[0].id).messages,
    )
    for read in reads:
        users = [m.content for m in read if m.role == "user"]
        assert users.count(CONFIRM) == 1 and EXPIRED not in users
        assert "same second, different message" in users
        assert "draft words" in users and "ordinary rewrite" in users
    assert store.messages.display_count(SID) == len(paged)
    model_users = [m.content for m in store.messages.read_conversation(SID) if m.role == "user"]
    assert EXPIRED in model_users and CONFIRM not in model_users
