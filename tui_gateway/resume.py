"""Bounded retry for replay-safe transcript reads during session resume."""

import time
from typing import Callable, TypeVar

from persistence import StoreContention
from persistence.conversation.messages import ConversationRequest

_T = TypeVar("_T")


def read_with_retry(read: Callable[[], _T]) -> _T:
    """Retry only store contention, never agent construction or permanent read failures.

    Transcript reads may retire stale queue rows or repair alternation. Both are idempotent,
    so a writer that finishes just after its patience expires must not strand the resume.
    Each store operation already waits out its own write patience (20 s), so one more attempt
    covers a holder that releases just after it; a third would only finish after the clients'
    30 s request timeout.
    """
    try:
        return read()
    except StoreContention:
        time.sleep(0.25)
    return read()


def child_history(persistence, target: str, *, repair: bool) -> list:
    """The child's OWN conversation (no ancestors), row ids included."""
    return [m.as_openai_message() for m in persistence.messages.read_conversation(
        target, ConversationRequest(repair_alternation=repair, include_row_ids=True))]


def read_history(persistence, target: str, *, omit_messages: bool) -> tuple[list, list]:
    """Retire abandoned queue rows and restore the model/display projections as one retryable read."""
    def read():
        persistence.sessions.retire_undrained_queue_rows(target)
        if omit_messages:
            return child_history(persistence, target, repair=True), []
        history = persistence.messages.read_resume_conversations(target)
        return [m.as_openai_message() for m in history.model], [m.as_openai_message() for m in history.display]
    return read_with_retry(read)
