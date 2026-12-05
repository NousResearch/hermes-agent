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
    Each store operation already has bounded write patience; allow only two further attempts.
    """
    for attempt in range(3):
        try:
            return read()
        except StoreContention:
            if attempt == 2:
                raise
            time.sleep(0.25 * (attempt + 1))
    raise AssertionError("unreachable")


def read_history(persistence, target: str, *, omit_messages: bool) -> tuple[list, list]:
    """Retire abandoned queue rows and restore the model/display projections as one retryable read."""
    def read():
        persistence.sessions.retire_undrained_queue_rows(target)
        if omit_messages:
            history = persistence.messages.read_conversation(
                target, ConversationRequest(repair_alternation=True, include_row_ids=True))
            return [m.as_openai_message() for m in history], []
        history = persistence.messages.read_resume_conversations(target)
        return [m.as_openai_message() for m in history.model], [m.as_openai_message() for m in history.display]
    return read_with_retry(read)
