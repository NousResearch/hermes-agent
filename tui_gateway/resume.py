"""Bounded retry for replay-safe transcript reads during session resume."""

import inspect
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


def _accepts_prefix_flag(read) -> bool:
    try:
        params = inspect.signature(read).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "with_ancestor_prefix" or p.kind is p.VAR_KEYWORD for p in params)


def resume_with_prefix(persistence, target: str) -> tuple[list, list, list]:
    """``(model, display, ancestor_prefix)`` as message dicts for a gateway resume. Opts into the backend's
    one-read prefix (``with_ancestor_prefix``); a backend without the flag, or one that leaves
    ``ancestor_prefix`` None, gets the separate ``ancestor_display_prefix`` read."""
    read = persistence.messages.read_resume_conversations
    resume = read(target, with_ancestor_prefix=True) if _accepts_prefix_flag(read) else read(target)
    prefix = getattr(resume, "ancestor_prefix", None)
    if prefix is None:
        prefix = persistence.lineage.ancestor_display_prefix(target)
    return ([m.as_openai_message() for m in resume.model], [m.as_openai_message() for m in resume.display],
            [m.as_openai_message() for m in prefix])


def read_history(persistence, target: str, *, omit_messages: bool) -> tuple[list, list, list]:
    """Retire abandoned queue rows on ``persistence``, then restore the model/display projections and the ancestor
    display prefix (model-fed history drops a dangling tool-call tail; display keeps it) as one retryable read. The
    restore reads through ``open_long_read``, so a large transcript never queues on the store's writer mutex; it
    sees the retirement, which commits before its reader opens."""
    from persistence_assembly import open_long_read

    def read():
        persistence.sessions.retire_undrained_queue_rows(target)
        with open_long_read(persistence) as reader:
            if omit_messages:
                return child_history(reader, target, repair=True), [], []
            return resume_with_prefix(reader, target)
    return read_with_retry(read)
