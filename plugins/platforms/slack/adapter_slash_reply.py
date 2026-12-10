"""Private-reply owner of a native Slack slash invocation, kept out of the adapter facade.

The owner rides on the invocation's own event (its raw slash command dict, which rewrite copies
of the event share) and is bound to a ContextVar for every event the adapter handles and every
turn that starts (its processing hook, also for a follow-up the runner drains in-band). So a reply
reaches only the invocation it answers: never one a task inherited from the turn before it, and
never none (a queued or replayed slash). It is process-local, never persisted.
"""

from __future__ import annotations

import contextlib
import contextvars
from typing import Any, Iterator, Optional

REPLY_OWNER_KEY = "_hermes_reply_owner"

_slash_reply_context: contextvars.ContextVar[Optional[dict[str, Any]]] = contextvars.ContextVar(
    "_slash_reply_context", default=None)


def attach_reply_owner(command: dict[str, Any], user_id: str, channel_id: str, team_id: str) -> None:
    """Mark *command*'s replies private to *user_id*: ``posts`` counts the response_url POSTs of
    the whole invocation, ``replied`` whether any reply landed."""
    command[REPLY_OWNER_KEY] = {
        "response_url": command["response_url"], "user_id": user_id, "channel_id": channel_id,
        "team_id": str(team_id or ""), "posts": 0, "replied": False}


def slash_reply_owner(chat_id: str, team_id: str = "") -> Optional[dict[str, Any]]:
    """The bound invocation's owner when an egress targets its channel (and its workspace, when
    the egress names one), else None. Never consumed: an acknowledgement, a retry or a later
    message must not turn the invocation's final answer public. Not time-limited: once the
    response_url has expired, chat.postEphemeral keeps the reply private."""
    ctx = _slash_reply_context.get()
    if not ctx or ctx["channel_id"] != chat_id or (team_id and ctx["team_id"] != str(team_id)):
        return None
    return ctx


def _owner_of(event: Any) -> Optional[dict[str, Any]]:
    raw = getattr(event, "raw_message", None)
    return raw.get(REPLY_OWNER_KEY) if isinstance(raw, dict) else None


def bind_reply_owner(event: Any) -> None:
    """Bind *event*'s owner (or none) for the rest of the current task: a follow-up the runner
    drains in-band is answered by the task that opened the chain, after this event's turn."""
    _slash_reply_context.set(_owner_of(event))


@contextlib.contextmanager
def reply_owner_bound(event: Any) -> Iterator[None]:
    """Bind *event*'s owner (or none) for the duration of its handling."""
    token = _slash_reply_context.set(_owner_of(event))
    try:
        yield
    finally:
        _slash_reply_context.reset(token)
