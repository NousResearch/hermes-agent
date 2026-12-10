"""Private-reply owner of a native Slack slash invocation, kept out of the adapter facade.

The owner rides on the invocation's own event (its raw slash command dict, which rewrite copies
of the event share) and is bound to a ContextVar for every event the adapter handles and every
turn that starts (its processing hook, also for a follow-up the runner drains in-band). A turn a
command produces with neither that dict nor a message id (the ``/steer`` queue fallback) gets the
owner of the event whose source it reuses when it is drained, but only when its sender is that
invocation's user and it is not literal carry-over text; else none. So a reply reaches only the
invocation it answers: never one a task inherited from the turn before it, and never none (a
queued or replayed slash). It is process-local, never persisted.
"""

from __future__ import annotations

import contextlib
import contextvars
import time
import weakref
from typing import Any, Iterator, Optional

REPLY_OWNER_KEY = "_hermes_reply_owner"
_DM_REPLACE_TTL = 120.0  # seconds a DM reply may still replace the "Running /cmd…" ack

_slash_reply_context: contextvars.ContextVar[Optional[dict[str, Any]]] = contextvars.ContextVar(
    "_slash_reply_context", default=None)
# id(source) -> (weakref to that source, owner): the source object a slash event shares with the
# turns a command derives from it. SessionSource is unhashable, so no WeakKeyDictionary.
_owner_by_source: dict[int, tuple[weakref.ref, dict[str, Any]]] = {}


def attach_reply_owner(
        event: Any, command: dict[str, Any], user_id: str, channel_id: str, team_id: str) -> None:
    """Mark *command*'s replies private to *user_id*: ``posts`` counts the response_url POSTs of
    the whole invocation, ``ts``/``dm_attempted`` scope a DM reply to its first attempt."""
    owner = command[REPLY_OWNER_KEY] = {
        "response_url": command["response_url"], "user_id": user_id, "channel_id": channel_id,
        "team_id": str(team_id or ""), "posts": 0, "ts": time.monotonic(), "dm_attempted": False}
    key = id(event.source)
    _owner_by_source[key] = (
        weakref.ref(event.source, lambda _ref: _owner_by_source.pop(key, None)), owner)


def claim_pending_turn(event: Any) -> Any:
    """Give a drained turn with neither a slash command dict nor a message id its owner (or
    explicitly none), so the runner fires its processing hook and the turn stops using the drain
    task's owner. A shared source alone does not tie a turn to the invocation: the runner reuses
    the opener's source for carry-over text, which is literal and may have another actor."""
    if event is not None and not (event.message_id or event.raw_message):
        entry = _owner_by_source.get(id(event.source))  # dropped when its source is collected
        owner = entry[1] if entry else None
        if owner and not (event.allow_gateway_control and event.sender_id() == owner["user_id"]):
            owner = None
        event.raw_message = {REPLY_OWNER_KEY: owner}
    return event


def slash_reply_owner(chat_id: str, team_id: str = "") -> Optional[dict[str, Any]]:
    """The bound invocation's owner when an egress targets its channel (and its workspace, when
    the egress names one), else None. In a channel it is never consumed: an acknowledgement, a
    retry or a later message must not turn the invocation's final answer public, and once the
    response_url has expired chat.postEphemeral keeps the reply private."""
    ctx = _slash_reply_context.get()
    if not ctx or ctx["channel_id"] != chat_id or (team_id and ctx["team_id"] != str(team_id)):
        return None
    return _first_dm_attempt(ctx) if chat_id.startswith("D") else ctx


def _first_dm_attempt(ctx: dict[str, Any]) -> Optional[dict[str, Any]]:
    """A DM is already private: only the first delivery attempt within ``_DM_REPLACE_TTL`` replaces
    the ack, so a late answer or a retry lands in the conversation history."""
    if ctx["dm_attempted"] or time.monotonic() - ctx["ts"] > _DM_REPLACE_TTL:
        return None
    ctx["dm_attempted"] = True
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
