"""Private-reply owner of a native Slack slash invocation, kept out of the adapter facade.

The owner rides on the invocation's own event (its raw slash command dict, which rewrite copies
of the event share) and is bound to a ContextVar for every event the adapter handles and every
turn that starts (its processing hook, also for a follow-up the runner drains in-band, and the
session drain's per-row ``claim_admission_turn``, from the row's admitting event). A turn
without that dict (a goal continuation, carry-over text) explicitly has no owner. So a reply
reaches only the invocation it answers: never one a task inherited from the turn before it, and
never none (a queued or replayed slash). It is process-local, never persisted: a row another
process answers gets ``later_reply_owner``, which knows only who asked, and where.
"""

from __future__ import annotations

import contextlib
import contextvars
import time
from typing import Any, Iterator, Optional

REPLY_OWNER_KEY = "_hermes_reply_owner"
_DM_REPLACE_TTL = 120.0  # seconds a DM reply may still replace the "Running /cmd…" ack

_slash_reply_context: contextvars.ContextVar[Optional[dict[str, Any]]] = contextvars.ContextVar(
    "_slash_reply_context", default=None)


def attach_reply_owner(command: dict[str, Any], user_id: str, channel_id: str, team_id: str) -> None:
    """Mark *command*'s replies private to *user_id*: ``posts`` counts the response_url POSTs of
    the whole invocation, ``ts``/``dm_attempted`` scope a DM reply to its first attempt."""
    command[REPLY_OWNER_KEY] = {
        "response_url": command["response_url"], "user_id": user_id, "channel_id": channel_id,
        "team_id": str(team_id or ""), "posts": 0, "ts": time.monotonic(), "dm_attempted": False}


def later_reply_owner(event: Any, spent_posts: int) -> Optional[dict[str, Any]]:
    """The raw message of a private invocation that an earlier process received: its response_url is gone, so
    every reply takes chat.postEphemeral to the person who asked. None when the row does not name them.

    A result of work the invocation started (``event.internal``) can come hours later, and an ephemeral message
    is not kept for someone who is away: it is ``late`` and takes the person's direct message."""
    source = event.source
    if str(source.chat_id).startswith("D"):
        return {REPLY_OWNER_KEY: None}  # a DM is private on any lane
    if not source.user_id:
        return None
    command: dict[str, Any] = {"response_url": ""}
    attach_reply_owner(command, source.user_id, source.chat_id, source.scope_id or "")
    command[REPLY_OWNER_KEY].update(posts=spent_posts, late=event.internal)
    return command


def answered_privately(text: str) -> bool:
    """A slash command is answered to its sender only; other text after ``/hermes`` is a question for the channel."""
    return text.startswith("/")


def queued_text_is_private(text: str) -> bool:
    """``answered_privately`` for a row an earlier version queued. A command that Hermes turned into a prompt
    (/plan, /learn, a skill) starts with "[". /queue, /steer and /retry left the bare text, exactly as
    ``/hermes <question>`` did: such a row reads as the question, as it did in that version."""
    return answered_privately(text) or text.startswith("[")


def private_channel_asker(chat_id: str) -> Optional[dict[str, Any]]:
    """The bound invocation's owner when *chat_id* is its channel, else None (a DM is private anyway)."""
    ctx = _slash_reply_context.get()
    return ctx if ctx and ctx["channel_id"] == chat_id and not chat_id.startswith("D") else None


def claim_pending_turn(event: Any) -> Any:
    """Give a drained turn with neither a slash command dict nor a message id explicitly no
    owner, so the runner fires its processing hook and the turn stops using the drain task's
    owner. Only a turn carrying the invocation's command dict gets the private lane (its own event,
    and the /queue and /steer turns the runner builds from it with its ``raw_message``); goal
    continuations and carry-over text answer in the channel."""
    if event is not None and not (event.message_id or event.raw_message):
        event.raw_message = {REPLY_OWNER_KEY: None}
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
    return _raw_owner(getattr(event, "raw_message", None))


def _raw_owner(raw: Any) -> Optional[dict[str, Any]]:
    return raw.get(REPLY_OWNER_KEY) if isinstance(raw, dict) else None


def reply_is_private(event: Any) -> bool:
    """True when *event* answers a channel slash invocation through its response_url, a lane only
    this process holds; a DM is private on any lane. Keyed on the owner, not the text: a
    prompt-rewrite command (/plan, /learn) no longer starts with "/" by the time it is ledgered. A row
    the session drain runs is rebuilt from its admission: its owner is in ``_admission_raw``."""
    owner = _owner_of(event) or _raw_owner(getattr(event, "_admission_raw", None))
    return bool(owner) and not str(event.source.chat_id).startswith("D")


def bind_reply_owner(event: Any) -> None:
    """Bind *event*'s owner (or none) for the rest of the current task: a follow-up the runner
    drains in-band is answered by the task that opened the chain, after this event's turn."""
    _slash_reply_context.set(_owner_of(event))


def reply_owner_bound(event: Any) -> contextlib.AbstractContextManager[None]:
    """Bind *event*'s owner (or none) for the duration of its handling."""
    return raw_owner_bound(getattr(event, "raw_message", None))


@contextlib.contextmanager
def raw_owner_bound(raw: Any) -> Iterator[None]:
    """Bind the owner a raw message carries (or none) for the duration of the block: also a row the
    session drain runs, from its admitting event's raw message (None after a restart), since one drain
    task runs the queued commands of several invocations."""
    token = _slash_reply_context.set(_raw_owner(raw))
    try:
        yield
    finally:
        _slash_reply_context.reset(token)


@contextlib.contextmanager
def follow_up_owner_bound(event: Any) -> Iterator[Any]:
    """Claim a follow-up the runner drains in-band (``claim_pending_turn``) and bind its owner (or
    none) while its text is prepared, so a notice that sends reaches its sender; its processing hook
    binds it for the turn, and a chain that ends before (refused) keeps the opener's owner."""
    event = claim_pending_turn(event)
    with reply_owner_bound(event):
        yield event
