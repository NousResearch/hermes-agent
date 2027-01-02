"""Persisted user-row display kinds that mark producer bookkeeping rather than human input.

The gateway, the agent and session rules all read these kinds; they live here because every layer
may import session_rules. Standard library only.
"""

from __future__ import annotations

import json

# The persisted user-row kind of a self-injected MessageEvent(internal=True) turn.
INTERNAL_NOTIFICATION_DISPLAY_KIND = "internal_notification"
# Async-result cards the in-process TUI persisted: a producer's internal event naming one (with a
# display_text) persists as that row kind instead of internal_notification.
PRODUCER_NOTICE_DISPLAY_KINDS = frozenset({"process_complete", "async_delegation_complete"})
MACHINERY_DISPLAY_KINDS = frozenset({INTERNAL_NOTIFICATION_DISPLAY_KIND, *PRODUCER_NOTICE_DISPLAY_KINDS})

# How a client paints a user-role row, declared by whoever produced it (``display_metadata``):
# ``notice`` for a background result a producer delivered, ``user`` for words a person wrote.
# Trust is separate: an API caller's turn executes as an internal event yet is the caller's prompt.
# A row stored before this key existed carries none, and clients keep their older rendering for it.
PRESENTATION_KEY = "presentation"
NOTICE_PRESENTATION = "notice"
USER_PRESENTATION = "user"
# ``display_metadata`` key of a row another agent's message became mid-turn (``agent.peer_messages``):
# ``{"id", "sender"}``. The turn goes on around it, so it is neither the turn's prompt nor its notice.
AGENT_MESSAGE_KEY = "agent_message"

# The producers of a delivered background result (a process exit, watch match or liveness tick, a
# subagent result, a hook wake, a Kanban wake, a cron run, the session heartbeat, another chat), by the first element
# of the admission identity each names (``[producer, ...]``). The identity is durable, so a rebuilt
# admission keeps the declaration with no new descriptor field (which would change the fingerprint of
# a completion retried across an upgrade). Any other generic internal row is a person's words.
NOTICE_PRODUCERS = frozenset({"completion", "watch_match", "watch_disabled", "heartbeat", "async_delegation",
                              "hook_wake", "kanban-wake", "cron", "chat-message"})
# The one of them whose row keeps the title it was given: the others' titles are the first line of their text.
CHAT_MESSAGE_PRODUCER = "chat-message"


def identity_producer(identity: object) -> str | None:
    """The producer an admission identity (a JSON list ``[producer, ...]``) names, or None."""
    if not isinstance(identity, str) or not identity.startswith("["):
        return None
    try:
        parts = json.loads(identity)
    except ValueError:
        return None
    return parts[0] if isinstance(parts, list) and parts and isinstance(parts[0], str) else None


def notice_presentation(metadata: dict | None = None) -> dict:
    """*metadata* declaring a producer-delivered notice."""
    return {**(metadata or {}), PRESENTATION_KEY: NOTICE_PRESENTATION}


def is_agent_message(message: object) -> bool:
    """Whether a stored row is another agent's mid-turn message."""
    metadata = message.get("display_metadata") if isinstance(message, dict) else None
    return isinstance(metadata, dict) and AGENT_MESSAGE_KEY in metadata


def declare_user_presentation(display_kind: object, metadata: object) -> object:
    """A prompt row's metadata with its presentation declared: a row no producer typed is a person's
    words. A producer's own declaration, or a producer kind, is left as it is."""
    if display_kind or (metadata is not None and not isinstance(metadata, dict)):
        return metadata
    if (metadata or {}).get(PRESENTATION_KEY) in (NOTICE_PRESENTATION, USER_PRESENTATION):
        return metadata
    return {**(metadata or {}), PRESENTATION_KEY: USER_PRESENTATION}
