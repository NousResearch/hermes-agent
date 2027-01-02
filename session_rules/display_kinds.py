"""Persisted user-row display kinds that mark producer bookkeeping rather than human input.

The gateway, the agent and session rules all read these kinds; they live here because every layer
may import session_rules. Standard library only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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

# The producers of a delivered background result (a process exit, watch match or liveness tick, a
# subagent result, a hook wake, a Kanban wake, a cron run, the session heartbeat), by the first element
# of the admission identity each names (``[producer, ...]``). The identity is durable, so a rebuilt
# admission keeps the declaration with no new descriptor field (which would change the fingerprint of
# a completion retried across an upgrade). Any other generic internal row is a person's words.
NOTICE_PRODUCERS = frozenset({"completion", "watch_match", "watch_disabled", "heartbeat", "async_delegation",
                              "hook_wake", "kanban-wake", "cron"})


def identity_producer(identity: object) -> str | None:
    """The producer an admission identity (a JSON list ``[producer, ...]``) names, or None."""
    if not isinstance(identity, str) or not identity.startswith("["):
        return None
    try:
        parts = json.loads(identity)
    except ValueError:
        return None
    return parts[0] if isinstance(parts, list) and parts and isinstance(parts[0], str) else None


def _is_process_heartbeat_identity(identity: object) -> bool:
    """True for a 3-part process liveness tick ``["heartbeat", process, event_id]``, distinct from
    the 4-part scheduled ``/heartbeat`` wake ``["heartbeat", session_id, created_at, fire_count]``."""
    if not isinstance(identity, str) or not identity.startswith("["):
        return False
    try:
        parts = json.loads(identity)
    except ValueError:
        return False
    return isinstance(parts, list) and len(parts) == 3 and parts[0] == "heartbeat"


def is_process_heartbeat_identities(identities: Sequence[object]) -> bool:
    """True iff *identities* is non-empty and every admission identity belongs to a process heartbeat."""
    return bool(identities) and all(_is_process_heartbeat_identity(identity) for identity in identities)


def is_hidden_notice_row(message: Mapping[str, object]) -> bool:
    """True for a hidden producer wake row (e.g. a background-process heartbeat tick), distinct from
    a human-submitted hidden widget intent (which carries no notice presentation)."""
    if message.get("display_kind") != "hidden":
        return False
    meta = message.get("display_metadata")
    return isinstance(meta, Mapping) and meta.get(PRESENTATION_KEY) == NOTICE_PRESENTATION


def notice_presentation(metadata: dict | None = None) -> dict:
    """*metadata* declaring a producer-delivered notice."""
    return {**(metadata or {}), PRESENTATION_KEY: NOTICE_PRESENTATION}


def declare_user_presentation(display_kind: object, metadata: object) -> object:
    """A prompt row's metadata with its presentation declared: a row no producer typed is a person's
    words. A producer's own declaration, or a producer kind, is left as it is."""
    if display_kind or (metadata is not None and not isinstance(metadata, dict)):
        return metadata
    if (metadata or {}).get(PRESENTATION_KEY) in (NOTICE_PRESENTATION, USER_PRESENTATION):
        return metadata
    return {**(metadata or {}), PRESENTATION_KEY: USER_PRESENTATION}
