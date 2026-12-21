"""Persisted user-row display kinds that mark producer bookkeeping rather than human input.

The gateway, the agent and session rules all read these kinds; they live here because every layer
may import session_rules. Standard library only.
"""

from __future__ import annotations

# The persisted user-row kind of a self-injected MessageEvent(internal=True) turn.
INTERNAL_NOTIFICATION_DISPLAY_KIND = "internal_notification"
# Async-result cards the in-process TUI persisted: a producer's internal event naming one (with a
# display_text) persists as that row kind instead of internal_notification.
PRODUCER_NOTICE_DISPLAY_KINDS = frozenset({"process_complete", "async_delegation_complete"})
MACHINERY_DISPLAY_KINDS = frozenset({INTERNAL_NOTIFICATION_DISPLAY_KIND, *PRODUCER_NOTICE_DISPLAY_KINDS})
