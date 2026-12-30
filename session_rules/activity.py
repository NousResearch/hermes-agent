"""The session activity rules: the description budget and provenance vocabulary the store stamps, and when a session counts as active.

Standard library only.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional


ACTIVITY_DESCRIPTION_MAX = 120
ACTIVE_WINDOW_S = 300


def session_is_active(ended_at: object, last_active: object, now: float) -> bool:
    """An open session seen within the last ``ACTIVE_WINDOW_S`` seconds. A running turn heartbeats at least once a
    minute, so a session that is not active runs no turn, whatever clock a killed process left in its row."""
    return (ended_at is None and isinstance(last_active, (int, float)) and not isinstance(last_active, bool)
            and now - last_active < ACTIVE_WINDOW_S)


class ActivityProvenance(str, Enum):
    """Where a durable/in-memory activity stamp came from."""

    UNKNOWN = "unknown"
    # Compression writers: heartbeat, host timeout, cooldown, turn hold.
    AGENT_COMPRESSION = "agent.compression"
    AGENT_COMPRESSION_TIMEOUT = "agent.compression_timeout"
    AGENT_COMPRESSION_COOLDOWN = "agent.compression_cooldown"
    AGENT_COMPRESSION_TURNHOLD = "agent.compression_turnhold"


def bound_activity_description(description: Optional[str]) -> str:
    """Clamp free-form activity text to the shared description budget."""
    text = (description or "").strip()
    return text if len(text) <= ACTIVITY_DESCRIPTION_MAX else text[: ACTIVITY_DESCRIPTION_MAX - 1] + "…"


def normalize_activity_provenance(provenance: Optional[ActivityProvenance | str]) -> ActivityProvenance:
    """Return a known provenance, or ``UNKNOWN`` when unset/unrecognized."""
    if isinstance(provenance, ActivityProvenance):
        return provenance
    try:
        return ActivityProvenance((provenance or "").strip())
    except ValueError:
        return ActivityProvenance.UNKNOWN
