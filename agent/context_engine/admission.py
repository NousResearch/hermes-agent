"""Trusted per-admission source metadata: the versioned, immutable record of what the
host's admission authority proved about ONE admitted turn.

The admission ledger row is the only authority for identity: ``admission_id`` and ``ordinal`` are
the store-minted durable UID/ordinal of the claimed row, bound to the actual session/turn for that
execution only. The ``source_mode`` tri-state comes only from committed admission provenance
(the gateway's ``surface_v1`` / ``native_text_v1`` sections) — never from message text, env,
profile, GUI surface labels, generated ``task_id``/``turn_id``, or an absent/legacy ``false``
boolean. Unproven is ``unknown`` (and an unadmitted turn carries no record at all): consumers
treat both as legacy inline — no job — and nothing here is ever inferred or reconstructed.

Identity separation: ``profile_id``/``session_id``/``host_scope`` describe WHERE the turn ran and
are never read as the input mode; ``source_mode`` describes HOW the input was admitted and never
carries identity. The record is deliberately partial: fields the host cannot prove (ACL, forget
revision, cycle, watermark) are absent, not guessed — a complete shared TurnContext is assembled
downstream from this seam plus the consumer's own store authority.
"""

from dataclasses import dataclass, replace
from enum import StrEnum

#: Seam version: consumers branch on ``AdmissionSource.version``; an older reader ignores the field.
ADMISSION_SOURCE_VERSION = 1


class SourceMode(StrEnum):
    """How ONE admitted turn's input reached the host, from trusted admission metadata only.

    ``explicit_text``: the admission committed the input as text (the native codec's validated
    TEXT/COMMAND admission). ``voice``: the admission committed a spoken voice turn
    (``surface_v1.voice_turn`` / the native envelope's ``message_type='voice'``). ``unknown``:
    no trusted marker proved either — the legacy inline state; an absent or ``false`` boolean is
    NOT proof of text."""

    EXPLICIT_TEXT = "explicit_text"
    VOICE = "voice"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class AdmissionSource:
    """One admitted turn's authoritative metadata, as the host proved it at the admission boundary.

    Every field is a proven host fact or ``None``/``UNKNOWN`` for unproven; no field is derived
    from another, from generated ids, or from conversation content. ``model``/``provider``/
    ``api_mode`` stay ``None`` on the boundary capture and are filled with the turn's actual
    route identity at finalization (``with_route_identity``) — a route change therefore shows up
    as a different delivered record, which is what invalidates a downstream package."""

    source_mode: SourceMode = SourceMode.UNKNOWN
    admission_id: str | None = None
    ordinal: int | None = None
    principal_id: str | None = None
    session_id: str | None = None
    profile_id: str | None = None
    host_scope: str | None = None
    model: str | None = None
    provider: str | None = None
    api_mode: str | None = None
    version: int = ADMISSION_SOURCE_VERSION


def with_route_identity(capture: AdmissionSource | None, agent: object) -> AdmissionSource | None:
    """The record delivered to the engine: the boundary capture plus the turn's actual route
    identity, read from the agent at finalization — authoritative for the turn that just ran (a
    voice turn's bound route is still in place; ``end_voice_turn_route`` runs after the
    confirmation). ``None`` stays ``None``: an unadmitted turn carries no metadata, and an
    unresolved route field stays ``None`` rather than being guessed."""
    if capture is None:
        return None

    def _route_field(name: str) -> str | None:
        value = getattr(agent, name, None)
        return value if isinstance(value, str) and value else None

    return replace(capture, model=_route_field("model"), provider=_route_field("provider"),
                   api_mode=_route_field("api_mode"))
