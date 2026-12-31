"""Trusted per-admission source metadata: the versioned, immutable record of what the
host's admission authority proved about ONE admitted turn.

The admission ledger row is the only authority for identity: ``admission_id`` is the store-minted
durable UID of the claimed row, bound to the actual session/turn for that execution only. The raw
ledger ``seq`` is a GLOBAL autoincrement — provenance (``ledger_seq``), never a session-local
ordinal: ``ordinal`` is set only when an authority proves the row is this session's next
contiguous admission (+1), which no current authority does, so it stays ``None`` and no prepare/attach
may run on the raw sequence. The ``source_mode`` tri-state comes only from committed admission provenance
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
    #: The PROVEN session-local ordinal: set only when an authority proves the claimed row is
    #: this session's next contiguous admission (+1). The ledger's raw ``seq`` is a global
    #: autoincrement (interleaved across sessions, never contiguous within one), so it never
    #: fills this field; unproven stays ``None`` — no prepare/attach runs on it.
    ordinal: int | None = None
    #: The ledger's raw global ``seq`` for the claimed row — provenance for tracing only,
    #: never a stand-in for ``ordinal`` (see above).
    ledger_seq: int | None = None
    principal_id: str | None = None
    session_id: str | None = None
    profile_id: str | None = None
    host_scope: str | None = None
    model: str | None = None
    provider: str | None = None
    api_mode: str | None = None
    version: int = ADMISSION_SOURCE_VERSION

    @property
    def identity_proven(self) -> bool:
        """``True`` only when every identity field the host must prove is proven (admission UID,
        principal, session, profile, host scope). A partial record — a managed child's frame
        projection, a capture whose environment exposes no platform — preserves its proved raw
        facts but its incomplete identity authorizes no new policy and no actual job."""
        return all((self.admission_id, self.principal_id, self.session_id,
                    self.profile_id, self.host_scope))


def effective_source_mode(capture: AdmissionSource | None) -> SourceMode:
    """The mode a consumer may ACT on: the record's proved ``source_mode`` only when the record
    is a genuine ``AdmissionSource`` at the supported seam version, its mode is a trusted
    ``SourceMode`` member and its full identity is proven; ``UNKNOWN`` otherwise (fail closed).
    An unsupported version enables NO voice/text policy even before finalization — it is denied
    here as well as at the final event. True source evidence stays preserved on the record
    regardless (raw provenance such as ``ledger_seq`` is untouched) — this is the policy-safe
    view: unknown/legacy wherever version, type, mode or identity is invalid, incomplete or
    mismatched."""
    if not isinstance(capture, AdmissionSource):
        return SourceMode.UNKNOWN
    if capture.version != ADMISSION_SOURCE_VERSION:
        return SourceMode.UNKNOWN
    if not isinstance(capture.source_mode, SourceMode):
        return SourceMode.UNKNOWN
    if not capture.identity_proven:
        return SourceMode.UNKNOWN
    return capture.source_mode


def trusted_admission_payload(capture: AdmissionSource | None, turn_id: object) -> dict | None:
    """The host-side half of the producer contract: the ``trusted_admission`` dict the host
    plugin validates at ITS admission boundary (``select_context(..., trusted_admission=...)``), built
    ONLY from the bound admission capture and this turn's stable host turn id.

    Fail closed: only a genuine ``AdmissionSource`` at the supported seam version whose effective
    mode is a proven ``EXPLICIT_TEXT`` or ``VOICE`` (full identity, per ``effective_source_mode``)
    AND a non-empty string ``turn_id`` yield a payload; absent, unknown, partial identity, an
    unsupported version or a missing turn id all yield ``None`` — no producer, legacy inline.
    Trust is never inferred from message text, profile or env."""
    mode = effective_source_mode(capture)
    if mode is SourceMode.UNKNOWN:
        return None
    if not isinstance(turn_id, str) or not turn_id:
        return None
    return {"source_mode": mode.value, "turn_id": turn_id}


def with_route_identity(capture: AdmissionSource | None, agent: object) -> AdmissionSource | None:
    """The record delivered to the engine: the boundary capture plus the turn's actual route
    identity, read from the agent at finalization — authoritative for the turn that just ran (a
    voice turn's bound route is still in place; ``end_voice_turn_route`` runs after the
    confirmation). ``None`` stays ``None``: an unadmitted turn carries no metadata, and an
    unresolved route field stays ``None`` rather than being guessed. A record at an unsupported
    version fails closed to ``None`` (legacy inline, no job) at this final-event read rather than
    being delivered to a reader that cannot interpret it."""
    if capture is None:
        return None
    if capture.version != ADMISSION_SOURCE_VERSION:
        return None

    def _route_field(name: str) -> str | None:
        value = getattr(agent, name, None)
        return value if isinstance(value, str) and value else None

    return replace(capture, model=_route_field("model"), provider=_route_field("provider"),
                   api_mode=_route_field("api_mode"))
