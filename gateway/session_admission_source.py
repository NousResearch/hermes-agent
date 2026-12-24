"""Trusted per-admission source metadata capture: the durable admission identity and the
committed provenance of ONE admitted turn, bound for that admission's own execution only.

The claimed ledger row is the sole authority and must belong to the executing session:
``admission_id`` is the store-minted durable UID, the raw ``seq`` is global provenance only (never
a session-local ordinal), and the ``source_mode`` tri-state is read ONLY from the committed payload sections
(``surface_v1.voice_turn``, ``native_text_v1.message_type``). Nothing is inferred from message
text, env, profile, GUI surface labels, generated task/turn ids, or an absent/legacy ``false``
boolean: unproven is ``unknown``, and consumers treat that (or no capture at all — an unadmitted
in-process execution) as legacy inline, no job. The capture is built at the execution boundary,
before the turn's one-turn markers (``_voice_turn_pending``) are armed or consumed and before any
automatic memory callback of the turn.
"""

from contextlib import contextmanager
from contextvars import ContextVar

from agent.context_engine.admission import AdmissionSource, SourceMode

_admission_source: ContextVar[AdmissionSource | None] = ContextVar('admission_source', default=None)


@contextmanager
def admission_source_scope(capture: AdmissionSource | None):
    """Bind *capture* as the trusted metadata of the admission executing inside this scope."""
    token = _admission_source.set(capture)
    try:
        yield
    finally:
        _admission_source.reset(token)


def current_admission_source() -> AdmissionSource | None:
    """The capture of the admission whose execution is bound here; ``None`` when no admission
    proved one (every unadmitted execution reads ``None`` — the legacy state)."""
    return _admission_source.get()


def bound_admission_source(agent) -> AdmissionSource | None:
    """The capture the CURRENT execution may deliver, or ``None`` (fail closed).

    The active admission scope witness — the immutable binding ``admission_source_scope`` made
    for this execution — is the only authority a final event or a policy read may act on; the
    agent's projected ``_admission_source`` attribute is a per-turn convenience copy, never
    proof. A projection is honoured only while an admission scope is ACTIVE and the projection
    is the very record the scope bound. An absent scope (an unbound finalization, a reused
    agent after its admission scope exited), a stale projection, a mismatched projection or no
    projection at all all deny — even if an old attribute remains on the agent. This is the
    policy-safe access path: a pure mode helper over an arbitrary record is not proof of the
    current admission."""
    scoped = _admission_source.get()
    if scoped is None:
        return None
    projected = getattr(agent, "_admission_source", None)
    if projected is None or projected != scoped:
        return None
    return scoped


def capture_admission_source(authority, ref, row) -> AdmissionSource | None:
    """The capture of claimed *row*, built at the boundary of its execution — or ``None`` when the
    row does not belong to this execution (fail closed).

    The claimed row must be THIS execution's: ``target_session_id`` must equal ``ref.session_id``
    and both must be proven. A missing or mismatched session identity denies the capture entirely
    (``None`` -> legacy inline, no job): a row from another session proves nothing for this one,
    and its mode/host scope must never be read off the ref instead.

    Identity fields are the ledger's own (store-minted ``admission_id``, authenticated
    ``principal_id``, target session). ``profile_id``/``host_scope`` are the execution's actual
    host profile and source platform — distinct from the mode and never read as it. The mode comes
    only from committed provenance (module docstring).

    The row's raw ``seq`` is the ledger's GLOBAL autoincrement — interleaved across sessions,
    never contiguous within one — so it is carried only as ``ledger_seq`` provenance and never as
    the session-local ``ordinal``: no authority here proves a contiguous session-local +1, so
    ``ordinal`` stays ``None`` and no downstream prepare/attach may run on the raw sequence."""
    session_id = _text(row.get('target_session_id'))
    ref_session_id = _text(getattr(ref, 'session_id', None))
    if session_id is None or ref_session_id is None or session_id != ref_session_id:
        return None
    payload = row.get('payload') or {}
    return AdmissionSource(
        source_mode=_source_mode(payload),
        admission_id=_text(row.get('admission_id')),
        ordinal=None,  # no session-local ordinal authority exists; the raw seq is not one
        ledger_seq=row.get('seq') if type(row.get('seq')) is int else None,
        principal_id=_text(row.get('principal_id')),
        session_id=session_id,
        profile_id=_text(getattr(authority, 'profile_id', None)),
        host_scope=_host_scope(authority, ref),
    )


def worker_admission_source(frame, surface) -> AdmissionSource:
    """The managed child's capture of the admitted turn it executes: only what the owner's
    bootstrap frame proves. The closed ``turn_v1`` protocol projects no ledger ordinal, seq or
    principal, so those stay ``None`` — the frame IS the authority projection here, and an
    unprojected field is unproven, never guessed. The frame carries no native envelope, so a
    voice mode survives only when the committed surface marked it.

    The record is a PARTIAL identity (no ordinal/principal/host_scope): its proved raw facts are
    preserved, but ``identity_proven`` is ``False`` and ``effective_source_mode`` fails closed to
    ``UNKNOWN`` — a partial identity authorizes no new policy and no actual job. Managed native
    voice coverage needs the owner's projection; the wire protocol is not expanded to fake it."""
    scope = frame.get('scope') or {}
    execution_id = scope.get('execution_id')
    admission_id = (execution_id.removeprefix('admission-worker:')
                    if isinstance(execution_id, str) and execution_id.startswith('admission-worker:')
                    else None)
    return AdmissionSource(
        source_mode=SourceMode.VOICE if _committed_voice(surface) else SourceMode.UNKNOWN,
        admission_id=admission_id,
        session_id=_text(scope.get('session_id')),
        profile_id=_text(scope.get('profile_id')),
    )


def _committed_voice(surface) -> bool:
    return isinstance(surface, dict) and surface.get('voice_turn') is True


def _source_mode(payload) -> SourceMode:
    if _committed_voice(payload.get('surface_v1')):
        return SourceMode.VOICE
    native = payload.get('native_text_v1')
    if not isinstance(native, dict):
        # A viewer/CLI/API submit: the submit vocabulary commits ``voice_turn`` only when true,
        # so its absence (or a legacy ``false`` that is never committed) proves nothing — the
        # mode is unknown, never assumed text.
        return SourceMode.UNKNOWN
    if 'automation' in native or 'local_automation_v1' in payload or 'kanban_card_v1' in payload:
        # A producer's or dispatcher's turn: admitted, but not a person's input — no user mode.
        return SourceMode.UNKNOWN
    kind = native.get('message_type')
    if kind == 'voice':
        return SourceMode.VOICE
    # The owner-only envelope codec omits ``message_type`` exactly for the admissions it
    # validated as TEXT/COMMAND ("replay it as text"); any other committed kind (photo, audio,
    # document, video) is neither text nor voice.
    if kind in (None, 'text', 'command'):
        return SourceMode.EXPLICIT_TEXT
    return SourceMode.UNKNOWN


def _host_scope(authority, ref):
    # Total by construction: the capture is descriptive metadata and must never break the
    # execution it describes — an environment that does not expose the source platform leaves
    # the label unproven (``None``), like every other unproven field.
    sessions = getattr(authority, "sessions", None) or {}
    source = getattr(sessions.get(ref.session_id), "source", None)
    platform = getattr(source, "platform", None)
    value = getattr(platform, "value", platform)
    return value if isinstance(value, str) and value else None


def _text(value):
    return value if isinstance(value, str) and value else None
