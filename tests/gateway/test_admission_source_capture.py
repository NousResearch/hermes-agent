"""Trusted per-admission source capture: the tri-state ``source_mode`` and the durable
admission identity come ONLY from what the admission authority committed — never from message
text, env, profile, GUI labels, generated ids, or an absent/legacy ``false`` boolean.

Behaviour contracts: native-envelope and committed-surface provenance map to the tri-state;
unproven is ``unknown`` (legacy inline, no job); the ledger row's store-minted UID/ordinal are
carried as proven; the execution scope binds the capture for that admission only; the managed
worker child binds only the facts its owner frame projects; the per-turn agent projection is
unconditional, so a reused agent never replays an earlier admission's record.
"""

from types import SimpleNamespace

from agent.context_engine import AdmissionSource, SourceMode
from gateway.session_admission_source import (
    admission_source_scope,
    capture_admission_source,
    current_admission_source,
    worker_admission_source,
)
from gateway.session_surface import arm_surface_turn


def _authority(profile_id="/profiles/owner", platform="local"):
    source = SimpleNamespace(platform=SimpleNamespace(value=platform))
    return SimpleNamespace(profile_id=profile_id, sessions={"sess-1": SimpleNamespace(source=source)})


def _ref(session_id="sess-1"):
    return SimpleNamespace(session_id=session_id)


def _row(payload, *, admission_id="adm-1", seq=7, principal_id="owner", session_id="sess-1"):
    return {
        "admission_id": admission_id, "seq": seq, "request_id": "req-1",
        "principal_id": principal_id, "target_session_id": session_id, "payload": payload,
    }


def _capture(payload, **row_kwargs):
    return capture_admission_source(_authority(), _ref(), _row(payload, **row_kwargs))


# ── tri-state source_mode: committed provenance only ──────────────────────────


def test_native_text_admission_is_explicit_text():
    # The owner-only envelope codec omits ``message_type`` exactly for admissions it validated
    # as TEXT/COMMAND — the durable row itself records the admitted kind.
    assert _capture({"text": "hello", "native_text_v1": {"timestamp": "t"}}).source_mode is SourceMode.EXPLICIT_TEXT


def test_native_voice_admission_is_voice():
    row = _capture({"text": "spoken words", "native_text_v1": {"message_type": "voice"}})
    assert row.source_mode is SourceMode.VOICE


def test_native_command_admission_is_explicit_text():
    # A COMMAND that passed admission is path text; the codec replays it as text.
    assert _capture({"native_text_v1": {"message_type": "command"}}).source_mode is SourceMode.EXPLICIT_TEXT


def test_native_other_kinds_are_unknown():
    for kind in ("photo", "audio", "document", "video"):
        row = _capture({"native_text_v1": {"message_type": kind}})
        assert row.source_mode is SourceMode.UNKNOWN, kind


def test_producer_and_dispatcher_turns_are_unknown():
    # Admitted rows that are not a person's input claim no user mode.
    assert _capture({"native_text_v1": {"automation": {"heartbeat": "s"}}}).source_mode is SourceMode.UNKNOWN
    assert _capture({"local_automation_v1": {}, "text": "t"}).source_mode is SourceMode.UNKNOWN
    assert _capture({"kanban_card_v1": {}, "text": "t"}).source_mode is SourceMode.UNKNOWN


def test_committed_voice_turn_is_voice():
    row = _capture({"text": "t", "surface_v1": {"surface": "desktop", "voice_turn": True}})
    assert row.source_mode is SourceMode.VOICE


def test_absent_or_legacy_false_voice_boolean_is_unknown_never_text():
    # The submit vocabulary commits ``voice_turn`` only when true: absence or a legacy ``false``
    # proves nothing — unknown, never assumed explicit text.
    assert _capture({"text": "t"}).source_mode is SourceMode.UNKNOWN
    assert _capture({"text": "t", "surface_v1": {"surface": "desktop"}}).source_mode is SourceMode.UNKNOWN
    assert _capture({"text": "t", "surface_v1": {"voice_turn": False}}).source_mode is SourceMode.UNKNOWN


def test_live_voice_delegation_surface_is_not_voice_mode():
    # The host's own classification: a GPT-Live delegation is not a voice turn in this sense
    # (agent/voice_turn_route.py) — and a delegation is not proven explicit user text either.
    row = _capture({"text": "t", "surface_v1": {"surface": "voice-live"}})
    assert row.source_mode is SourceMode.UNKNOWN


def test_mode_is_never_inferred_from_text_env_or_profile():
    # Voice-shaped words in the text, a voice-named profile and a voice-named platform label
    # change nothing: only the committed sections decide the mode.
    row = _capture({"text": "please say this by voice", "surface_v1": {"surface": "voice-live"}},
                   )
    authority = SimpleNamespace(profile_id="voice", sessions={"sess-1": SimpleNamespace(
        source=SimpleNamespace(platform=SimpleNamespace(value="voice")))})
    row2 = capture_admission_source(authority, _ref(), _row({"text": "voice mode please"}))
    assert row.source_mode is SourceMode.UNKNOWN
    assert row2.source_mode is SourceMode.UNKNOWN
    assert row2.profile_id == "voice"  # identity is carried, never read as mode


# ── durable identity: the ledger row is the authority ─────────────────────────


def test_identity_fields_are_the_proven_ledger_facts():
    row = _capture({"text": "t"}, admission_id="adm-9", seq=42, principal_id="principal-9",
                   session_id="sess-9")
    assert (row.admission_id, row.ordinal) == ("adm-9", 42)
    assert (row.principal_id, row.session_id) == ("principal-9", "sess-9")
    assert row.profile_id == "/profiles/owner"
    assert row.host_scope == "local"
    assert row.version == 1


def test_missing_or_non_integer_ordinal_stays_unproven():
    row = capture_admission_source(_authority(), _ref(),
                                   {"admission_id": "adm-1", "seq": "not-an-int",
                                    "payload": {"text": "t"}})
    assert row.ordinal is None
    assert row.admission_id == "adm-1"


def test_same_row_retry_binds_the_same_uid_and_next_admission_is_distinct():
    row = _row({"text": "t"}, admission_id="adm-1", seq=7)
    first = capture_admission_source(_authority(), _ref(), row)
    retry = capture_admission_source(_authority(), _ref(), row)  # a retry re-runs the SAME row
    assert retry == first  # immutable value equality: same durable UID/ordinal
    nxt = capture_admission_source(_authority(), _ref(), _row({"text": "t"}, admission_id="adm-2", seq=8))
    assert (nxt.admission_id, nxt.ordinal) != (first.admission_id, first.ordinal)


def test_distinct_sessions_and_principals_stay_distinct():
    a = capture_admission_source(_authority(), _ref(), _row({"text": "t"}, session_id="s1", principal_id="p1"))
    b = capture_admission_source(_authority(), _ref(), _row({"text": "t"}, session_id="s2", principal_id="p2"))
    assert (a.session_id, a.principal_id) != (b.session_id, b.principal_id)


# ── execution scope binding ───────────────────────────────────────────────────


def test_unbound_execution_reads_none():
    assert current_admission_source() is None


def test_scope_binds_the_capture_for_its_own_execution_only():
    capture = _capture({"native_text_v1": {"message_type": "voice"}})
    with admission_source_scope(capture):
        assert current_admission_source() is capture
        with admission_source_scope(None):  # a nested unadmitted execution sees nothing
            assert current_admission_source() is None
        assert current_admission_source() is capture
    assert current_admission_source() is None


# ── managed worker child: only the frame's proven facts ──────────────────────


def test_worker_capture_binds_only_proven_frame_facts():
    frame = {"scope": {"execution_id": "admission-worker:adm-5", "session_id": "phys-1",
                       "profile_id": "/profiles/owner"}, "home": "/profiles/owner"}
    row = worker_admission_source(frame, {"voice_turn": True})
    assert row.admission_id == "adm-5"
    assert row.source_mode is SourceMode.VOICE
    assert (row.session_id, row.profile_id) == ("phys-1", "/profiles/owner")
    # The closed turn_v1 protocol projects no ordinal or principal: unproven stays None.
    assert row.ordinal is None and row.principal_id is None


def test_worker_capture_without_a_proven_admission_id_or_voice_marker():
    frame = {"scope": {"execution_id": "other-worker:x", "session_id": "phys-1", "profile_id": "/p"}}
    row = worker_admission_source(frame, None)
    assert row.admission_id is None
    assert row.source_mode is SourceMode.UNKNOWN


# ── per-turn agent projection: no cross-turn leak ────────────────────────────


def test_arm_projects_the_bound_capture_unconditionally():
    agent = SimpleNamespace(platform="cli")
    capture = _capture({"text": "t", "surface_v1": {"voice_turn": True}})
    with admission_source_scope(capture):
        arm_surface_turn(agent, voice_turn=True)
        assert agent._admission_source is capture
        assert agent._voice_turn_pending is True
    # The next turn on a reused agent: no admission bound -> the stale record is overwritten
    # with None, never replayed.
    arm_surface_turn(agent, voice_turn=False)
    assert agent._admission_source is None
    assert agent._voice_turn_pending is False


def test_arm_projects_none_for_an_unadmitted_execution():
    agent = SimpleNamespace(platform="cli")
    arm_surface_turn(agent)
    assert agent._admission_source is None


def test_delivered_record_is_immutable_and_versioned():
    record = _capture({"native_text_v1": {}})
    assert isinstance(record, AdmissionSource)
    try:
        record.source_mode = SourceMode.VOICE  # type: ignore[misc]
    except Exception:
        pass
    else:
        raise AssertionError("AdmissionSource must be immutable")
    assert record.version == 1
