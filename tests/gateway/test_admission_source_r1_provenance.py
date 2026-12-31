"""Provenance controls: the raw
global ledger ``seq`` is provenance, never a session-local ordinal; a capture DENIES a row that
does not belong to the executing session (no mode/host_scope read off the ref instead); and a
managed child's partial record keeps its proved raw facts but fails closed for policy.

Synthetic rows only — no real ledger, no user data, no provider.
"""

from types import SimpleNamespace

from agent.context_engine import SourceMode, effective_source_mode
from gateway.session_admission_source import capture_admission_source, worker_admission_source


def _authority(profile_id="/profiles/owner", platform="local"):
    source = SimpleNamespace(platform=SimpleNamespace(value=platform))
    return SimpleNamespace(profile_id=profile_id, sessions={
        "sess-1": SimpleNamespace(source=source),
        "sess-2": SimpleNamespace(source=source),
    })


def _ref(session_id):
    return SimpleNamespace(session_id=session_id)


def _row(seq, *, session_id="sess-1", admission_id=None, voice=True):
    payload = {"text": "t"}
    if voice:
        payload["native_text_v1"] = {"message_type": "voice"}
    return {"admission_id": admission_id or f"adm-{seq}", "seq": seq,
            "principal_id": "owner", "target_session_id": session_id, "payload": payload}


# ── Provenance: raw global ledger seq is not a session-local ordinal ──────────


def test_interleaved_rows_keep_raw_seq_as_provenance_never_ordinal():
    # Synthetic: A(seq10), B(seq11), A(seq12). The ledger seq is a GLOBAL
    # autoincrement — interleaved, never contiguous within a session — so A's next admission is
    # NOT +1 and no local counter may be manufactured from it.
    a1 = capture_admission_source(_authority(), _ref("sess-1"), _row(10, admission_id="adm-a1"))
    b = capture_admission_source(_authority(), _ref("sess-2"),
                                 _row(11, session_id="sess-2", admission_id="adm-b"))
    a2 = capture_admission_source(_authority(), _ref("sess-1"), _row(12, admission_id="adm-a2"))
    for cap, seq in ((a1, 10), (b, 11), (a2, 12)):
        assert cap is not None
        assert cap.ledger_seq == seq  # raw provenance preserved
        assert cap.ordinal is None    # no session-local authority -> unknown, never guessed


def test_ordinal_stays_unknown_even_when_seq_looks_contiguous():
    # Two consecutive seqs for one session still prove nothing session-local: other sessions
    # interleave invisibly between them in the global counter. ordinal None = no
    # prepare/attach on the raw sequence.
    first = capture_admission_source(_authority(), _ref("sess-1"), _row(5, admission_id="adm-1"))
    second = capture_admission_source(_authority(), _ref("sess-1"), _row(6, admission_id="adm-2"))
    assert (first.ordinal, second.ordinal) == (None, None)
    assert (first.ledger_seq, second.ledger_seq) == (5, 6)


# ── Fail closed on ref/session mismatch ──────────────────────────────────────


def test_row_from_another_session_is_denied():
    # Synthetic: capture of row session2 against execution ref session1 must NOT
    # return mode voice + host_scope from the ref. The row belongs to another session: the
    # capture denies entirely (None -> legacy inline, no job).
    assert capture_admission_source(_authority(), _ref("sess-1"), _row(9, session_id="sess-2")) is None


def test_row_or_ref_without_session_identity_is_denied():
    row = _row(9)
    del row["target_session_id"]
    assert capture_admission_source(_authority(), _ref("sess-1"), row) is None
    assert capture_admission_source(_authority(), SimpleNamespace(session_id=None), _row(9)) is None


def test_matching_session_keeps_the_confirmed_native_identity():
    # Ordinary positive control: the row's session matches the execution ref, so the genuine
    # committed voice identity is captured complete and is policy-safe.
    cap = capture_admission_source(_authority(), _ref("sess-1"), _row(9))
    assert cap is not None
    assert cap.source_mode is SourceMode.VOICE
    assert (cap.admission_id, cap.principal_id, cap.session_id) == ("adm-9", "owner", "sess-1")
    assert (cap.profile_id, cap.host_scope) == ("/profiles/owner", "local")
    assert cap.identity_proven is True
    assert effective_source_mode(cap) is SourceMode.VOICE


# ── Managed child partial record is policy fail-closed ────────────────────────


def test_managed_partial_record_keeps_raw_facts_but_fails_closed_for_policy():
    frame = {"scope": {"execution_id": "admission-worker:adm-5", "session_id": "phys-1",
                       "profile_id": "/profiles/owner"}, "home": "/profiles/owner"}
    row = worker_admission_source(frame, {"voice_turn": True})
    # Proved raw facts are preserved: the committed surface marked voice.
    assert row.source_mode is SourceMode.VOICE
    assert (row.admission_id, row.session_id, row.profile_id) == ("adm-5", "phys-1", "/profiles/owner")
    # Missing ordinal/principal/host_scope: incomplete identity authorizes no policy, no job.
    assert row.identity_proven is False
    assert effective_source_mode(row) is SourceMode.UNKNOWN


def test_native_record_without_host_scope_is_also_policy_fail_closed():
    # The proved voice mode is preserved, but an environment that exposes no source platform
    # leaves the identity incomplete -> policy fail-closed (unknown/legacy), never a job.
    authority = SimpleNamespace(profile_id="/profiles/owner", sessions={})
    cap = capture_admission_source(authority, _ref("sess-1"), _row(3))
    assert cap is not None and cap.source_mode is SourceMode.VOICE
    assert cap.host_scope is None and cap.identity_proven is False
    assert effective_source_mode(cap) is SourceMode.UNKNOWN