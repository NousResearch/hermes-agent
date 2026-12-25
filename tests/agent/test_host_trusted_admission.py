"""Host adapter supply: the ``trusted_admission`` payload of the producer
contract (``select_context(..., trusted_admission={"source_mode": ..., "turn_id": ...})``),
captured at the turn's admission boundary — after the turn identity is bound and BEFORE
``begin_voice_turn_route`` consumes ``_voice_turn_pending`` — fail closed to ``None`` (no
producer, legacy inline) on absent/unknown/unproven metadata, classified per turn (never a
global cross-turn flag), and cleared when the turn finalizes.

The durable-success half: the actual ``_persist_session`` bool
and the completed/failed/interrupted/vetoed verdicts ride the engine events; only a verified
``saved is True`` on a clean completed lifecycle yields ``eligible=True`` — the host signal a
producer may act on as ``turn_saved=True`` + ``turn_status="completed"``. Anything else
(including unknown/missing ``saved``) is not eligible: no job.

Lifecycle: admission-boundary capture (``_stash_turn_trusted_admission`` inside
``build_turn_context``) -> per-turn supply on the agent -> post-persist engine events
(``observe_turn`` snapshot with the actual saved bool, post-settlement ``TurnFinalized`` with
eligibility + proven admission) -> finalization clears the supply. Synthetic doubles only —
no real provider, no ledger, no network, no user data.
"""

from types import SimpleNamespace
from typing import Any

from agent.context_engine import AdmissionSource, ContextEngine, SourceMode, TurnFinalized, TurnSnapshot
from agent.context_engine.admission import ADMISSION_SOURCE_VERSION, trusted_admission_payload
from agent.context_engine.host import confirm_turn_finalization, observe_turn
from agent.turn_context import _stash_turn_trusted_admission
from gateway.session_admission_source import admission_source_scope
from tests.agent.test_admission_source_seam import _capture, _FinalizeEngine

_SUCCESS_EXIT = "text_response(finish_reason=stop)"

# The exact shape the host producer validates at its admission boundary
# (`_trusted_admission_metadata`: dict + source_mode parsing to EXPLICIT_TEXT/VOICE +
# non-empty str turn_id). The host payload pins this contract on both sides.
_PRODUCER_MODES = {"explicit_text", "voice"}


class _Agent:
    """Bare agent double carrying only the projected admission capture and the voice flag."""

    def __init__(self, projection: AdmissionSource | None = None) -> None:
        self._admission_source = projection
        self._voice_turn_pending = True


def _snapshot(**overrides: Any) -> TurnSnapshot:
    fields: dict[str, Any] = {"saved": True, "completed": True, "turn_exit_reason": _SUCCESS_EXIT}
    fields.update(overrides)
    return TurnSnapshot((), None, **fields)


# ── (a) the payload builder: fail closed on everything but proven metadata ───


def test_proven_voice_capture_yields_the_producer_payload():
    payload = trusted_admission_payload(_capture(source_mode=SourceMode.VOICE), "sess:t1:ab12cd34")
    assert payload == {"source_mode": "voice", "turn_id": "sess:t1:ab12cd34"}
    assert payload["source_mode"] in _PRODUCER_MODES


def test_proven_explicit_text_capture_yields_the_producer_payload():
    payload = trusted_admission_payload(
        _capture(source_mode=SourceMode.EXPLICIT_TEXT), "sess:t1:ab12cd34")
    assert payload == {"source_mode": "explicit_text", "turn_id": "sess:t1:ab12cd34"}


def test_unknown_mode_yields_no_payload():
    assert trusted_admission_payload(_capture(source_mode=SourceMode.UNKNOWN), "t1") is None


def test_absent_capture_yields_no_payload():
    assert trusted_admission_payload(None, "t1") is None


def test_partial_identity_yields_no_payload():
    # A managed child's frame projection: proved raw facts, incomplete identity — no policy.
    partial = AdmissionSource(
        source_mode=SourceMode.VOICE, admission_id="adm-v1",
        session_id="sess-1", profile_id="/profiles/owner",
    )
    assert trusted_admission_payload(partial, "t1") is None


def test_unsupported_version_yields_no_payload():
    stale = _capture(version=ADMISSION_SOURCE_VERSION + 1)
    assert trusted_admission_payload(stale, "t1") is None


def test_missing_or_non_string_turn_id_yields_no_payload():
    capture = _capture(source_mode=SourceMode.VOICE)
    for turn_id in (None, "", 7, ("t1",)):
        assert trusted_admission_payload(capture, turn_id) is None


def test_env_is_not_a_trust_source(monkeypatch):
    # The payload derives only from the bound capture and the turn id;
    # an env marker never manufactures trust for an absent admission.
    monkeypatch.setenv("PRODUCER_SOURCE_MODE", "voice")
    assert trusted_admission_payload(None, "t1") is None
    assert trusted_admission_payload(_capture(source_mode=SourceMode.UNKNOWN), "t1") is None


# ── (b) the admission-boundary capture: per turn, before the voice consumption ─


def test_capture_happens_before_voice_pending_consumption():
    # The boundary capture must not consume or clear the turn's one-turn voice marker:
    # `begin_voice_turn_route` consumes it later, and the capture is already bound by then.
    agent = _Agent(_capture(source_mode=SourceMode.VOICE))
    with admission_source_scope(agent._admission_source):
        _stash_turn_trusted_admission(agent, "sess:t1:aa")
    assert agent._turn_trusted_admission == {"source_mode": "voice", "turn_id": "sess:t1:aa"}
    assert agent._voice_turn_pending is True


def test_absent_admission_stashes_none_legacy_inline():
    agent = _Agent()
    _stash_turn_trusted_admission(agent, "sess:t1:bb")
    assert agent._turn_trusted_admission is None


def test_stale_projection_without_active_scope_is_denied():
    # Execution binding: the projection alone is never proof — an exited scope denies the capture.
    agent = _Agent(_capture(source_mode=SourceMode.VOICE))
    _stash_turn_trusted_admission(agent, "sess:t1:cc")
    assert agent._turn_trusted_admission is None


def test_voice_text_voice_classifies_per_turn_in_one_chat():
    # One chat, three admitted turns — each boundary classifies THIS turn's
    # provenance; the mode never leaks across the turn boundary in either direction.
    agent = _Agent()
    payloads = []
    for mode in (SourceMode.VOICE, SourceMode.EXPLICIT_TEXT, SourceMode.VOICE):
        capture = _capture(source_mode=mode, admission_id=f"adm-{len(payloads) + 1}")
        agent._admission_source = capture
        with admission_source_scope(capture):
            _stash_turn_trusted_admission(agent, f"sess:t{len(payloads) + 1}:xx")
        payloads.append(agent._turn_trusted_admission)
    assert [p["source_mode"] for p in payloads] == ["voice", "explicit_text", "voice"]
    assert [p["turn_id"] for p in payloads] == ["sess:t1:xx", "sess:t2:xx", "sess:t3:xx"]


def test_unknown_turn_between_voice_turns_resets_the_supply():
    agent = _Agent()
    results = []
    for mode in (SourceMode.VOICE, SourceMode.UNKNOWN, SourceMode.VOICE):
        capture = _capture(source_mode=mode)
        agent._admission_source = capture
        with admission_source_scope(capture):
            _stash_turn_trusted_admission(agent, "t")
        results.append(agent._turn_trusted_admission)
    assert results[0] is not None and results[1] is None and results[2] is not None


def test_reused_agent_never_carries_a_previous_admissions_payload():
    # No global cross-turn flag: the next unadmitted execution reassigns None unconditionally.
    agent = _Agent(_capture(source_mode=SourceMode.VOICE))
    with admission_source_scope(agent._admission_source):
        _stash_turn_trusted_admission(agent, "t1")
    assert agent._turn_trusted_admission is not None
    agent._admission_source = None
    _stash_turn_trusted_admission(agent, "t2")
    assert agent._turn_trusted_admission is None


# ── (c) the durable-success signal: only a verified saved bool is job-eligible ─


def test_the_actual_saved_bool_rides_the_engine_snapshot():
    # Propagation: the engine event carries the ACTUAL persist outcome, never a
    # defaulted verdict — False (verified not written) and None (unknown) both stay distinct.
    engine = _FinalizeEngine()
    for saved in (True, False, None):
        observe_turn(engine, [{"role": "user", "content": "x"}], None, turn_id="t", saved=saved,
                     completed=True, turn_exit_reason=_SUCCESS_EXIT)
    assert [s.saved for s in engine.snapshots] == [True, False, None]


def test_only_verified_persist_on_a_clean_completed_turn_is_eligible():
    # Failed, raised (saved=False), unknown (saved=None),
    # interrupted, vetoed, late-stopped, advisory-abnormal-exit and non-completed outcomes
    # are all NOT eligible — a producer reading the finalized event gets no job signal.
    disqualified = [
        _snapshot(saved=False),
        _snapshot(saved=None),
        _snapshot(completed=False),
        _snapshot(failed=True),
        _snapshot(interrupted=True),
        _snapshot(vetoed=True),
        _snapshot(late_user_stop=True),
        _snapshot(turn_exit_reason="empty_response_exhausted"),
        _snapshot(turn_exit_reason=None),
    ]
    for snapshot in disqualified:
        engine = _FinalizeEngine()
        confirm_turn_finalization(engine, turn_id="t", eligible=snapshot.is_durable_success,
                                  settled_user_stop=False)
        assert engine.finalized[-1].eligible is False, snapshot
    assert _snapshot().is_durable_success is True


def test_eligible_turn_delivers_the_proven_admission_metadata():
    capture = _capture(source_mode=SourceMode.VOICE)
    engine = _FinalizeEngine()
    confirm_turn_finalization(engine, turn_id="sess:t1:dd", eligible=True,
                              settled_user_stop=False, admission=capture)
    event = engine.finalized[-1]
    assert (event.turn_id, event.eligible, event.admission) == ("sess:t1:dd", True, capture)


# ── (d) the supply never outlives the turn it was captured for ────────────────


def test_finalize_turn_clears_the_trusted_admission_supply(monkeypatch):
    from tests.agent.test_turn_finalizer_final_response_persistence import FakeAgent

    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    agent = FakeAgent()
    agent._turn_trusted_admission = {"source_mode": "voice", "turn_id": "sess-test:t:aa"}
    messages = [
        {"role": "user", "content": "do it"},
        {"role": "assistant", "content": "Done."},
    ]
    from agent.turn_finalizer import finalize_turn

    finalize_turn(
        agent,
        final_response="Done.",
        api_call_count=1,
        interrupted=False,
        failed=False,
        messages=messages,
        conversation_history=[],
        effective_task_id="task",
        turn_id="turn",
        user_message="do it",
        original_user_message="do it",
        _should_review_memory=False,
        _turn_exit_reason="text_response(finish_reason=stop)",
    )
    assert agent._turn_trusted_admission is None