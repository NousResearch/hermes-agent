"""Lifecycle controls: the effective
policy helper denies an unsupported seam version and invalid type/mode BEFORE finalization (an
unknown version enables no voice/text policy), and the projected capture is cleared on EVERY
exit of the native outer wrapper — early return, exception — so a later unbound or reused
finalization can never re-emit a previous admission's record, while a legitimate scoped turn
stays positive and a retry rebinds the same durable record.

Synthetic agent/engine doubles and a mocked inner loop only (the outer ``TurnFacadeMixin``
wrapper is genuine) — no real ledger, no user data, no provider, no network.
"""

from types import SimpleNamespace

import pytest

from agent.context_engine import SourceMode, effective_source_mode
from agent.context_engine.admission import ADMISSION_SOURCE_VERSION
from agent.turn_facade import TurnFacadeMixin
from agent.turn_facade_lease import TurnLeaseAdmission
from gateway.session_admission_source import admission_source_scope
from gateway.session_surface import arm_surface_turn
from tests.agent.test_admission_source_seam import _FinalizeEngine, _StubAgent, _capture, _run


# ── Issue 1: version denial in the effective policy helper ────────────────────


def test_unsupported_version_denies_effective_mode_before_finalization():
    # Synthetic: a version-999 record with an otherwise complete voice identity
    # must NOT be interpreted as voice by the policy helper — the unsupported version is
    # denied even before any final-event conversion.
    cap = _capture(version=999)
    assert cap.source_mode is SourceMode.VOICE  # the raw evidence stays preserved on the record
    assert cap.identity_proven is True
    assert effective_source_mode(cap) is SourceMode.UNKNOWN


def test_supported_version_with_full_identity_stays_positive():
    cap = _capture()
    assert cap.version == ADMISSION_SOURCE_VERSION
    assert effective_source_mode(cap) is SourceMode.VOICE


def test_non_record_and_invalid_mode_values_are_denied():
    assert effective_source_mode(None) is SourceMode.UNKNOWN
    assert effective_source_mode("voice") is SourceMode.UNKNOWN
    assert effective_source_mode(object()) is SourceMode.UNKNOWN
    # A raw string is not a trusted SourceMode member: denied even with a complete identity.
    assert effective_source_mode(_capture(source_mode="voice")) is SourceMode.UNKNOWN


def test_version_denial_keeps_raw_provenance_diagnostics():
    # The denial is the policy view only: raw provenance (ledger_seq etc.) stays preserved.
    cap = _capture(version=999, ledger_seq=42)
    assert cap.ledger_seq == 42
    assert effective_source_mode(cap) is SourceMode.UNKNOWN


# ── Issue 2: all-exit capture cleanup in the genuine native wrapper ───────────


class _FacadeAgent(TurnFacadeMixin, _StubAgent):
    """The genuine outer ``run_conversation`` wrapper over the synthetic finalize surface."""

    def _conversation_root_id(self):
        return None


@pytest.fixture
def facade_env(monkeypatch):
    """Run the genuine ``TurnFacadeMixin.run_conversation`` with the lease admission, relay
    coordinator and plugin-hook side effects stubbed; the inner loop is supplied per test
    (``_mock_inner_loop``), never the real one."""
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    monkeypatch.setattr(
        "agent.turn_facade_lease.admit_durable_turn_lease",
        lambda *a, **k: TurnLeaseAdmission(conversation_history=[]),
    )
    monkeypatch.setattr("agent.relay_runtime.SESSION_COORDINATOR", SimpleNamespace(
        register_session_initializer=lambda *a, **k: None,  # metrics module registers at import
        acquire_conversation=lambda **k: SimpleNamespace(relay_enabled=False),
        begin_turn=lambda lease, **k: SimpleNamespace(relay_enabled=False),
        finish_logical_calls=lambda *a, **k: None,
        end_turn=lambda *a, **k: None,
        release_conversation=lambda *a, **k: None,
    ))


def _mock_inner_loop(monkeypatch, behavior):
    """Replace ONLY the inner ``conversation_loop.run_conversation`` (early return / exception /
    real finalization); the outer wrapper stays genuine."""
    def fake(agent, user_message, system_message, conversation_history, task_id,
             stream_callback, persist_user_message, **kwargs):
        return behavior(agent)
    monkeypatch.setattr("agent.conversation_loop.run_conversation", fake)


def test_facade_early_return_clears_the_projected_capture(facade_env, monkeypatch):
    # Synthetic: outer wrapper genuine, the inner loop returns early (the
    # preflight-timeout shape) and never reaches the finalizer — the projected A1 must not
    # outlive the turn, and a later unbound finalization emits no record.
    engine = _FinalizeEngine()
    agent = _FacadeAgent(engine)
    with admission_source_scope(_capture(admission_id="adm-A1")):
        arm_surface_turn(agent)
        assert agent._admission_source is not None
        _mock_inner_loop(monkeypatch, lambda a: {
            "final_response": "", "interrupted": True, "completed": False,
        })
        agent.run_conversation("q")
    assert agent._admission_source is None  # all-exit cleanup: the early return leaves nothing
    _run(agent, turn_id="turn-2")  # the later unbound finalization
    assert engine.finalized[0].admission is None


def test_facade_exception_clears_the_projected_capture(facade_env, monkeypatch):
    engine = _FinalizeEngine()
    agent = _FacadeAgent(engine)
    with admission_source_scope(_capture(admission_id="adm-A1")):
        arm_surface_turn(agent)

        def boom(a):
            raise RuntimeError("synthetic mid-loop failure")

        _mock_inner_loop(monkeypatch, boom)
        with pytest.raises(RuntimeError):
            agent.run_conversation("q")
    assert agent._admission_source is None  # the exception exit clears too
    _run(agent, turn_id="turn-2")
    assert engine.finalized[0].admission is None


def test_scoped_normal_turn_through_the_wrapper_stays_positive(facade_env, monkeypatch):
    # A legitimate scoped admission remains positive: the genuine wrapper delivers the bound
    # execution, the real finalizer consumes its own copy and emits the proven record.
    engine = _FinalizeEngine()
    agent = _FacadeAgent(engine)
    with admission_source_scope(_capture(admission_id="adm-1")):
        arm_surface_turn(agent, voice_turn=True)
        _mock_inner_loop(monkeypatch, lambda a: _run(a, turn_id="turn-1"))
        agent.run_conversation("q")
    event = engine.finalized[0]
    assert event.admission is not None
    assert event.admission.admission_id == "adm-1"
    assert event.admission.source_mode is SourceMode.VOICE
    assert agent._admission_source is None


def test_retry_rearms_the_same_durable_record_through_the_wrapper(facade_env, monkeypatch):
    # A retry re-runs the SAME admitted row: when the actual authority rebinds, the same
    # immutable record is delivered again and each finalization consumes its own copy.
    engine = _FinalizeEngine()
    agent = _FacadeAgent(engine)
    capture = _capture(admission_id="adm-1")
    for _ in (1, 2):
        with admission_source_scope(capture):
            arm_surface_turn(agent)
            _mock_inner_loop(monkeypatch, lambda a: _run(a, turn_id="turn-1"))  # same row re-run
            agent.run_conversation("q")
    assert engine.finalized[0] == engine.finalized[1]  # same durable UID, immutable equality
    assert agent._admission_source is None


def test_distinct_successive_turns_keep_their_own_records(facade_env, monkeypatch):
    engine = _FinalizeEngine()
    agent = _FacadeAgent(engine)
    with admission_source_scope(_capture(admission_id="adm-1")):
        arm_surface_turn(agent)
        _mock_inner_loop(monkeypatch, lambda a: _run(a, turn_id="turn-1"))
        agent.run_conversation("q")
    with admission_source_scope(_capture(admission_id="adm-2",
                                        source_mode=SourceMode.EXPLICIT_TEXT)):
        arm_surface_turn(agent)
        _mock_inner_loop(monkeypatch, lambda a: _run(a, turn_id="turn-2"))
        agent.run_conversation("q")
    assert [e.admission.admission_id for e in engine.finalized] == ["adm-1", "adm-2"]
    assert agent._admission_source is None