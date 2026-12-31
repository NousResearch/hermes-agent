"""Current-execution binding controls:
the final event and the policy-safe access path read the ACTIVE admission scope witness — the
immutable binding the native authority made for THIS execution — never the raw mutable
projected attribute. Absent, stale, mismatched, unsupported or unproven bindings deny even if
an old projection remains on the agent; cleanup covers every host exit (pre-try refusal, setup
failure, loop early return/exception, cleanup failure); a valid scoped normal completion stays
positive and a retry rebinds only when the authority actually rebinds.

Synthetic agent/engine doubles and a mocked inner loop only (the outer ``TurnFacadeMixin``
wrapper and the finalizer are genuine) — no real ledger, no user data, no provider, no network.
"""

import pytest

from agent.context_engine import SourceMode, effective_source_mode
from agent.context_engine.admission import with_route_identity
from agent.turn_facade_lease import TurnLeaseAdmission
from gateway.session_admission_source import (
    admission_source_scope,
    bound_admission_source,
)
from gateway.session_surface import arm_surface_turn
from tests.agent.test_admission_source_r2_lifecycle import _FacadeAgent, _mock_inner_loop, facade_env
from tests.agent.test_admission_source_seam import _FinalizeEngine, _StubAgent, _capture, _run


# ── (a) proven scoped normal completion stays positive ───────────────────────


def test_proven_scoped_normal_completion_delivers_the_same_immutable_record(
        facade_env, monkeypatch):  # health: allow F811 -- pytest injects the imported facade_env fixture by parameter name
    # The native positive: the genuine wrapper runs inside the ACTIVE admission scope, the
    # finalizer reads the current binding and delivers the very record the authority bound —
    # same immutable metadata after settlement, plus the turn's actual route identity.
    engine = _FinalizeEngine()
    agent = _FacadeAgent(engine)
    capture = _capture(admission_id="adm-1")
    with admission_source_scope(capture):
        arm_surface_turn(agent, voice_turn=True)
        _mock_inner_loop(monkeypatch, lambda a: _run(a, turn_id="turn-1"))
        agent.run_conversation("q")
    event = engine.finalized[0]
    assert event.admission is not None
    for field in ("source_mode", "admission_id", "ordinal", "ledger_seq", "principal_id",
                  "session_id", "profile_id", "host_scope", "version"):
        assert getattr(event.admission, field) == getattr(capture, field), field
    assert event.admission.source_mode is SourceMode.VOICE
    # The route identity is bound from the agent's actual route at finalization.
    assert (event.admission.model, event.admission.provider) == ("stub/model", "stub")
    assert agent._admission_source is None  # consumed: the projection never outlives its turn


# ── (b) every host exit: pre-try refusal, setup failure, cleanup failure ─────


def test_pretry_refusal_clears_the_stale_projection_and_unbound_denies(facade_env, monkeypatch):  # health: allow F811 -- pytest injects the imported facade_env fixture by parameter name
    # Synthetic A1: a genuine TurnFacadeMixin refusal BEFORE the main try (the
    # home-runs-here fence) leaves no stale projection behind, and the later unbound
    # finalization emits nothing.
    engine = _FinalizeEngine()
    agent = _FacadeAgent(engine)
    agent._admission_source = _capture(admission_id="adm-A1")  # stale from an earlier execution

    def refuse():
        raise RuntimeError("synthetic pre-try refusal")

    monkeypatch.setattr("hermes_cli.profiles_run_elsewhere.require_home_runs_here", refuse)
    with pytest.raises(RuntimeError):
        agent.run_conversation("q")
    assert agent._admission_source is None  # the refusal exit clears the stale projection
    _run(agent, turn_id="turn-2")
    assert engine.finalized[0].admission is None


def test_setup_failure_inside_the_wrapper_leaves_nothing_reusable(facade_env, monkeypatch):  # health: allow F811 -- pytest injects the imported facade_env fixture by parameter name
    # A setup failure (the lease admission raising) exits through the cleanup paths without
    # leaving a reusable capture; the later unbound finalization denies.
    engine = _FinalizeEngine()
    agent = _FacadeAgent(engine)
    agent._admission_source = _capture(admission_id="adm-A1")

    def boom(*a, **k):
        raise RuntimeError("synthetic lease setup failure")

    monkeypatch.setattr("agent.turn_facade_lease.admit_durable_turn_lease", boom)
    with pytest.raises(RuntimeError):
        agent.run_conversation("q")
    assert agent._admission_source is None
    _run(agent, turn_id="turn-2")
    assert engine.finalized[0].admission is None


def test_cleanup_failure_does_not_leave_the_stale_projection(facade_env, monkeypatch):  # health: allow F811 -- pytest injects the imported facade_env fixture by parameter name
    # The cleanup-failure path: the lease teardown itself raises; the projected capture is
    # still cleared (the clear sits in its own finally, ahead of nothing that can be skipped),
    # and the later unbound finalization denies.
    engine = _FinalizeEngine()
    agent = _FacadeAgent(engine)

    class _BadLease:
        def start(self):
            pass

        def stop_refresher(self):
            pass

        def join_threads(self):
            pass

        def clear_interrupt(self):
            pass

        def release(self):
            raise RuntimeError("synthetic lease release failure")

    monkeypatch.setattr(
        "agent.turn_facade_lease.admit_durable_turn_lease",
        lambda *a, **k: TurnLeaseAdmission(conversation_history=[], lease=_BadLease()),
    )
    _mock_inner_loop(monkeypatch, lambda a: {"final_response": "", "completed": True})
    with admission_source_scope(_capture(admission_id="adm-A1")):
        arm_surface_turn(agent)
        assert agent._admission_source is not None
        with pytest.raises(RuntimeError):
            agent.run_conversation("q")
    assert agent._admission_source is None  # cleared even though the teardown raised
    _run(agent, turn_id="turn-2")
    assert engine.finalized[0].admission is None


# ── (c) unbound / mismatched denials; retry rearm; distinct turns ────────────


def test_unbound_finalizer_with_stale_projection_denies(monkeypatch):
    # Synthetic A2: a direct unbound finalization with no active admission scope
    # emits nothing — the old projection on the agent is not proof.
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    engine = _FinalizeEngine()
    agent = _StubAgent(engine)
    agent._admission_source = _capture(admission_id="adm-A1")
    _run(agent, turn_id="turn-1")
    assert engine.finalized[0].admission is None


def test_active_scope_mismatch_denies(monkeypatch):
    # The projection holds A1 while the active scope bound A2: mismatched binding -> deny.
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    engine = _FinalizeEngine()
    agent = _StubAgent(engine)
    agent._admission_source = _capture(admission_id="adm-A1")
    with admission_source_scope(_capture(admission_id="adm-A2")):
        _run(agent, turn_id="turn-1")
    assert engine.finalized[0].admission is None


def test_active_scope_without_a_projection_denies(monkeypatch):
    # An active scope alone is not a projection: an execution that never armed the agent
    # delivers nothing (legacy inline, no job) — the witness must match the agent's record.
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    engine = _FinalizeEngine()
    agent = _StubAgent(engine)  # never armed: no projection at all
    with admission_source_scope(_capture(admission_id="adm-A1")):
        _run(agent, turn_id="turn-1")
    assert engine.finalized[0].admission is None


def test_valid_same_row_retry_rearms_and_distinct_turns_keep_own_records(monkeypatch):
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    engine = _FinalizeEngine()
    agent = _StubAgent(engine)
    capture = _capture(admission_id="adm-1")
    for _ in (1, 2):  # a valid same-row retry: the authority rebinds the same record
        with admission_source_scope(capture):
            agent._admission_source = capture
            _run(agent, turn_id="turn-1")
    assert engine.finalized[0] == engine.finalized[1]  # same durable UID, immutable equality
    other = _capture(admission_id="adm-2", source_mode=SourceMode.EXPLICIT_TEXT)
    with admission_source_scope(other):  # a distinct admitted turn keeps its own record
        agent._admission_source = other
        _run(agent, turn_id="turn-2")
    assert [e.admission.admission_id for e in engine.finalized] == ["adm-1", "adm-1", "adm-2"]
    assert agent._admission_source is None


# ── (d) policy-safe access path: fail closed, raw diagnostics preserved ──────


def test_policy_safe_access_path_validates_the_current_binding():
    agent = _StubAgent(_FinalizeEngine())
    capture = _capture()
    # No active scope: the record on the agent is not proof of a current admission.
    agent._admission_source = capture
    assert bound_admission_source(agent) is None
    with admission_source_scope(capture):
        agent._admission_source = capture
        assert bound_admission_source(agent) is capture
        # The policy-safe view over the validated CURRENT binding.
        assert effective_source_mode(bound_admission_source(agent)) is SourceMode.VOICE
    assert bound_admission_source(agent) is None  # scope exited: the binding is gone


def test_policy_safe_controls_fail_closed_without_losing_raw_diagnostics(monkeypatch):
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    engine = _FinalizeEngine()
    agent = _StubAgent(engine)
    # Invalid type projection inside an otherwise valid scope: the access path denies.
    with admission_source_scope(_capture(admission_id="adm-1", ledger_seq=42)):
        agent._admission_source = "voice"  # not a record: mismatched, never proof
        assert bound_admission_source(agent) is None
        assert effective_source_mode(bound_admission_source(agent)) is SourceMode.UNKNOWN
    # Unsupported version: the binding is valid but the record is denied — at the mode
    # helper AND at the final event — while the raw provenance stays preserved.
    stale = _capture(version=999, ledger_seq=42)
    with admission_source_scope(stale):
        agent._admission_source = stale
        assert bound_admission_source(agent) is stale  # the raw record itself is preserved
        assert stale.ledger_seq == 42  # raw diagnostics: not thrown away by the denial
        assert effective_source_mode(stale) is SourceMode.UNKNOWN
        assert with_route_identity(stale, agent) is None  # the final event denies it too
        _run(agent, turn_id="turn-1")
    assert engine.finalized[0].admission is None
    # Partial managed record: proved raw facts preserved, identity incomplete -> UNKNOWN.
    frame = {"scope": {"execution_id": "admission-worker:adm-5", "session_id": "phys-1",
                       "profile_id": "/profiles/owner"}}
    from gateway.session_admission_source import worker_admission_source
    partial = worker_admission_source(frame, {"voice_turn": True})
    with admission_source_scope(partial):
        agent._admission_source = partial
        assert bound_admission_source(agent) is partial
        assert partial.source_mode is SourceMode.VOICE  # raw fact preserved
        assert effective_source_mode(partial) is SourceMode.UNKNOWN  # partial identity: fail closed