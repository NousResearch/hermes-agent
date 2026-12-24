"""One-turn binding controls: the finalized
event reads ONLY the capture bound to this exact execution — the projection is CONSUMED at
finalization, so no stale record can leak into a later unbound, reused or retry finalization on
the same agent, and an unsupported version fails closed at the final event.

Synthetic agent/engine doubles only — no real ledger, no user data, no provider.
"""

from agent.context_engine import SourceMode
from gateway.session_admission_source import admission_source_scope, current_admission_source
from gateway.session_surface import arm_surface_turn
from tests.agent.test_admission_source_seam import _FinalizeEngine, _StubAgent, _capture, _run


# ── consume on finalization: no lingering mutable attribute ───────────────────


def test_finalize_consumes_the_projected_capture(monkeypatch) -> None:
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    engine = _FinalizeEngine()
    agent = _StubAgent(engine)
    capture = _capture(admission_id="adm-1")
    with admission_source_scope(capture):  # the active scope is the authority
        agent._admission_source = capture
        _run(agent, turn_id="turn-1")
    assert engine.finalized[0].admission.admission_id == "adm-1"
    assert agent._admission_source is None  # consumed: the attribute never outlives its turn


def test_no_stale_capture_leaks_into_a_later_unbound_finalization(monkeypatch) -> None:
    # Synthetic: a scoped turn delivers A1; the later unbound finalization
    # (admission scope exited, NO new surface projection) emits nothing — and even a stale
    # projection left on the agent is no proof: the active scope witness denies it.
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    engine = _FinalizeEngine()
    agent = _StubAgent(engine)
    capture = _capture(admission_id="adm-A1")
    with admission_source_scope(capture):
        agent._admission_source = capture
        _run(agent, turn_id="turn-1")
    agent._admission_source = capture  # a stale projection the cleanup somehow missed
    _run(agent, turn_id="turn-2")
    assert engine.finalized[0].admission.admission_id == "adm-A1"
    assert engine.finalized[1].admission is None


def test_scope_enter_exit_then_reuse_never_replays(monkeypatch) -> None:
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    engine = _FinalizeEngine()
    agent = _StubAgent(engine)
    capture = _capture(admission_id="adm-A1")
    with admission_source_scope(capture):
        arm_surface_turn(agent, voice_turn=True)
        assert agent._admission_source is capture
        _run(agent, turn_id="turn-1")  # the bound turn delivers and consumes the capture
    assert current_admission_source() is None  # scope exited: the contextvar is reset
    assert agent._admission_source is None  # consumed at finalization inside the scope
    _run(agent, turn_id="turn-2")  # reuse after the scope: no witness, nothing lingers
    assert engine.finalized[0].admission.admission_id == "adm-A1"
    assert engine.finalized[1].admission is None


def test_retry_rebinds_the_same_row_record(monkeypatch) -> None:
    # A retry re-runs the SAME row: when the actual authority rebinds (a new scope over the
    # same immutable record), the record is delivered again, and each finalization still
    # consumes its own copy (no double-bind, no leak).
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    engine = _FinalizeEngine()
    agent = _StubAgent(engine)
    capture = _capture(admission_id="adm-1")
    for _ in (1, 2):
        with admission_source_scope(capture):
            agent._admission_source = capture
            _run(agent, turn_id="turn-1")
    assert engine.finalized[0] == engine.finalized[1]  # same durable UID, immutable equality
    assert agent._admission_source is None


# ── fail closed at the final event ────────────────────────────────────────────


def test_unsupported_version_is_denied_at_the_final_event(monkeypatch) -> None:
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    engine = _FinalizeEngine()
    agent = _StubAgent(engine)
    # Inside an ACTIVE scope (the binding itself is valid): the denial is the version, not a
    # missing witness — ``with_route_identity`` fails closed to None.
    capture = _capture(version=999)
    with admission_source_scope(capture):
        agent._admission_source = capture
        _run(agent, turn_id="turn-1")
    assert engine.finalized[0].admission is None  # legacy inline, no job


# ── text/voice alternations: each turn keeps only its own record ──────────────


def _alternate(monkeypatch, modes) -> list:
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    engine = _FinalizeEngine()
    agent = _StubAgent(engine)
    for i, mode in enumerate(modes, 1):
        capture = _capture(source_mode=mode, admission_id=f"adm-{i}")
        with admission_source_scope(capture):
            agent._admission_source = capture
            _run(agent, turn_id=f"turn-{i}")
    _run(agent, turn_id=f"turn-{len(modes) + 1}")  # the next unbound turn
    return [event.admission.source_mode if event.admission else None for event in engine.finalized]


def test_voice_text_voice_alternation_keeps_each_turns_own_record(monkeypatch) -> None:
    modes = [SourceMode.VOICE, SourceMode.EXPLICIT_TEXT, SourceMode.VOICE]
    assert _alternate(monkeypatch, modes) == [*modes, None]


def test_text_voice_text_alternation_keeps_each_turns_own_record(monkeypatch) -> None:
    modes = [SourceMode.EXPLICIT_TEXT, SourceMode.VOICE, SourceMode.EXPLICIT_TEXT]
    assert _alternate(monkeypatch, modes) == [*modes, None]