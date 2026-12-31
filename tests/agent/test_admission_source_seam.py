"""Agent-side seam: the trusted per-admission metadata rides the POST-settlement
``TurnFinalized`` event (never the earlier snapshot, never the legacy hook), only for the
admission this execution proved, with the turn's actual route identity bound at finalization.

Compatibility contracts: an old-shape ``TurnFinalized`` and an old ``confirm_turn_finalization``
caller keep the exact historical event; an engine that does not override the hook is never
delivered metadata; an agent whose execution admitted no provenance delivers ``None`` (legacy
inline, no job) — and a reused agent never binds an earlier turn's record.
"""

import threading
from types import SimpleNamespace
from typing import Any

from agent.context_engine import AdmissionSource, ContextEngine, SourceMode, TurnFinalized, TurnSnapshot
from agent.context_engine.admission import with_route_identity
from agent.context_engine.host import confirm_turn_finalization
from agent.turn_finalizer import finalize_turn
from gateway.session_admission_source import admission_source_scope

_SUCCESS_EXIT = "text_response(finish_reason=stop)"


class _FinalizeEngine(ContextEngine):
    """Records the snapshot observation, the legacy hook kwargs and the finalized event."""

    def __init__(self) -> None:
        self.snapshots: list[TurnSnapshot] = []
        self.hook_kwargs: dict[str, Any] | None = None
        self.finalized: list[TurnFinalized] = []

    @property
    def name(self) -> str:
        return "admission-probe"

    def update_from_response(self, usage: dict[str, Any]) -> None:
        pass

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return False

    def compress(self, messages: list[dict[str, Any]], current_tokens: int | None = None,
                 focus_topic: str | None = None, force: bool = False, memory_context: str = "") -> list[dict[str, Any]]:
        return messages

    def on_turn_snapshot(self, turn: TurnSnapshot) -> None:
        self.snapshots.append(turn)

    def on_turn_complete(self, messages: list[dict[str, Any]], usage: dict[str, Any] | None = None,
                         **kwargs: Any) -> None:
        self.hook_kwargs = kwargs

    def on_turn_finalized(self, event: TurnFinalized) -> None:
        self.finalized.append(event)


class _QuietEngine(ContextEngine):
    """An old consumer: overrides nothing of the turn hooks."""

    @property
    def name(self) -> str:
        return "quiet"

    def update_from_response(self, usage: dict[str, Any]) -> None:
        pass

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return False

    def compress(self, messages: list[dict[str, Any]], current_tokens: int | None = None,
                 focus_topic: str | None = None, force: bool = False, memory_context: str = "") -> list[dict[str, Any]]:
        return messages


class _StubAgent:
    """Minimal agent surface ``finalize_turn`` reads from (same shape as the lifecycle fixture)."""

    def __init__(self, engine: ContextEngine) -> None:
        self.context_compressor = engine
        self.max_iterations = 90
        self.iteration_budget = SimpleNamespace(remaining=10, used=1, max_total=90)
        self.model = "stub/model"
        self.provider = "stub"
        self.base_url = "http://stub"
        self.session_id = "sess-1"
        self.quiet_mode = True
        self.platform = "cli"
        self._interrupt_requested = False
        self._interrupt_message = None
        self._tool_guardrail_halt_decision = None
        self._response_was_previewed = False
        self._skill_nudge_interval = 0
        self._iters_since_skill = 0
        self._hard_interrupt_requested = threading.Event()
        self._tool_interrupt_reason: str | None = None
        for attr in (
            "session_input_tokens", "session_output_tokens", "session_cache_read_tokens",
            "session_cache_write_tokens", "session_reasoning_tokens", "session_prompt_tokens",
            "session_completion_tokens", "session_total_tokens", "session_estimated_cost_usd",
        ):
            setattr(self, attr, 0)
        self.session_cost_status = "ok"
        self.session_cost_source = "stub"

    def _fire_turn_finishing(self):
        pass  # the stream-delivery announcement is not what these tests own

    def _save_trajectory(self, *a, **k):
        pass

    def _cleanup_task_resources(self, *a, **k):
        pass

    def _drop_trailing_empty_response_scaffolding(self, *a, **k):
        pass

    def _persist_session(self, *a, **k):
        return True  # verified durable write

    def _emit_status(self, *a, **k):
        pass

    def _safe_print(self, *a, **k):
        pass

    def _handle_max_iterations(self, messages, n):
        return "PARTIAL SUMMARY FROM MODEL"

    def _file_mutation_verifier_enabled(self):
        return False

    def _turn_completion_explainer_enabled(self):
        return False

    def _drain_pending_steer(self):
        return None

    def _sync_external_memory_for_turn(self, **k):
        pass

    def clear_interrupt(self, hard_cancel: bool = False):
        self._hard_interrupt_requested.clear()
        self._tool_interrupt_reason = None


def _run(agent, *, turn_id="turn-1", exit_reason=_SUCCESS_EXIT):
    return finalize_turn(
        agent,
        final_response="Done.",
        api_call_count=1,
        interrupted=False,
        failed=False,
        messages=[{"role": "user", "content": "q"}, {"role": "assistant", "content": "Done."}],
        conversation_history=[],
        effective_task_id="task-1",
        turn_id=turn_id,
        user_message="q",
        original_user_message="q",
        _should_review_memory=False,
        _turn_exit_reason=exit_reason,
    )


def _capture(**overrides: Any) -> AdmissionSource:
    fields: dict[str, Any] = {
        "source_mode": SourceMode.VOICE, "admission_id": "adm-1", "ordinal": 7,
        "principal_id": "owner", "session_id": "sess-1", "profile_id": "/profiles/owner",
        "host_scope": "local",
    }
    fields.update(overrides)
    return AdmissionSource(**fields)


# ── event/confirm compatibility ───────────────────────────────────────────────


def test_old_shape_finalized_event_still_works():
    event = TurnFinalized("turn-1", True, False)
    assert event.admission is None


def test_confirm_without_metadata_keeps_the_legacy_event_shape():
    engine = _FinalizeEngine()
    confirm_turn_finalization(engine, turn_id="turn-1", eligible=True, settled_user_stop=False)
    assert engine.finalized == [TurnFinalized("turn-1", True, False)]


def test_confirm_delivers_the_proven_metadata_unchanged():
    engine = _FinalizeEngine()
    record = _capture()
    confirm_turn_finalization(engine, turn_id="turn-1", eligible=True, admission=record)
    assert engine.finalized[0].admission is record
    assert engine.finalized[0].turn_id == "turn-1" and engine.finalized[0].eligible is True


def test_an_old_consumer_is_never_delivered_metadata():
    # Pay-nothing-unless-overridden: an engine without the hook sees nothing, even with metadata.
    confirm_turn_finalization(_QuietEngine(), turn_id="t", eligible=True, admission=_capture())


# ── route identity binding ────────────────────────────────────────────────────


def test_route_identity_is_bound_from_the_agents_actual_route():
    agent = SimpleNamespace(model="voice/model", provider="voice-provider", api_mode="chat_completions")
    record = with_route_identity(_capture(), agent)
    assert record.model == "voice/model" and record.provider == "voice-provider"
    assert record.api_mode == "chat_completions"
    # Identity separation survives the binding: mode and durable identity are untouched.
    assert record.source_mode is SourceMode.VOICE and record.admission_id == "adm-1"


def test_unresolved_route_fields_stay_unproven():
    record = with_route_identity(_capture(), SimpleNamespace(model="", provider=None))
    assert record.model is None and record.provider is None and record.api_mode is None


def test_no_capture_means_no_record():
    assert with_route_identity(None, SimpleNamespace(model="m")) is None


def test_a_route_change_changes_the_delivered_identity():
    capture = _capture()
    first = with_route_identity(capture, SimpleNamespace(model="main/model", provider="p", api_mode="m1"))
    switched = with_route_identity(capture, SimpleNamespace(model="voice/model", provider="p", api_mode="m1"))
    assert first != switched  # downstream invalidation keys on the delivered identity


# ── real finalize_turn binding ────────────────────────────────────────────────


def test_real_finalize_turn_binds_the_projected_capture(monkeypatch) -> None:
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    engine = _FinalizeEngine()
    agent = _StubAgent(engine)
    agent.api_mode = "chat_completions"
    # The projection is delivered only inside the ACTIVE admission scope — the
    # native authority witness (``admission_source_scope``), not the mutable attribute alone.
    capture = _capture()
    with admission_source_scope(capture):
        agent._admission_source = capture  # the arm_surface_turn projection shape
        _run(agent)
    # The post-settlement confirmation carries the proven metadata + the turn's actual route.
    event = engine.finalized[0]
    assert event.admission is not None
    assert event.admission.source_mode is SourceMode.VOICE
    assert (event.admission.admission_id, event.admission.ordinal) == ("adm-1", 7)
    assert (event.admission.model, event.admission.provider, event.admission.api_mode) == (
        "stub/model", "stub", "chat_completions")
    # The earlier observation and the legacy hook stay exactly as the eligibility change left them.
    assert len(engine.snapshots) == 1 and engine.snapshots[0].is_durable_success is True
    assert set(engine.hook_kwargs) == {"turn_id", "task_id", "api_call_count", "interrupted",
                                       "failed", "turn_exit_reason"}


def test_real_finalize_turn_without_a_capture_delivers_no_metadata(monkeypatch) -> None:
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    engine = _FinalizeEngine()
    agent = _StubAgent(engine)  # no ``_admission_source`` attribute at all: an unadmitted execution
    _run(agent)
    assert engine.finalized == [TurnFinalized("turn-1", True, False)]
    assert engine.finalized[0].admission is None


def test_consecutive_turns_bind_only_their_own_admission(monkeypatch) -> None:
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    engine = _FinalizeEngine()
    agent = _StubAgent(engine)
    # Turn 1: a proven admission inside the ACTIVE scope (the witness, not the
    # attribute, is the authority). Turn 2: unbound — no scope, no projection: the stale
    # record is never replayed, no cross-turn leak.
    capture = _capture(admission_id="adm-1", ordinal=7)
    with admission_source_scope(capture):
        agent._admission_source = capture
        _run(agent, turn_id="turn-1")
    _run(agent, turn_id="turn-2")
    assert engine.finalized[0].admission is not None
    assert engine.finalized[0].admission.admission_id == "adm-1"
    assert engine.finalized[1].admission is None
