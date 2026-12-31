"""Authoritative durable-success eligibility is confirmed only AFTER the final
turn-end settlement consumed any pending Stop (regression for the earlier residual finding: the
pre-settlement snapshot observation reads a pending Stop live but early, so a Stop landing
between that read and the settlement was invisible to the snapshot).

Drives the REAL ``finalize_turn`` with a synthetic host fixture: normal persisted completion
is confirmed eligible after verified settlement; a Stop landing during the legacy notification
(after the snapshot, before settlement) is confirmed ineligible; the earlier pending-Stop,
failed/unknown/advisory-exit and legacy-hook regressions stay correct. No real prepare,
provider, job or queue — the confirmation event is the whole surface."""

import threading
from types import SimpleNamespace
from typing import Any

from agent.context_engine import ContextEngine, TurnFinalized, TurnSnapshot
from agent.context_engine.host import confirm_turn_finalization
from agent.turn_finalizer import finalize_turn

_SUCCESS_EXIT = "text_response(finish_reason=stop)"


class _FinalizeEngine(ContextEngine):
    """Records the snapshot observation, the legacy hook kwargs and the finalized event.

    ``on_legacy_complete`` fires inside the legacy ``on_turn_complete`` notification — after
    the snapshot observation, before the turn-end settlement — the exact window where a Stop
    landing there was invisible to the snapshot."""

    def __init__(self) -> None:
        self.snapshots: list[TurnSnapshot] = []
        self.hook_kwargs: dict[str, Any] | None = None
        self.finalized: list[TurnFinalized] = []
        self.on_legacy_complete: Any = None

    @property
    def name(self) -> str:
        return "finalize-probe"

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
        if self.on_legacy_complete is not None:
            self.on_legacy_complete()

    def on_turn_finalized(self, event: TurnFinalized) -> None:
        self.finalized.append(event)


class _StubAgent:
    """Minimal agent surface ``finalize_turn`` reads from (same shape as the cleanup-guard stub),
    plus the user-Stop interrupt fields and a persist that reports a verified write."""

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

    def request_user_stop(self) -> None:
        self._tool_interrupt_reason = "explicit stop requested"
        self._hard_interrupt_requested.set()


def _run(agent, *, final_response="Done.", failed=False, exit_reason=_SUCCESS_EXIT, api_call_count=1):
    return finalize_turn(
        agent,
        final_response=final_response,
        api_call_count=api_call_count,
        interrupted=False,
        failed=failed,
        messages=[{"role": "user", "content": "q"}, {"role": "assistant", "content": final_response or ""}],
        conversation_history=[],
        effective_task_id="task-1",
        turn_id="turn-1",
        user_message="q",
        original_user_message="q",
        _should_review_memory=False,
        _turn_exit_reason=exit_reason,
    )


def test_normal_persisted_completion_is_confirmed_eligible_after_final_settlement(monkeypatch) -> None:
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    engine = _FinalizeEngine()
    agent = _StubAgent(engine)
    _run(agent)
    assert len(engine.snapshots) == 1
    assert engine.snapshots[0].is_durable_success is True
    # The settlement consumed no Stop, so the post-settlement confirmation stays eligible.
    assert engine.finalized == [TurnFinalized("turn-1", True, False)]


def test_stop_between_snapshot_and_settlement_is_confirmed_ineligible(monkeypatch) -> None:
    """The earlier residual: a Stop landing during the legacy notification — after the snapshot
    observation, before the settlement — is invisible to the snapshot but disqualifies the
    turn at the post-settlement confirmation."""
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    engine = _FinalizeEngine()
    agent = _StubAgent(engine)
    engine.on_legacy_complete = agent.request_user_stop
    _run(agent)
    # The pre-settlement snapshot could not see the Stop: it stays eligible (observation only).
    assert engine.snapshots[0].late_user_stop is False
    assert engine.snapshots[0].is_durable_success is True
    # The authoritative confirmation reflects the real settled lifecycle: Stop consumed -> not eligible.
    assert engine.finalized == [TurnFinalized("turn-1", False, True)]
    assert not agent._hard_interrupt_requested.is_set()  # the settlement cleared the interrupt


def test_stop_pending_before_the_snapshot_is_confirmed_ineligible(monkeypatch) -> None:
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    engine = _FinalizeEngine()
    agent = _StubAgent(engine)
    agent.request_user_stop()
    _run(agent)
    assert engine.snapshots[0].late_user_stop is True
    assert engine.snapshots[0].is_durable_success is False
    assert engine.finalized == [TurnFinalized("turn-1", False, True)]


def test_failed_unknown_and_advisory_exits_are_confirmed_ineligible(monkeypatch) -> None:
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    cases = (
        {"failed": True, "exit_reason": "error"},
        {"exit_reason": "unknown"},
        {"exit_reason": "empty_response_exhausted", "final_response": "the model's last thoughts"},
    )
    for case in cases:
        engine = _FinalizeEngine()
        agent = _StubAgent(engine)
        _run(agent, **case)
        assert engine.finalized == [TurnFinalized("turn-1", False, False)], case


def test_legacy_observation_fires_exactly_once_with_historical_kwargs(monkeypatch) -> None:
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    engine = _FinalizeEngine()
    agent = _StubAgent(engine)
    _run(agent)
    # Exactly one snapshot observation, one legacy hook call, one finalization confirmation.
    assert len(engine.snapshots) == 1 and len(engine.finalized) == 1
    # Legacy hook: exactly the historical keyword set — no snapshot/finalization field leaks in.
    assert engine.hook_kwargs is not None
    assert set(engine.hook_kwargs) == {"turn_id", "task_id", "api_call_count", "interrupted",
                                       "failed", "turn_exit_reason"}


def test_confirmation_fail_open_and_skips_engines_that_do_not_override() -> None:
    # A non-engine stub pays nothing and never raises.
    confirm_turn_finalization(SimpleNamespace(), turn_id="t", eligible=True)

    class _Raising(ContextEngine):
        @property
        def name(self) -> str:
            return "raising"

        def update_from_response(self, usage: dict[str, Any]) -> None:
            pass

        def should_compress(self, prompt_tokens: int | None = None) -> bool:
            return False

        def compress(self, messages: list[dict[str, Any]], current_tokens: int | None = None,
                     focus_topic: str | None = None, force: bool = False, memory_context: str = "") -> list[dict[str, Any]]:
            return messages

        def on_turn_finalized(self, event: TurnFinalized) -> None:
            raise RuntimeError("engine exploded")

    confirm_turn_finalization(_Raising(), turn_id="t", eligible=True)  # fail-open: no raise