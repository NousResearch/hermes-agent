"""Durable-success eligibility fails closed on anything but a verified host-success lifecycle.

Regression for the eligibility gap: the documented advisory abnormal exits
(``empty_response_exhausted``, ``local_processing_error(...)``, ``redirect_restart_limit_exceeded``,
``rebuilt_restart_limit_exceeded``) leave the loop's ``completed`` verdict true, so the eligibility
predicate must not rest on ``completed`` alone — it requires the actual successful-lifecycle exit
marker — and a user Stop landing during finalization must disqualify the snapshot. Also pins the
legacy-hook contract: the new snapshot-only fields never leak into ``on_turn_complete`` kwargs."""

import threading
from types import SimpleNamespace
from typing import Any

from agent.context_engine import ContextEngine, TurnSnapshot
from agent.conversation_loop import _notify_context_engine_turn_complete
from agent.turn_finalizer import _late_user_stop_pending

_SUCCESS_EXIT = "text_response(finish_reason=stop)"

# The four documented advisory abnormal exits (``agent/turn_failure_copy.py``: fails_turn=False —
# the loop keeps ``completed`` true while the turn is incomplete).
_ADVISORY_ABNORMAL_EXITS = (
    "empty_response_exhausted",
    "local_processing_error(some deterministic bug)",
    "redirect_restart_limit_exceeded",
    "rebuilt_restart_limit_exceeded",
)


def _snapshot(**overrides: Any) -> TurnSnapshot:
    fields: dict[str, Any] = {"saved": True, "completed": True, "turn_exit_reason": _SUCCESS_EXIT}
    fields.update(overrides)
    return TurnSnapshot((), None, **fields)


def test_verified_persist_on_a_completed_text_turn_is_durable_success() -> None:
    assert _snapshot().is_durable_success is True


def test_advisory_abnormal_exit_never_qualifies_despite_completed_true() -> None:
    for reason in _ADVISORY_ABNORMAL_EXITS:
        assert _snapshot(turn_exit_reason=reason).is_durable_success is False, reason


def test_missing_or_unknown_exit_reason_fails_closed() -> None:
    assert _snapshot(turn_exit_reason=None).is_durable_success is False
    assert _snapshot(turn_exit_reason="unknown").is_durable_success is False


def test_persistence_verdicts_fail_closed() -> None:
    assert _snapshot(saved=None).is_durable_success is False  # older producer, unproven write
    assert _snapshot(saved=False).is_durable_success is False
    assert _snapshot(completed=False).is_durable_success is False


def test_failure_interruption_veto_fail_closed() -> None:
    assert _snapshot(failed=True).is_durable_success is False
    assert _snapshot(interrupted=True).is_durable_success is False
    assert _snapshot(vetoed=True).is_durable_success is False


def test_late_user_stop_during_finalization_disqualifies() -> None:
    assert _snapshot(late_user_stop=True).is_durable_success is False


def test_pre_r1_constructor_shape_still_works() -> None:
    """Trailing-field compatibility: an old-shape positional snapshot defaults late_user_stop False."""
    snapshot = TurnSnapshot((), None, "t1", "task1", 2, False, False, _SUCCESS_EXIT, True, False, True)
    assert snapshot.late_user_stop is False
    assert snapshot.is_durable_success is True


class _SnapshotEngine(ContextEngine):
    """Records the snapshot; the legacy hook captures its exact historical kwargs."""

    def __init__(self) -> None:
        self.turn: TurnSnapshot | None = None
        self.hook_kwargs: dict[str, Any] | None = None

    @property
    def name(self) -> str:
        return "snapshot-probe"

    def update_from_response(self, usage: dict[str, Any]) -> None:
        pass

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return False

    def compress(self, messages: list[dict[str, Any]], current_tokens: int | None = None,
                 focus_topic: str | None = None, force: bool = False, memory_context: str = "") -> list[dict[str, object]]:
        return messages

    def on_turn_snapshot(self, turn: TurnSnapshot) -> None:
        self.turn = turn

    def on_turn_complete(self, messages: list[dict[str, Any]], usage: dict[str, Any] | None = None,
                         **kwargs: Any) -> None:
        self.hook_kwargs = kwargs


def test_snapshot_path_carries_late_stop_while_legacy_hook_kwargs_stay_exact() -> None:
    engine = _SnapshotEngine()
    agent = SimpleNamespace(context_compressor=engine, session_id="s1")
    _notify_context_engine_turn_complete(
        agent, [{"role": "user", "content": "m"}], usage=None, logger=SimpleNamespace(warning=lambda *a: None),
        saved=True, vetoed=False, completed=True, late_user_stop=True,
        turn_id="t1", task_id="task1", api_call_count=3, interrupted=False, failed=False,
        turn_exit_reason=_SUCCESS_EXIT,
    )
    assert engine.turn is not None
    assert (engine.turn.saved, engine.turn.completed, engine.turn.late_user_stop) == (True, True, True)
    assert engine.turn.is_durable_success is False
    # Legacy hook: exactly the historical keyword set — no snapshot-only field leaks in.
    assert engine.hook_kwargs is not None
    assert set(engine.hook_kwargs) == {"turn_id", "task_id", "api_call_count", "interrupted",
                                       "failed", "turn_exit_reason"}


def _fake_agent(*, hard_stop: bool, reason: str | None = None) -> SimpleNamespace:
    event = threading.Event()
    if hard_stop:
        event.set()
    return SimpleNamespace(_hard_interrupt_requested=event, _tool_interrupt_reason=reason)


def test_late_stop_read_sees_a_pending_user_stop_and_ignores_other_interrupts() -> None:
    assert _late_user_stop_pending(_fake_agent(hard_stop=True, reason="explicit stop requested")) is True
    assert _late_user_stop_pending(_fake_agent(hard_stop=True, reason="user sent a new message")) is False
    assert _late_user_stop_pending(_fake_agent(hard_stop=False, reason="explicit stop requested")) is False
    assert _late_user_stop_pending(SimpleNamespace()) is False