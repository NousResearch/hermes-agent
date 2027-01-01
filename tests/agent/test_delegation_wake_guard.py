"""Regression tests for the delegation-wake continuation guard.

A completed async-delegation batch is injected as an ``async_delegation_complete``
user row; the parent dispatched it to continue a task, and when the LAST unit is
delivered the wake is the only event that will re-run the loop. A reply of nothing
— an empty response or a bare silence marker — must therefore not end the session
quietly: the guard issues a budgeted continuation (empty-reply ladder re-prompt +
stop-gate nudge for silence-marker text). Siblings still running, ordinary
machinery kinds, human turns, acted-upon turns, the disabled env, and probe
failures all keep the pre-existing behaviour.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent import delegation_wake as dw


_REAL_PROBE = dw._sibling_wake_pending  # before any fixture monkeypatches the module attr


def _agent(session_id="local-parent-1"):
    a = MagicMock()
    a.session_id = session_id
    a.session_key = ""
    a.origin_session_id = ""
    a._delegation_wake_nudges = 0
    # Real AIAgent never auto-creates these; a truthy mock child would fake a
    # partial-stream recovery at the top of the empty-response ladder.
    a._current_streamed_assistant_text = ""
    a._has_content_after_think_block.return_value = False
    a._strip_think_blocks.side_effect = lambda t: t or ""
    return a


def _wake(kind="async_delegation_complete"):
    return [
        {"role": "user", "content": "fix the gateway gate"},
        {"role": "assistant", "content": "dispatching research"},
        {"role": "user", "content": "[ASYNC DELEGATION BATCH COMPLETE — deleg_x] ...",
         "display_kind": kind},
    ]


@pytest.fixture(autouse=True)
def _no_live_siblings(monkeypatch):
    """Default the sibling probe to 'nothing pending' so tests opt INTO a wake
    instead of inheriting whatever the test process happens to have live."""
    monkeypatch.setattr(dw, "_sibling_wake_pending", lambda agent: False)


# ── predicate: which turn shape is a consumed delegation wake ──────────────

def test_delegation_wake_with_no_sibling_needs_continuation():
    assert dw.delegation_wake_needs_continuation(_agent(), _wake()) is True


def test_tool_row_after_notice_means_already_acted():
    msgs = _wake() + [{"role": "assistant", "content": "", "tool_calls": [{"id": "t1"}]},
                      {"role": "tool", "tool_call_id": "t1", "content": "ok"}]
    assert dw.delegation_wake_needs_continuation(_agent(), msgs) is False


@pytest.mark.parametrize("kind", ["internal_notification", "process_complete", None, ""])
def test_other_machinery_and_human_rows_are_not_delegation_wakes(kind):
    assert dw.delegation_wake_needs_continuation(_agent(), _wake(kind)) is False


def test_latest_user_row_wins():
    msgs = _wake() + [{"role": "user", "content": "actually, stop"}]
    assert dw.delegation_wake_needs_continuation(_agent(), msgs) is False


def test_budget_exhausted_stops_nagging():
    a = _agent()
    a._delegation_wake_nudges = dw.MAX_WAKE_NUDGES
    assert dw.delegation_wake_needs_continuation(a, _wake()) is False


def test_env_kill_switch(monkeypatch):
    monkeypatch.setenv("HERMES_DELEGATION_WAKE_NUDGE", "0")
    assert dw.delegation_wake_needs_continuation(_agent(), _wake()) is False
    monkeypatch.setenv("HERMES_DELEGATION_WAKE_NUDGE", "1")
    assert dw.delegation_wake_needs_continuation(_agent(), _wake()) is True


def test_silence_marker_recognition():
    assert dw.is_silence_marker("[SILENT]")
    assert dw.is_silence_marker(" no_reply \n")
    assert not dw.is_silence_marker("done — here is the fix")
    assert not dw.is_silence_marker(None)


# ── sibling probe: live records keep the established quiet-wait behaviour ───

def test_live_sibling_is_read_from_the_records(monkeypatch):
    live = [{"delegation_id": "d", "status": "running", "session_key": "local-parent-1",
             "origin_session_id": "", "parent_session_id": None}]
    monkeypatch.setattr("agent.subagents.background.list_async_delegations", lambda: live)
    assert _REAL_PROBE(_agent()) is True


def test_finished_and_foreign_records_are_not_siblings(monkeypatch):
    live = [
        {"delegation_id": "d", "status": "completed", "session_key": "local-parent-1"},
        {"delegation_id": "e", "status": "running", "session_key": "local-other-session"},
    ]
    monkeypatch.setattr("agent.subagents.background.list_async_delegations", lambda: live)
    assert _REAL_PROBE(_agent()) is False


def test_probe_failure_fails_open_to_silence(monkeypatch):
    def boom():
        raise RuntimeError("ledger unavailable")
    monkeypatch.setattr("agent.subagents.background.list_async_delegations", boom)
    assert _REAL_PROBE(_agent()) is True  # assume pending → guard stays off


# ── empty-reply ladder integration (turn_empty_response) ───────────────────

def _ter_fixture(monkeypatch):
    from agent import turn_empty_response as ter
    monkeypatch.setattr(ter, "_notification_turn_without_tool_round", lambda m: True)
    a = _agent()
    a._last_content_with_tools = None
    a._post_tool_empty_retried = False
    a._thinking_prefill_retries = 2
    a._fallback_chain = None
    a._empty_content_retries = 0
    a._response_was_previewed = False
    a._build_assistant_message = MagicMock(return_value={"role": "assistant", "content": ""})
    msgs = _wake()
    return ter, a, msgs


def test_empty_on_delegation_wake_reprompts_before_quiet_exit(monkeypatch):
    ter, a, msgs = _ter_fixture(monkeypatch)
    v = ter.recover_empty_response(
        a, SimpleNamespace(reasoning=None, reasoning_content=None), None, "stop",
        final_response="", messages=msgs, api_messages=[], conversation_history=[],
        active_system_prompt="sys", api_call_count=1, turn_exit_reason=None,
        preflight_compression_blocked=False,
    )
    assert v.action == "continue"
    assert v.final_response is None
    assert a._empty_response_retry_hint == dw.DELEGATION_WAKE_NUDGE
    assert a._delegation_wake_nudges == 1
    assert msgs[-1]["role"] == "user" and msgs[-1]["display_kind"] == "async_delegation_complete"  # no new row


def test_second_empty_ends_quietly_at_budget(monkeypatch):
    ter, a, msgs = _ter_fixture(monkeypatch)
    a._delegation_wake_nudges = dw.MAX_WAKE_NUDGES
    v = ter.recover_empty_response(
        a, SimpleNamespace(reasoning=None, reasoning_content=None), None, "stop",
        final_response="", messages=msgs, api_messages=[], conversation_history=[],
        active_system_prompt="sys", api_call_count=1, turn_exit_reason=None,
        preflight_compression_blocked=False,
    )
    assert v.action == "break"
    assert v.turn_exit_reason == ter.NOTIFICATION_NO_REPLY_EXIT
    assert msgs[-1]["content"] == ter.MACHINERY_NO_REPLY_ROW


def test_dropped_toolcall_wake_keeps_the_regular_ladder(monkeypatch):
    ter, a, msgs = _ter_fixture(monkeypatch)
    ter.recover_empty_response(
        a, SimpleNamespace(reasoning=None, reasoning_content=None), None, "tool_calls",
        final_response="", messages=msgs, api_messages=[], conversation_history=[],
        active_system_prompt="sys", api_call_count=1, turn_exit_reason=None,
        preflight_compression_blocked=False,
    )
    # A dropped tool call is a lost action, not a silent abandonment: the guard
    # must stay out of it and the regular recovery ladder owns the turn.
    assert a._delegation_wake_nudges == 0
    assert getattr(a, "_empty_response_retry_hint", None) != dw.DELEGATION_WAKE_NUDGE


# ── stop-gate integration (text stop with a bare silence marker) ────────────

def _gate_inputs():
    from agent.turn_stop_gates import apply_stop_gates
    a = _agent()
    a._interim_content_fully_streamed = lambda t: False
    a._interim_content_was_streamed = lambda t: False
    a._lsp_turn_end_notes = 0
    a._flush_messages_to_session_db = MagicMock()
    a._emit_interim_assistant_message = MagicMock()
    msgs = _wake()
    final_msg = {"role": "assistant", "content": "[SILENT]"}
    return apply_stop_gates, a, msgs, final_msg


def _quiet_other_gates(monkeypatch):
    import agent.turn_stop_gates as tsg
    import agent.turn_finite_completions as tfc
    monkeypatch.setattr(tsg, "_late_lsp_verdicts", lambda a: None)
    monkeypatch.setattr(tfc, "finite_completion_note", lambda a, t: None)
    monkeypatch.setattr(tsg, "_verify_on_stop_nudge", lambda a: None)
    monkeypatch.setattr(tsg, "_pre_verify_nudge", lambda a, r, n: None)
    monkeypatch.setattr(tsg, "_kanban_stop_nudge", lambda a, m: None)


def test_silence_marker_on_delegation_wake_keeps_turn_open(monkeypatch):
    _quiet_other_gates(monkeypatch)
    apply_stop_gates, a, msgs, final_msg = _gate_inputs()
    v = apply_stop_gates(
        a, final_msg, final_response="[SILENT]", messages=msgs, conversation_history=[],
        pending_verification_response=None, pending_verification_response_previewed=False,
    )
    assert v.continue_turn is True
    assert v.final_response is None
    assert v.pending_verification_response == "[SILENT]"  # kept as budget fallback
    assert a._delegation_wake_nudges == 1
    nudges = [m for m in msgs if m.get("_delegation_wake_synthetic")]
    assert nudges and nudges[-1]["content"] == dw.DELEGATION_WAKE_NUDGE
    assert final_msg["finish_reason"] == "delegation_wake_continue"


def test_real_answer_on_delegation_wake_is_delivered(monkeypatch):
    _quiet_other_gates(monkeypatch)
    apply_stop_gates, a, msgs, final_msg = _gate_inputs()
    v = apply_stop_gates(
        a, final_msg, final_response="All three checks pass; the fix is deployed.", messages=msgs,
        conversation_history=[], pending_verification_response=None,
        pending_verification_response_previewed=False,
    )
    assert v.continue_turn is False
    assert v.final_response.startswith("All three")


def test_live_sibling_silence_marker_still_ends_quietly(monkeypatch):
    _quiet_other_gates(monkeypatch)
    monkeypatch.setattr(dw, "_sibling_wake_pending", lambda agent: True)
    apply_stop_gates, a, msgs, final_msg = _gate_inputs()
    v = apply_stop_gates(
        a, final_msg, final_response="[SILENT]", messages=msgs, conversation_history=[],
        pending_verification_response=None, pending_verification_response_previewed=False,
    )
    assert v.continue_turn is False


def test_marker_set_cannot_drift_from_the_gateway():
    from gateway.response_filters import LIVE_GATEWAY_SILENT_MARKERS
    assert set(dw.SILENCE_MARKER_RESPONSES) == set(LIVE_GATEWAY_SILENT_MARKERS)


def test_nudge_flag_is_registered_as_ephemeral_scaffolding():
    from session_rules.turns import _EPHEMERAL_SCAFFOLDING_FLAGS
    assert "_delegation_wake_synthetic" in _EPHEMERAL_SCAFFOLDING_FLAGS
