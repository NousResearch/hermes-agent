"""``apply_retry_restarts`` bounds the refunding restarts (#106108).

The redirect and rebuilt-for-fallback paths refund the iteration budget and re-issue the
iteration; nothing else in the turn loop counts them, so a flag that keeps re-arming
(a request cancelled on every attempt) refunded forever and held the turn lease.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.turn_iteration_prep import apply_retry_restarts, begin_iteration
from agent.turn_retry_state import TurnRetryState

RESTART_FLAGS = ["restart_with_redirected_messages", "restart_with_rebuilt_messages"]
MAX_RETRIES = 3


def _apply(agent, flag: str | None, restart_count: int, response=None):
    """Run one iteration's restart handling; ``flag=None`` with a response means the model answered."""
    _retry = TurnRetryState()
    if flag:
        setattr(_retry, flag, True)
    return apply_retry_restarts(
        agent, _retry=_retry, response=response, interrupted=False, messages=[],
        conversation_history=[], user_message="hi", api_kwargs={}, current_turn_user_idx=0,
        final_response=None, retry_count=0, max_retries=MAX_RETRIES, api_call_count=1,
        restart_count=restart_count, length_continue_retries=0,
        _preflight_compression_blocked=True, _turn_exit_reason="unknown",
    )


def _agent():
    budget = SimpleNamespace(refunds=0)
    budget.refund = lambda: setattr(budget, "refunds", budget.refunds + 1)
    agent = SimpleNamespace(iteration_budget=budget, steered=[])
    agent._drain_pending_redirect = lambda *, unapplied: "last correction"
    agent.steer = agent.steered.append
    return agent


@pytest.mark.parametrize("flag", RESTART_FLAGS)
def test_single_restart_still_reissues_the_iteration(flag):
    """A lone correction / fallback activation keeps its refund-and-continue contract."""
    agent = _agent()
    verdict = _apply(agent, flag, restart_count=0)
    assert verdict.action == "continue"
    assert (agent.iteration_budget.refunds, verdict.api_call_count) == (1, 0)
    if flag == "restart_with_rebuilt_messages":
        assert verdict._preflight_compression_blocked is False  # still the single consumer


@pytest.mark.parametrize("flag", RESTART_FLAGS)
def test_back_to_back_restart_refunds_are_bounded(flag):
    """Re-arming the flag every iteration breaks after ``max_retries`` refunds instead of
    refunding forever (the turn ends, so the session turn lease is released)."""
    agent = _agent()
    restart_count, verdicts = 0, []
    while len(verdicts) < MAX_RETRIES + 5 and (not verdicts or verdicts[-1].action != "break"):
        verdicts.append(_apply(agent, flag, restart_count))
        restart_count = verdicts[-1].restart_count
    assert [v.action for v in verdicts] == ["continue"] * MAX_RETRIES + ["break"]
    assert agent.iteration_budget.refunds == MAX_RETRIES
    assert verdicts[-1]._turn_exit_reason.endswith("restart_limit_exceeded")
    # The correction that tripped the redirect cap is handed back as the next user turn.
    assert agent.steered == (["last correction"] if flag == "restart_with_redirected_messages" else [])


def _interrupted_agent(tool_interrupt_reason):
    agent = SimpleNamespace(
        _interrupt_requested=True, _tool_interrupt_reason=tool_interrupt_reason, quiet_mode=True,
        _drain_pending_redirect=lambda: None, _checkpoint_mgr=SimpleNamespace(new_turn=lambda: None),
    )
    return begin_iteration(
        agent, messages=[], conversation_history=[], original_user_message="hi",
        api_call_count=0, interrupted=False, _turn_exit_reason="unknown",
    )


@pytest.mark.parametrize("tool_interrupt_reason, expected", [
    # Human stops keep the historical reason (every ``interrupt()`` category, and a bare flag write).
    ("explicit stop requested", "interrupted_by_user"),
    ("user sent a new message", "interrupted_by_user"),
    (None, "interrupted_by_user"),
    # A producer that named itself via ``tool_reason`` is booked as the issuer (#112647).
    ("cron inactivity watchdog", "interrupted_by_system(cron_inactivity_watchdog)"),
    ("turn liveness watchdog", "interrupted_by_system(turn_liveness_watchdog)"),
])
def test_interrupt_exit_reason_names_the_system_issuer(tool_interrupt_reason, expected):
    """A watchdog abort must not be recorded as a user stop: the exit reason carries the issuer."""
    verdict = _interrupted_agent(tool_interrupt_reason)
    assert (verdict.action, verdict.interrupted, verdict._turn_exit_reason) == ("break", True, expected)


@pytest.mark.parametrize("flag", RESTART_FLAGS)
def test_response_between_restarts_resets_the_bound(flag):
    """#128000: the user answering clarify cards / sending follow-ups while the model works
    redirects once per request, with a response in between. The bound is for requests that
    are cancelled over and over, so a response starts it over instead of the whole turn
    sharing ``max_retries`` restarts."""
    agent = _agent()
    restart_count, actions = 0, []
    for _ in range(3):  # three rounds of max_retries restarts, each followed by a response
        for _ in range(MAX_RETRIES):
            verdict = _apply(agent, flag, restart_count)
            actions.append(verdict.action)
            restart_count = verdict.restart_count
        verdict = _apply(agent, None, restart_count, response=SimpleNamespace())
        assert (verdict.action, verdict.restart_count) == ("fallthrough", 0)
        restart_count = verdict.restart_count
    assert actions == ["continue"] * (3 * MAX_RETRIES)
    assert agent.steered == []


def _terminal_agent():
    return SimpleNamespace(
        _interrupt_requested=False, quiet_mode=True,
        _drain_pending_redirect=lambda: None,
        _checkpoint_mgr=SimpleNamespace(new_turn=lambda: None),
    )


def test_terminal_board_success_breaks_the_loop_before_the_next_call(monkeypatch):
    """F2 (t_1f90d09f): a landed terminal tool PLUS a board that moved on from the pinned run
    — the next iteration must not reach the provider, the turn ends with a policy answer."""
    import agent.turn_iteration_prep as tip

    monkeypatch.setattr(tip, "terminal_board_success_done", lambda: True)
    monkeypatch.setattr(tip, "board_says_run_superseded", lambda: True)
    monkeypatch.setattr(tip, "owned_kanban_task", lambda: "t_landed")
    verdict = begin_iteration(
        _terminal_agent(), messages=[], conversation_history=[], original_user_message="hi",
        api_call_count=3, interrupted=False, _turn_exit_reason="unknown",
    )
    assert verdict.action == "break"
    assert verdict._turn_exit_reason == "kanban_terminal_tool_succeeded"
    assert "t_landed" in verdict.final_response
    assert verdict.api_call_count == 3, "no iteration is consumed by the policy stop"


def test_terminal_board_success_keeps_a_real_final_response(monkeypatch):
    """Pass-through contract: the field round-trips unchanged when a real answer exists, so
    the other break sites never clobber s.final_response."""
    import agent.turn_iteration_prep as tip

    monkeypatch.setattr(tip, "terminal_board_success_done", lambda: True)
    monkeypatch.setattr(tip, "board_says_run_superseded", lambda: True)
    monkeypatch.setattr(tip, "owned_kanban_task", lambda: "t_landed")
    verdict = begin_iteration(
        _terminal_agent(), messages=[], conversation_history=[], original_user_message="hi",
        api_call_count=1, interrupted=False, _turn_exit_reason="unknown",
        final_response="the real answer",
    )
    assert verdict.final_response == "the real answer"


def test_latch_alone_never_breaks_an_owning_run(monkeypatch):
    """The real-dispatcher contract half: the worker's OWN run keeps current_run_id after its
    successful kanban_complete and may keep iterating — the latch alone must not stop it."""
    import agent.turn_iteration_prep as tip

    monkeypatch.setattr(tip, "terminal_board_success_done", lambda: True)
    monkeypatch.setattr(tip, "board_says_run_superseded", lambda: False)
    monkeypatch.setattr(tip, "owned_kanban_task", lambda: "t_landed")
    agent = _terminal_agent()
    agent._budget_grace_call = False
    agent._touch_activity = lambda note: None
    budget = SimpleNamespace(remaining=5, used=1, max_total=9, consume=lambda: True)
    agent.iteration_budget = budget
    verdict = begin_iteration(
        agent, messages=[], conversation_history=[], original_user_message="hi",
        api_call_count=3, interrupted=False, _turn_exit_reason="unknown",
    )
    assert verdict.action == "fallthrough"


def test_fallthrough_passes_final_response_through_untouched(monkeypatch):
    """The default path returns the incoming final_response verbatim (the loop copies verdict
    fields back onto state every iteration — a clobber would erase the pending answer)."""
    import agent.turn_iteration_prep as tip

    monkeypatch.setattr(tip, "terminal_board_success_done", lambda: False)
    agent = _terminal_agent()
    agent._budget_grace_call = False
    agent._touch_activity = lambda note: None
    budget = SimpleNamespace(remaining=5, used=1, max_total=9, consume=lambda: True)
    agent.iteration_budget = budget
    verdict = begin_iteration(
        agent, messages=[], conversation_history=[], original_user_message="hi",
        api_call_count=0, interrupted=False, _turn_exit_reason="unknown",
        final_response="carry me",
    )
    assert verdict.action == "fallthrough"
    assert verdict.final_response == "carry me"


def test_active_goal_owns_termination_over_the_terminal_latch(monkeypatch):
    """The goal judge — not the latch — ends goal-mode workers: an active goal must keep
    continuation turns alive past a successful kanban_complete (real-dispatcher contract)."""
    import types

    import agent.turn_iteration_prep as tip
    from hermes_cli import goals

    monkeypatch.setattr(tip, "terminal_board_success_done", lambda: True)
    monkeypatch.setattr(tip, "board_says_run_superseded", lambda: True)
    monkeypatch.setattr(tip, "owned_kanban_task", lambda: "t_landed")
    monkeypatch.setattr(goals, "load_goal",
                        lambda sid: types.SimpleNamespace(status="active"))
    agent = _terminal_agent()
    agent._budget_grace_call = False
    agent._touch_activity = lambda note: None
    agent.session_id = "local-goal-session"
    budget = SimpleNamespace(remaining=5, used=1, max_total=9, consume=lambda: True)
    agent.iteration_budget = budget
    verdict = begin_iteration(
        agent, messages=[], conversation_history=[], original_user_message="hi",
        api_call_count=1, interrupted=False, _turn_exit_reason="unknown",
    )
    assert verdict.action == "fallthrough", "the judge owns this session, not the latch"
