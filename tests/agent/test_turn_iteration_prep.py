"""``apply_retry_restarts`` bounds the refunding restarts (#106108).

The redirect and rebuilt-for-fallback paths refund the iteration budget and re-issue the
iteration; nothing else in the turn loop counts them, so a flag that keeps re-arming
(a request cancelled on every attempt) refunded forever and held the turn lease.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from agent.turn_iteration_prep import apply_retry_restarts, begin_iteration
from agent.turn_retry_state import TurnRetryState

RESTART_FLAGS = ["restart_with_redirected_messages", "restart_with_rebuilt_messages"]
MAX_RETRIES = 3


def _apply(agent, flag: str | None, restart_count: int, response=None, _rate_limit_tail_wait_used=False):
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
        _rate_limit_tail_wait_used=_rate_limit_tail_wait_used,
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


def _rate_limited_agent(cooldown_s: float, *, interrupted: bool = False):
    agent = _agent()
    agent._rate_limited_until = time.monotonic() + cooldown_s
    agent._interrupt_requested = interrupted
    agent.restored = 0
    agent._restore_primary_runtime = lambda: setattr(agent, "restored", agent.restored + 1)
    return agent


def test_cap_with_armed_cooldown_grants_exactly_one_wait():
    """Whole chain failed fast but a short rate-limit cooldown is armed: the loop waits it out,
    restores the primary, and re-issues the iteration once — instead of ending the turn on a
    pending tool-result tail and telling the user to send ``continue`` themselves."""
    agent = _rate_limited_agent(cooldown_s=1.2)
    started = time.monotonic()
    first = _apply(agent, "restart_with_rebuilt_messages", restart_count=MAX_RETRIES + 1)
    waited = time.monotonic() - started
    assert first.action == "continue"
    assert first._rate_limit_tail_wait_used is True
    assert first.api_call_count == 0  # refunded like a normal rebuilt restart
    assert first._preflight_compression_blocked is False
    assert agent.iteration_budget.refunds == 1
    assert agent.restored == 1
    assert waited >= 1.0  # actually slept out the cooldown

    # The grant is one per turn: the next cap hit ends the turn as before.
    second = _apply(agent, "restart_with_rebuilt_messages", restart_count=first.restart_count,
                    _rate_limit_tail_wait_used=first._rate_limit_tail_wait_used)
    assert second.action == "break"
    assert second._turn_exit_reason == "rebuilt_restart_limit_exceeded"
    assert agent.iteration_budget.refunds == 1  # no second refund


def test_cap_wait_skipped_when_cooldown_exceeds_cap():
    """A multi-hour cooldown must not hold the turn lease: the turn ends immediately."""
    agent = _rate_limited_agent(cooldown_s=3600.0)
    verdict = _apply(agent, "restart_with_rebuilt_messages", restart_count=MAX_RETRIES + 1)
    assert (verdict.action, verdict._turn_exit_reason) == ("break", "rebuilt_restart_limit_exceeded")
    assert agent.restored == 0 and agent.iteration_budget.refunds == 0


def test_cap_wait_interrupt_ends_the_turn():
    """An interrupt during the cooldown window keeps the cap's turn end, never a re-issue."""
    agent = _rate_limited_agent(cooldown_s=1.2, interrupted=True)
    verdict = _apply(agent, "restart_with_rebuilt_messages", restart_count=MAX_RETRIES + 1)
    assert verdict.action == "break"
    assert verdict._turn_exit_reason == "rebuilt_restart_limit_exceeded"
    assert agent.restored == 0 and agent.iteration_budget.refunds == 0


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
