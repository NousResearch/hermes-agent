"""``activate_fallback_transition`` is the one owner of what a turn resets after a fallback switch.

* ``PostFallbackTransition`` accepts exactly the coherent facts, with real ints and bools, and is
  frozen and slotted.
* For any starting turn state the helper applies only its resume's resets, the same each time, and
  leaves everything untouched when no fallback takes over.
* Every migrated site resumes exactly as its inline code did, on both the switched and the
  unavailable path, and no turn-loop module calls ``_try_activate_fallback`` or arms the restart
  itself any more.
* The new module loads beside the turn modules a process held before an in-place update.
"""

from __future__ import annotations

import ast
import dataclasses
import logging
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from agent.error_classifier import ClassifiedError, FailoverReason
from agent.post_fallback_transition import FallbackResume, PostFallbackTransition, activate_fallback_transition
from agent.turn_retry_state import TurnRetryState

REPO = Path(__file__).resolve().parents[2]
_SETTINGS = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])

_counts = st.one_of(st.none(), st.integers(-3, 50), st.booleans(), st.floats(0, 5), st.text(max_size=2))
_bools = st.one_of(st.booleans(), st.integers(0, 1), st.none())


def _coherent(resume, retry_count, compression_attempts, api_call_count, grace_call) -> bool:
    counts = (retry_count, compression_attempts, api_call_count)
    if any(c is not None and (type(c) is not int or c < 0) for c in counts) or type(grace_call) is not bool:
        return False
    if (resume is FallbackResume.RESTART_ATTEMPT) != (retry_count == 0 and compression_attempts == 0):
        return False
    if (resume is FallbackResume.OUTER_CONTINUE) != (api_call_count is not None):
        return False
    return not grace_call or resume is FallbackResume.CODEX_STALL_HANDOFF


# --- the fact --------------------------------------------------------------------------------------


@_SETTINGS
@given(st.sampled_from(FallbackResume), _counts, _counts, _counts, _bools)
def test_fact_accepts_exactly_the_coherent_strictly_typed_combinations(resume, retry, compression, calls, grace):
    expected = _coherent(resume, retry, compression, calls, grace)
    try:
        fact = PostFallbackTransition(resume, retry, compression, calls, grace)
    except (TypeError, ValueError):
        assert not expected
    else:
        assert expected
        assert fact.restart_armed is (resume is FallbackResume.RESTART_ATTEMPT)


@pytest.mark.parametrize("resume", [None, "restart_attempt", 0, FallbackResume.RESTART_ATTEMPT.value])
def test_fact_rejects_a_resume_that_is_not_the_enum(resume):
    with pytest.raises(TypeError):
        PostFallbackTransition(resume, retry_count=0, compression_attempts=0)


def test_fact_rejects_bool_as_a_count():
    with pytest.raises(TypeError):
        PostFallbackTransition(FallbackResume.RESTART_ATTEMPT, retry_count=False, compression_attempts=0)
    with pytest.raises(TypeError):
        PostFallbackTransition(FallbackResume.OUTER_CONTINUE, api_call_count=True)


@_SETTINGS
@given(st.sampled_from(FallbackResume), st.integers(0, 50))
def test_typed_accessors_answer_only_for_the_resume_that_owns_them(resume, calls):
    fact = PostFallbackTransition(
        resume, **({"retry_count": 0, "compression_attempts": 0} if resume is FallbackResume.RESTART_ATTEMPT else {}),
        **({"api_call_count": calls} if resume is FallbackResume.OUTER_CONTINUE else {}),
    )
    if resume is FallbackResume.RESTART_ATTEMPT:
        assert fact.restart_counters == (0, 0)
    else:
        with pytest.raises(ValueError):
            _ = fact.restart_counters
    if resume is FallbackResume.OUTER_CONTINUE:
        assert fact.refunded_api_call_count == calls
    else:
        with pytest.raises(ValueError):
            _ = fact.refunded_api_call_count


@_SETTINGS
@given(st.sampled_from(["resume", "retry_count", "compression_attempts", "api_call_count", "grace_call"]))
def test_fact_is_frozen_and_slotted(field):
    fact = PostFallbackTransition(FallbackResume.RESTART_ATTEMPT, retry_count=0, compression_attempts=0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(fact, field, 1)
    with pytest.raises((AttributeError, TypeError)):
        fact.extra = 1  # type: ignore[attr-defined]
    assert not hasattr(fact, "__dict__")


# --- the helper ------------------------------------------------------------------------------------


def _turn_agent(*, switches: bool, api_call_count: int, max_iterations: int, remaining: int, state: dict):
    budget = SimpleNamespace(remaining=remaining, refunds=0)
    budget.refund = lambda: setattr(budget, "refunds", budget.refunds + 1)
    agent = SimpleNamespace(
        max_iterations=max_iterations, iteration_budget=budget, _api_call_count=api_call_count, calls=[], **state,
    )

    def _activate(**kwargs):
        agent.calls.append(kwargs)
        return switches

    agent._try_activate_fallback = _activate
    return agent


_states = st.fixed_dictionaries({
    "_empty_content_retries": st.integers(0, 9), "_codex_incomplete_retries": st.integers(0, 9),
    "_codex_reasoning_only_streak": st.integers(0, 9), "_budget_grace_call": st.booleans(),
})
_retries = st.builds(TurnRetryState, primary_recovery_attempted=st.booleans(),
                     restart_with_rebuilt_messages=st.booleans())
_activations = st.one_of(
    st.just({}),
    st.builds(lambda r: {"reason": r}, st.sampled_from(FailoverReason)),
    st.builds(lambda r, t: {"reason": r, "reset_at": t}, st.sampled_from(FailoverReason),
              st.one_of(st.none(), st.floats(0, 2e9))),
)


def _snapshot(agent, retry):
    keep = ("_empty_content_retries", "_codex_incomplete_retries", "_codex_reasoning_only_streak",
            "_budget_grace_call", "_api_call_count")
    return {k: getattr(agent, k) for k in keep}, agent.iteration_budget.refunds, dataclasses.asdict(retry)


@_SETTINGS
@given(st.sampled_from(FallbackResume), _states, _retries, _activations, st.integers(1, 120),
       st.integers(1, 120), st.integers(-2, 50))
def test_unavailable_fallback_returns_none_and_touches_nothing(resume, state, retry, activation, calls, cap, remaining):
    agent = _turn_agent(switches=False, api_call_count=calls, max_iterations=cap, remaining=remaining, state=state)
    before = _snapshot(agent, retry)
    assert activate_fallback_transition(agent, resume, retry=retry, api_call_count=calls, **activation) is None
    assert _snapshot(agent, retry) == before
    assert agent.calls == [activation]  # forwarded exactly as the site passed it


@_SETTINGS
@given(st.sampled_from(FallbackResume), _states, _retries, _activations, st.integers(1, 120),
       st.integers(1, 120), st.integers(-2, 50))
def test_switch_applies_exactly_its_resumes_resets(resume, state, retry, activation, calls, cap, remaining):
    agent = _turn_agent(switches=True, api_call_count=calls, max_iterations=cap, remaining=remaining, state=state)
    (before, _, retry_before) = _snapshot(agent, retry)
    fact = activate_fallback_transition(agent, resume, retry=retry, api_call_count=calls, **activation)
    assert isinstance(fact, PostFallbackTransition) and fact.resume is resume
    after, refunds, retry_after = _snapshot(agent, retry)
    expected, expected_retry = dict(before), dict(retry_before)
    expected_refunds = 0
    if resume is FallbackResume.RESTART_ATTEMPT:
        expected_retry.update(primary_recovery_attempted=False, restart_with_rebuilt_messages=True)
        assert (fact.retry_count, fact.compression_attempts) == (0, 0)
    elif resume is FallbackResume.OUTER_CONTINUE:
        expected.update(_empty_content_retries=0, _api_call_count=calls - 1)
        expected_refunds = 1
        assert fact.api_call_count == calls - 1
    elif resume is FallbackResume.CODEX_STALL_HANDOFF:
        grace = calls >= cap or remaining <= 0
        expected.update(_codex_incomplete_retries=0, _codex_reasoning_only_streak=0)
        if grace:
            expected["_budget_grace_call"] = True
        assert fact.grace_call is grace
    assert (after, refunds, retry_after) == (expected, expected_refunds, expected_retry)


@_SETTINGS
@given(st.sampled_from([FallbackResume.RESTART_ATTEMPT, FallbackResume.CODEX_STALL_HANDOFF, FallbackResume.RERUN_TURN]),
       _states, _retries, st.integers(1, 120), st.integers(1, 120), st.integers(-2, 50))
def test_resets_are_idempotent(resume, state, retry, calls, cap, remaining):
    agent = _turn_agent(switches=True, api_call_count=calls, max_iterations=cap, remaining=remaining, state=state)
    first = activate_fallback_transition(agent, resume, retry=retry, api_call_count=calls)
    once = _snapshot(agent, retry)
    second = activate_fallback_transition(agent, resume, retry=retry, api_call_count=calls)
    assert first == second and _snapshot(agent, retry) == once


@_SETTINGS
@given(_states, st.integers(1, 60), st.integers(1, 5))
def test_each_outer_continue_switch_refunds_exactly_one_call(state, calls, hops):
    agent = _turn_agent(switches=True, api_call_count=calls, max_iterations=200, remaining=200, state=state)
    count = calls + hops
    for hop in range(1, hops + 1):
        fact = activate_fallback_transition(agent, FallbackResume.OUTER_CONTINUE, api_call_count=count)
        assert fact is not None and fact.api_call_count == count - 1 == agent._api_call_count
        assert agent.iteration_budget.refunds == hop and agent._empty_content_retries == 0
        count = fact.api_call_count


def test_missing_site_inputs_only_matter_once_a_fallback_took_over():
    idle = _turn_agent(switches=False, api_call_count=1, max_iterations=9, remaining=9, state={})
    assert activate_fallback_transition(idle, FallbackResume.RESTART_ATTEMPT) is None
    assert activate_fallback_transition(idle, FallbackResume.OUTER_CONTINUE) is None
    live = _turn_agent(switches=True, api_call_count=1, max_iterations=9, remaining=9, state={})
    with pytest.raises(ValueError):
        activate_fallback_transition(live, FallbackResume.RESTART_ATTEMPT)
    for resume in (FallbackResume.OUTER_CONTINUE, FallbackResume.CODEX_STALL_HANDOFF):
        with pytest.raises(TypeError):
            activate_fallback_transition(live, resume, api_call_count=True)
    with pytest.raises(TypeError):
        activate_fallback_transition(live, "restart_attempt")  # type: ignore[arg-type]


# --- every migrated site ---------------------------------------------------------------------------


def _mock_agent(switches: bool) -> MagicMock:
    agent = MagicMock()
    agent.log_prefix, agent.quiet_mode, agent.api_mode = "", True, "chat_completions"
    agent.provider, agent.model = "nous", "anthropic/claude-opus-5.5"
    agent._fallback_chain, agent._fallback_index = [{"provider": "custom", "model": "fb"}], 0
    agent._try_activate_fallback.return_value = switches
    agent._has_pending_fallback.return_value = True
    return agent


def _assert_restart(verdict, retry: TurnRetryState, switched: bool, *, before: dict):
    if switched:
        assert verdict.action == "break"
        assert (verdict.retry_count, verdict.compression_attempts) == (0, 0)
        assert retry.restart_with_rebuilt_messages is True and retry.primary_recovery_attempted is False
    else:
        assert verdict.action != "break"
        assert dataclasses.asdict(retry) == before


_site_settings = settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])


@_site_settings
@given(st.booleans(), st.integers(0, 4), st.booleans())
def test_invalid_response_sites_resume_like_the_inline_code(switched, compression, at_limit):
    """``turn_response_check`` eager fallback and the max-retries fallback."""
    from agent.turn_response_check import retry_invalid_response

    agent = _mock_agent(switched)
    # The eager try declines; at the retry limit the second try is the one that switches.
    agent._try_activate_fallback.side_effect = [False, switched] if at_limit else [switched]
    retry = TurnRetryState(primary_recovery_attempted=True)
    before = dataclasses.asdict(retry)
    with patch("agent.turn_interrupt_exit.interruptible_backoff_sleep", lambda *a, **k: None), \
            patch("agent.retry_utils.jittered_backoff", lambda *a, **k: 0):
        verdict = retry_invalid_response(
            agent, response=SimpleNamespace(choices=[], error=None), error_details=["response.choices is empty"],
            _retry=retry, thinking_spinner=None, messages=[], api_kwargs=None, conversation_history=None,
            retry_count=2 if at_limit else 0, max_retries=3, compression_attempts=compression, api_call_count=1,
            api_request_id="r", api_start_time=0.0, api_duration=0.4, effective_task_id="t", turn_id="turn",
        )
    if switched or not at_limit:
        assert agent._try_activate_fallback.call_args_list[-1] == ((), {})
    _assert_restart(verdict, retry, switched, before=before)
    if not switched and not at_limit:
        assert verdict.compression_attempts == compression


@_site_settings
@given(st.booleans(), st.integers(0, 4), st.integers(0, 4))
def test_nous_rate_guard_site_resumes_like_the_inline_code(monkeypatch, switched, retries, compression):
    from agent import nous_rate_guard
    from agent.turn_api_call import nous_rate_limit_guard

    monkeypatch.setattr(nous_rate_guard, "active_nous_cooldown", lambda **kw: nous_rate_guard.NousCooldown(time.time() + 600))
    monkeypatch.setattr("hermes_cli.anon_auth.is_anonymous_agent", lambda agent: False)
    monkeypatch.setattr("hermes_cli.anon_auth.apply_model_switch", lambda agent: None)
    agent = _mock_agent(switched)
    retry = TurnRetryState(primary_recovery_attempted=True)
    before = dataclasses.asdict(retry)
    verdict = nous_rate_limit_guard(agent, _retry=retry, messages=[], conversation_history=[],
                                    retry_count=retries, compression_attempts=compression, api_call_count=1)
    agent._try_activate_fallback.assert_called_once_with()
    _assert_restart(verdict, retry, switched, before=before)
    if not switched:
        assert verdict.action == "return"


@_site_settings
@given(st.booleans(), st.integers(0, 4), st.integers(0, 4), st.integers(0, 3))
def test_content_filter_stream_site_resumes_like_the_inline_code(switched, retries, compression, continues):
    from agent.turn_truncation import _content_filter_fallback, _Trunc

    agent = _mock_agent(switched)
    agent._get_messages_up_to_last_assistant.side_effect = lambda msgs: msgs[:1]
    state = _Trunc(
        agent=agent, response=SimpleNamespace(_content_filter_terminated=True), finish_reason="length",
        conversation_history=[], api_call_count=1, effective_task_id="t", current_turn_user_idx=None, result=None,
        messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "x", "_length_continuation_fragment": True}],
        length_continue_retries=continues, truncated_response_parts=["x"], truncated_tool_call_retries=0,
        retry_count=retries, compression_attempts=compression,
    )
    retry = TurnRetryState(primary_recovery_attempted=True)
    verdict = _content_filter_fallback(state, retry)
    agent._try_activate_fallback.assert_called_once_with(reason=FailoverReason.content_policy_blocked)
    if switched:
        assert verdict is not None and verdict.action == "break"
        assert (state.retry_count, state.compression_attempts, state.length_continue_retries) == (0, 0, 0)
        assert state.truncated_response_parts == [] and state.messages == [{"role": "user", "content": "hi"}]
        assert retry.restart_with_rebuilt_messages is True and retry.primary_recovery_attempted is False
    else:
        assert (state.retry_count, state.compression_attempts, state.length_continue_retries) == (retries, compression, continues)
        assert retry.restart_with_rebuilt_messages is False and retry.primary_recovery_attempted is True


@pytest.mark.parametrize("switched", [True, False])
def test_refusal_site_hands_its_transition_to_the_caller(switched):
    from agent.transports import get_transport
    from agent.turn_truncation import handle_content_policy_refusal

    agent = _mock_agent(switched)
    agent.api_mode, agent.provider, agent.model = "anthropic_messages", "anthropic", "claude"
    agent._is_anthropic_oauth = False
    agent._get_transport.return_value = get_transport("anthropic_messages")
    agent._extract_reasoning.return_value = ""
    retry = TurnRetryState(primary_recovery_attempted=True)
    response = SimpleNamespace(content=[], stop_reason="refusal", usage=None, model="claude",
                               stop_details={"type": "refusal", "category": "cyber", "explanation": None})
    verdict = handle_content_policy_refusal(
        agent, response, retry, thinking_spinner=None, messages=[], api_kwargs={}, conversation_history=[],
        api_call_count=1, effective_task_id="t", turn_id="u", api_request_id="r", api_start_time=0.0,
        retry_count=2, max_retries=3,
    )
    agent._try_activate_fallback.assert_called_once_with(reason=FailoverReason.content_policy_blocked)
    if switched:
        assert verdict.action == "break" and verdict.transition is not None
        assert (verdict.transition.retry_count, verdict.transition.compression_attempts) == (0, 0)
        assert retry.restart_with_rebuilt_messages is True and retry.primary_recovery_attempted is False
    else:
        assert verdict.action == "return" and verdict.transition is None
        assert retry.restart_with_rebuilt_messages is False and retry.primary_recovery_attempted is True


class _SettleAgent:
    log_prefix, verbose, provider, model = "", False, "custom", "chat-only"
    base_url = "http://relay.example/v1"
    _fallback_chain, _fallback_index, _credential_pool = [object()], 0, None

    def __init__(self, switches: bool):
        self.switches, self.activated = switches, []

    def _has_pending_fallback(self):
        return True

    def _try_activate_fallback(self, **kwargs):
        self.activated.append(kwargs)
        return self.switches

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


@_site_settings
@given(st.booleans(), st.booleans(), st.integers(0, 4), st.one_of(st.none(), st.floats(1, 2e9)))
def test_unrecovered_error_sites_resume_like_the_inline_code(switched, client_error, compression, reset_at):
    """``turn_api_error``: the non-retryable client-error fallback and the max-retries fallback."""
    from agent.turn_api_error import settle_unrecovered_error

    agent = _SettleAgent(switched)
    status = 400 if client_error else 503
    reason = FailoverReason.format_error if client_error else FailoverReason.server_error
    classified = ClassifiedError(reason=reason, status_code=status, provider="custom", model=agent.model,
                                 message="boom", retryable=not client_error, should_fallback=True)
    err = RuntimeError(f"Error code: {status} - boom")
    retry = TurnRetryState(primary_recovery_attempted=True, provider_stale_refresh_attempted=True)
    before = dataclasses.asdict(retry)
    with patch("agent.conversation_loop._credential_refresh_profile", lambda a: None), \
            patch("agent.turn_api_error.settle_delivered_partial", lambda *a, **k: False), \
            patch("agent.turn_api_error.nonretryable_client_error_result", lambda *a, **k: {"terminal": True}), \
            patch("agent.turn_api_error.max_retries_exhausted_result", lambda *a, **k: {"terminal": True}), \
            patch("agent.turn_recovery_autorecover.auto_recover_after_exhaustion", lambda *a, **k: None), \
            patch("agent.fallback_cooldown._mark_entitlement_rejected_model", lambda *a, **k: None):
        verdict = settle_unrecovered_error(
            agent, api_error=err, classified=classified, _retry=retry, status_code=status, error_msg=str(err),
            is_context_length_error=False, is_rate_limited=False, _is_zai_coding_overload=False,
            _provider="custom", _base=agent.base_url, _model=agent.model, messages=[], api_messages=[],
            api_kwargs={}, active_system_prompt="", conversation_history=None, approx_tokens=10,
            retry_count=0 if client_error else 3, max_retries=3, compression_attempts=compression,
            api_call_count=1, error_context={"reset_at": reset_at},
        )
    assert agent.activated == [{"reason": reason, "reset_at": reset_at}]
    _assert_restart(verdict, retry, switched, before=before)
    if not switched:
        assert verdict.action == "return" and verdict.compression_attempts == compression


@pytest.mark.parametrize("switched", [True, False])
def test_auth_failover_site_resumes_like_the_inline_code(switched):
    """``turn_recovery.route_classified_error``: a 401 surviving credential refresh."""
    from agent.turn_recovery import route_classified_error

    agent = _mock_agent(switched)
    agent.provider, agent._credential_pool = "custom", None
    classified = ClassifiedError(reason=FailoverReason.auth, status_code=401, provider="custom", model=agent.model,
                                 message="unauthorized", retryable=False, should_fallback=True)
    exc = RuntimeError("Error code: 401 - unauthorized")
    retry = TurnRetryState(primary_recovery_attempted=True, auth_failover_attempted=False)
    with patch("agent.turn_recovery._pool_may_recover_from_rate_limit", return_value=False):
        verdict = route_classified_error(
            agent, exc, classified, retry, error_msg=str(exc), error_context={}, recovered_with_pool=False,
            base_url="http://relay.example/v1", model=agent.model, messages=[], api_messages=[], system_message="",
            active_system_prompt="", conversation_history=[], retry_count=2, max_retries=3, compression_attempts=2,
            max_compression_attempts=3, api_call_count=1, effective_task_id=None,
        )
    agent._try_activate_fallback.assert_called_once_with(reason=FailoverReason.auth)
    assert retry.auth_failover_attempted is True
    if switched:
        assert verdict.action == "break" and (verdict.retry_count, verdict.compression_attempts) == (0, 0)
        assert retry.restart_with_rebuilt_messages is True and retry.primary_recovery_attempted is False
    else:
        assert verdict.action != "break" and (verdict.retry_count, verdict.compression_attempts) == (2, 2)
        assert retry.restart_with_rebuilt_messages is False


@pytest.mark.parametrize("switched", [True, False])
def test_codex_app_server_site_reruns_the_turn_only_on_a_switch(switched, caplog):
    from agent.turn_recovery import activate_codex_app_server_fallback

    agent = _mock_agent(switched)
    with caplog.at_level(logging.WARNING, logger="agent.conversation_loop"):
        assert activate_codex_app_server_fallback(agent, {"error": "429 Too Many Requests"}) is switched
    agent._try_activate_fallback.assert_called_once_with(reason=FailoverReason.rate_limit)


@_site_settings
@given(st.booleans(), st.integers(2, 40), st.integers(0, 3))
def test_empty_response_site_refunds_once_and_continues(switched, calls, retries):
    from agent import turn_empty_response as ter

    agent = MagicMock()
    agent._current_streamed_assistant_text = ""
    agent._has_content_after_think_block.return_value = False
    agent._strip_think_blocks.side_effect = lambda t: t or ""
    agent._last_content_with_tools = None
    agent._thinking_prefill_retries = 2
    agent._fallback_chain = ["fallback"]
    agent._api_call_count = calls
    agent._empty_content_retries = retries
    agent._try_activate_fallback.return_value = switched
    msg = SimpleNamespace(reasoning=None, reasoning_content=None, reasoning_details=None)
    with patch.object(ter, "_retry_empty", return_value=(None, None, False)), \
            patch.object(ter, "_terminal_empty", return_value="(empty)"):
        verdict = ter.recover_empty_response(
            agent, msg, None, "stop", final_response="", messages=[{"role": "user", "content": "hi"}],
            api_messages=[], conversation_history=[], active_system_prompt="sys", api_call_count=calls,
            turn_exit_reason=None, preflight_compression_blocked=True,
        )
    agent._try_activate_fallback.assert_called_once_with()
    if switched:
        assert verdict.action == "continue" and verdict.api_call_count == calls - 1 == agent._api_call_count
        assert verdict.preflight_compression_blocked is False and agent._empty_content_retries == 0
        agent.iteration_budget.refund.assert_called_once_with()
    else:
        assert verdict.action == "break" and verdict.api_call_count == calls
        agent.iteration_budget.refund.assert_not_called()


@_site_settings
@given(st.booleans(), st.integers(1, 12), st.integers(1, 12), st.integers(-1, 5))
def test_codex_stall_site_hands_off_with_one_grace_call(switched, calls, cap, remaining):
    from agent.turn_truncation import CODEX_FALLBACK_ACTIVATED, continue_codex_incomplete

    agent = MagicMock()
    agent.max_tokens, agent.quiet_mode, agent.log_prefix = 2000, True, ""
    agent.max_iterations, agent.iteration_budget.remaining = cap, remaining
    agent._codex_incomplete_retries, agent._codex_reasoning_only_streak = 2, 2
    agent._budget_grace_call = False
    agent._ephemeral_reasoning_off, agent._ephemeral_max_output_tokens = False, None
    agent._build_assistant_message.side_effect = lambda m, fr: {
        "role": "assistant", "content": "", "finish_reason": fr, "codex_reasoning_items": m.codex_reasoning_items}
    agent._interim_assistant_visible_text.return_value = ""
    agent._try_activate_fallback.return_value = switched
    message = SimpleNamespace(content="", tool_calls=None, reasoning=None,
                              codex_reasoning_items=[{"type": "reasoning", "id": "rs_1", "encrypted_content": "x"}])
    result = continue_codex_incomplete(agent, message, "incomplete", messages=[{"role": "user", "content": "go"}],
                                       conversation_history=None, api_call_count=calls)
    agent._try_activate_fallback.assert_called_once_with(reason=FailoverReason.incomplete_response)
    if switched:
        assert result is CODEX_FALLBACK_ACTIVATED
        assert (agent._codex_incomplete_retries, agent._codex_reasoning_only_streak) == (0, 0)
        assert agent._budget_grace_call is (calls >= cap or remaining <= 0)
    else:
        assert result is not CODEX_FALLBACK_ACTIVATED and agent._budget_grace_call is False


# --- structure -------------------------------------------------------------------------------------


def _turn_modules():
    return sorted((REPO / "agent").glob("turn_*.py"))


def test_no_turn_module_activates_a_fallback_or_arms_the_restart_itself():
    offenders = []
    for path in _turn_modules():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and node.attr == "_try_activate_fallback" and isinstance(node.ctx, ast.Load):
                offenders.append(f"{path.name}:{node.lineno} _try_activate_fallback")
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and node.value.value is True:
                for target in node.targets:
                    if isinstance(target, ast.Attribute) and target.attr == "restart_with_rebuilt_messages":
                        offenders.append(f"{path.name}:{node.lineno} restart_with_rebuilt_messages")
            if isinstance(node, ast.ImportFrom) and any(a.name == "_arm_fallback_restart" for a in node.names):
                offenders.append(f"{path.name}:{node.lineno} _arm_fallback_restart")
    assert not offenders, offenders
    import agent.conversation_loop as loop
    assert not hasattr(loop, "_arm_fallback_restart")


def test_new_module_imports_only_stdlib_and_a_name_every_release_has():
    tree = ast.parse((REPO / "agent" / "post_fallback_transition.py").read_text(encoding="utf-8"))
    first_party = [(n.module, tuple(a.name for a in n.names)) for n in tree.body
                   if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] in {"agent", "hermes_cli", "tools"}]
    assert first_party == [("agent.compaction.turn.preflight_flow", ("_refund_api_call",))]


def test_new_module_loads_beside_turn_modules_cached_before_the_update():
    """A process that already holds the pre-update loop and helpers (without the new module or
    any of its names) still imports every migrated turn module and runs the transition."""
    code = textwrap.dedent("""
        import sys
        import agent.compaction.turn.preflight_flow, agent.turn_retry_state, agent.error_classifier
        assert "agent.post_fallback_transition" not in sys.modules
        stale = {name: sys.modules[name] for name in list(sys.modules) if name.startswith("agent.")}
        for name in ("agent.turn_truncation", "agent.turn_recovery", "agent.turn_empty_response",
                     "agent.turn_api_call", "agent.turn_response_check", "agent.turn_api_error"):
            __import__(name)
        assert all(sys.modules[n] is m for n, m in stale.items())
        from types import SimpleNamespace
        from agent.post_fallback_transition import FallbackResume, activate_fallback_transition
        from agent.turn_retry_state import TurnRetryState
        retry = TurnRetryState()
        agent = SimpleNamespace(_try_activate_fallback=lambda **k: True)
        fact = activate_fallback_transition(agent, FallbackResume.RESTART_ATTEMPT, retry=retry)
        assert fact.retry_count == 0 and retry.restart_with_rebuilt_messages
    """)
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=300, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
