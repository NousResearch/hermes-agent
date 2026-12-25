"""Regression tests for the repetition-loop fresh retry.

A streaming runaway cut sets ``_runaway_repetition`` and ``finish_reason='length'``,
which routes through ``recover_from_truncation``. A repetition loop is a SAMPLING
degeneracy, not a property of the prompt, so each cut retries with fresh sampling
(the looped partial is NOT appended — replaying it re-seeds the loop, #112764) via
``restart_with_rebuilt_messages``. The retry is bounded to THREE by the persistent
``length_continue_retries`` _LoopState field; a model that loops on every attempt
still ends the turn with the clear repetition error instead of churning through the
nested api/stream/continuation retry loops.

Before the fix the first cut ended the turn immediately (action='return', failed),
forcing the user to resend on every loop — ~30 loop cuts in one session.
"""

from types import SimpleNamespace

from hermes_constants import FINISH_REASON_LENGTH

from agent.turn_retry_state import TurnRetryState
from agent.turn_truncation import _REPETITION_STREAM_CUT, recover_from_truncation


def _mock_agent():
    from unittest.mock import MagicMock

    agent = MagicMock()
    agent._vprint = MagicMock()
    agent._flush_status_buffer = MagicMock()
    agent._cleanup_task_resources = MagicMock()
    agent._persist_session = MagicMock()
    agent.log_prefix = ""
    return agent


def _runaway_response():
    """A response the streaming cut marked as a runaway repetition loop."""
    return SimpleNamespace(
        id="resp-runaway-1",
        _runaway_repetition=True,
        _dropped_tool_names=None,
        choices=[SimpleNamespace(
            index=0,
            message=SimpleNamespace(role="assistant",
                                    content="the steers the steers the steers ",
                                    tool_calls=None, reasoning_content=None),
            finish_reason=FINISH_REASON_LENGTH,
        )],
    )


def _call(agent, retry_state, messages, length_continue_retries):
    return recover_from_truncation(
        agent, _runaway_response(), FINISH_REASON_LENGTH, retry_state,
        messages=messages, conversation_history=None, api_kwargs={},
        api_call_count=0, effective_task_id=None, current_turn_user_idx=None,
        length_continue_retries=length_continue_retries, truncated_response_parts=[],
        truncated_tool_call_retries=0, retry_count=0, compression_attempts=0,
    )


class TestRunawayRepetitionFreshRetry:
    def test_first_cut_retries_with_fresh_sampling(self):
        """length_continue_retries=0 -> arm a rebuilt-message restart and break,
        so the outer loop re-issues the call with fresh sampling."""
        agent = _mock_agent()
        retry = TurnRetryState()
        messages = [{"role": "user", "content": "go"}]

        verdict = _call(agent, retry, messages, length_continue_retries=0)

        assert verdict.action == "break"
        assert retry.restart_with_rebuilt_messages is True
        assert retry.primary_recovery_attempted is False
        # The retry counter advanced so the NEXT loop sees it spent.
        assert verdict.length_continue_retries == 1
        # The looped partial must NOT be appended (it would re-seed the loop).
        assert len(messages) == 1
        assert messages[-1]["role"] == "user"

    def test_every_cut_up_to_the_budget_retries(self):
        """length_continue_retries 0, 1, 2 all still within the budget of three ->
        each arms a fresh-sampling restart and advances the counter by one."""
        for spent in (0, 1, 2):
            agent = _mock_agent()
            retry = TurnRetryState()
            messages = [{"role": "user", "content": "go"}]

            verdict = _call(agent, retry, messages, length_continue_retries=spent)

            assert verdict.action == "break", f"spent={spent} should retry"
            assert retry.restart_with_rebuilt_messages is True
            assert verdict.length_continue_retries == spent + 1
            # The looped partial is never appended.
            assert len(messages) == 1

    def test_exhausted_budget_ends_turn_with_the_repetition_error(self):
        """length_continue_retries=3 -> the three fresh retries are spent; end the
        turn with the clear repetition-loop error instead of retrying again."""
        agent = _mock_agent()
        retry = TurnRetryState()
        messages = [{"role": "user", "content": "go"}]

        verdict = _call(agent, retry, messages, length_continue_retries=3)

        assert verdict.action == "return"
        result = verdict.result or {}
        _line, user_copy, error = _REPETITION_STREAM_CUT
        assert result.get("final_response") == user_copy
        assert "Repetition Detected" in result.get("final_response", "")
        assert result.get("error") == error
        assert "repetition loop" in error
        # No fresh retry armed on the terminal path.
        assert retry.restart_with_rebuilt_messages is False
