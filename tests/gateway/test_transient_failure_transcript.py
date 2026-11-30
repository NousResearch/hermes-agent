"""Tests for #7100 — transient failures (429/timeout) must not drop the
user message from the transcript.

The #1630 fix introduced a blanket skip of transcript writes on any
``failed`` agent result.  That was correct for context-overflow failures
(which would otherwise cause a session-growth loop), but it also caused
transient provider failures (rate limits, read timeouts, connection
resets) to silently drop the user's message — so the agent had no memory
of the last turn on the next attempt.

The gateway classifier must distinguish:

* ``compression_exhausted=True`` OR context-keyword errors OR a generic
  ``400`` on a long history  → context-overflow → skip transcript
* everything else that fails → transient → persist the user message
"""


import pytest

from gateway.run_turn_context_overflow import is_context_overflow_failure_result


def _classify(agent_result: dict, history_len: int) -> tuple[bool, bool]:
    """``(agent_failed_early, is_context_overflow_failure)`` as the gateway computes them."""
    return bool(agent_result.get("failed")), is_context_overflow_failure_result(agent_result, history_len)


class TestContextOverflowStillSkipsTranscript:
    """#1630 behavior must be preserved for real context-overflow cases."""

    def test_compression_exhausted_is_context_overflow(self):
        agent_result = {
            "failed": True,
            "compression_exhausted": True,
            "error": "Request payload too large: max compression attempts reached.",
        }
        failed, ctx_overflow = _classify(agent_result, history_len=100)
        assert failed
        assert ctx_overflow


class TestTransientFailureKeepsUserMessage:
    """Transient provider failures must NOT skip the transcript — doing so
    drops the user message and the agent forgets the turn. (#7100)"""

    def test_rate_limit_429_is_not_context_overflow(self):
        agent_result = {
            "failed": True,
            "error": (
                "API call failed after 3 retries: 429 Too Many Requests "
                "— rate limit exceeded"
            ),
        }
        failed, ctx_overflow = _classify(agent_result, history_len=10)
        assert failed
        assert not ctx_overflow

    def test_read_timeout_is_not_context_overflow(self):
        agent_result = {
            "failed": True,
            "error": "ReadTimeout: HTTPSConnectionPool(host='api.z.ai'): Read timed out.",
        }
        failed, ctx_overflow = _classify(agent_result, history_len=10)
        assert failed
        assert not ctx_overflow


class TestSuccessfulResultUnaffected:
    def test_successful_result_neither_failed_nor_overflow(self):
        agent_result = {
            "final_response": "Hello!",
            "messages": [{"role": "assistant", "content": "Hello!"}],
        }
        failed, ctx_overflow = _classify(agent_result, history_len=10)
        assert not failed
        assert not ctx_overflow


class TestClassifiedRejectionOnLongSessionIsNotOverflow:
    """#134261: a 400 the agent already named (safety filter, request shape, reasoning setting)
    is not a context overflow however long the session is. The gateway's turn classifier is the
    production consumer that picks the #1630 skip over the content-refusal / transient path."""

    @pytest.mark.parametrize("reason, error", [
        ("content_policy_blocked", 'HTTP 400: {"error": {"message": "Content Exists Risk"}}'),
        ("format_error", 'HTTP 400: "thinking.type.disabled" is not supported for this model.'),
        ("reasoning_mandatory", "HTTP 400: invalid_reasoning_effort"),
    ])
    def test_named_400_on_long_session_takes_the_failed_turn_path(self, reason, error):
        from types import SimpleNamespace
        from gateway.run import GatewayRunner

        runner = object.__new__(GatewayRunner)
        result = {"failed": True, "error": error, "failure_reason": reason, "failure_retryable": False}
        history = [{"role": "user", "content": "x"}] * 407
        failed, _hidden, overflow = runner._hmwa_classify_turn_failure(
            result, history, SimpleNamespace(session_id="s"))
        assert failed and not overflow
        # Control: the same 400 text with no classifier verdict keeps the legacy long-session guess.
        unstamped = {"failed": True, "error": error}
        assert runner._hmwa_classify_turn_failure(unstamped, history, SimpleNamespace(session_id="s"))[2]
