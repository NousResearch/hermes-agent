"""Tests for #7100 — transient failures (429/timeout) must not drop the
user message from the transcript.

The #1630 fix introduced a blanket skip of transcript writes on any
``failed`` agent result.  That was correct for context-overflow failures
(which would otherwise cause a session-growth loop), but it also caused
transient provider failures (rate limits, read timeouts, connection
resets) to silently drop the user's message — so the agent had no memory
of the last turn on the next attempt.

The gateway classifier must distinguish:

* ``compression_exhausted=True``, a context-pressure reason, or (for an unstamped /
  format_error / unknown result) a context-keyword error → context-overflow → skip transcript
* an unstamped ``400`` on a long history → context-overflow (legacy guess)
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
    """#134261: a 400 the agent named as something other than size (safety filter, request shape,
    reasoning setting) is not a context overflow however long the session is, unless a
    request-shape or unknown verdict's text names a size. The gateway's turn classifier is the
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

    @pytest.mark.parametrize("reason, overflow", [
        ("format_error", True), ("unknown", True), (None, True), ("rate_limit", False),
    ])
    def test_size_phrase_decides_only_for_unnamed_reasons(self, reason, overflow):
        result = {"failed": True, "error": "HTTP 400: too many tokens, reduce the length", "failure_reason": reason}
        assert is_context_overflow_failure_result(result, history_len=3) is overflow


@pytest.mark.parametrize("rows", [3, 60])
@pytest.mark.parametrize("message, last_prompt_tokens, overflow", [
    ("HTTP 400: max_tokens must be less than or equal to the model output limit", 0, False),
    # Breakdown wording (OpenRouter): the measured input fits, only the output budget is over.
    ("HTTP 400: This endpoint's maximum context length is 200000 tokens. However, you requested about "
     "195000 tokens (150000 of text input, 40000 of tool input, 5000 in the output).", 0, False),
    # Oversized input named next to an output cap is still an overflow.
    ("HTTP 400: prompt is too long; max_tokens exceeds the model output limit of 16384", 0, True),
    ("HTTP 400: maximum context length is 131072 tokens, please reduce the length", 0, True),
    # A malformed stored count still lets the classifier name the safety block.
    ('HTTP 400: {"error": {"message": "Content Exists Risk", "type": "invalid_request_error"}}', "not-a-number", False),
])
def test_escaped_exception_verdict(rows, message, last_prompt_tokens, overflow):
    from gateway.run_turn_context_overflow import is_context_overflow_exception

    error = RuntimeError(message)
    error.status_code = 400
    history = [{"role": "user", "content": "x"}] * rows
    assert is_context_overflow_exception(error, history, last_prompt_tokens) is overflow


def test_escaped_exception_classifier_failure_falls_back(monkeypatch):
    import gateway.run_turn_context_overflow as m

    def boom(*_a, **_k):
        raise RuntimeError("classifier down")

    monkeypatch.setattr(m, "classify_api_error", boom)
    error = RuntimeError("HTTP 400")
    error.status_code = 400
    assert m.is_context_overflow_exception(error, [{"role": "user", "content": "x"}] * 60) is True
