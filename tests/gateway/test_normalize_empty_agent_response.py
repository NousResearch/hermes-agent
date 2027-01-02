"""Unit tests for persistence-failure-aware messaging in
``_normalize_empty_agent_response``.

When a turn is stopped because session persistence failed (SQLite lock
contention, disk exhaustion, ...), the user must NOT be told to /reset —
that destroys their conversation context and does nothing to fix storage.
They must also never see 'The request failed: None' when the gateway result
dict carries an explicit ``error: None``.
"""

import pytest

from gateway.run import _normalize_empty_agent_response


class TestPersistenceFailureRecoveryMessage:
    """Failed turns whose failure_reason marks a session-persistence
    failure get a dedicated recovery message: reassure the user their
    history is protected, tell them to resend — never suggest /reset."""

    def test_locked_persistence_failure_gets_recovery_message(self):
        agent_result = {
            "final_response": "",
            "failed": True,
            "failure_reason": "session_persistence_failed:locked",
            "error": "session storage was locked by another writer",
            "api_calls": 2,
        }

        response = _normalize_empty_agent_response(agent_result, "", history_len=10)

        assert "send it again" in response.lower()
        assert "/reset" not in response
        assert "unknown error" not in response.lower()

    def test_disk_persistence_failure_mentions_disk(self):
        agent_result = {
            "final_response": "",
            "failed": True,
            "failure_reason": "session_persistence_failed:disk",
            "error": "session storage write failed: disk full",
            "api_calls": 1,
        }

        response = _normalize_empty_agent_response(agent_result, "", history_len=10)

        assert "disk" in response.lower()
        assert "/reset" not in response
        assert "unknown error" not in response.lower()

    def test_legacy_shape_error_text_mentioning_session_storage(self):
        """Legacy failed results carry no failure_reason but an error text
        naming session storage — they must get the same recovery message."""
        agent_result = {
            "final_response": "",
            "failed": True,
            "error": "turn stopped: session storage unavailable",
            "api_calls": 1,
        }

        response = _normalize_empty_agent_response(agent_result, "", history_len=10)

        assert "/reset" not in response
        assert "send it again" in response.lower()


class TestExplicitNoneErrorIsNoneSafe:
    """The gateway result dict is built with ``'error': holder.get('error')``
    and can carry an EXPLICIT None, which bypasses dict.get defaults."""

    def test_explicit_none_error_never_renders_none(self):
        agent_result = {
            "final_response": "",
            "failed": True,
            "error": None,
            "api_calls": 1,
        }

        response = _normalize_empty_agent_response(agent_result, "", history_len=10)

        assert "None" not in response
        # The generic failure copy names the recovery commands; the detail stays in the log.
        assert "/retry" in response and "/new" in response


class TestGenericFailureRegression:
    """Non-persistence failures get a plain reply that names /retry and /new; the raw exception
    text never reaches the chat (it goes to the gateway log)."""

    def test_provider_error_hides_raw_detail_and_names_retry(self):
        agent_result = {
            "final_response": "",
            "failed": True,
            "error": "ValueError: provider exploded {\"code\": 502}",
            "api_calls": 1,
        }

        response = _normalize_empty_agent_response(agent_result, "", history_len=10)

        assert "provider exploded" not in response and "ValueError" not in response
        assert "/retry" in response and "/new" in response
        assert "hermes logs" in response

    def test_partial_turn_hides_provider_envelope_and_names_retry(self):
        raw = "API call failed after 3 retries: HTTP 500 internal server error"
        agent_result = {"final_response": "", "partial": True, "error": raw, "api_calls": 2}

        response = _normalize_empty_agent_response(agent_result, "", history_len=10)

        assert "HTTP 500" not in response
        assert "/retry" in response and "/compress" in response

    def test_partial_turn_keeps_curated_loop_text(self):
        curated = "Response truncated due to output length limit"
        agent_result = {"final_response": "", "partial": True, "error": curated, "api_calls": 2}

        response = _normalize_empty_agent_response(agent_result, "", history_len=10)

        assert curated in response and "/retry" in response

    def test_context_failure_branch_unchanged(self):
        agent_result = {
            "final_response": "",
            "failed": True,
            "error": "prompt exceeds context window",
            "api_calls": 1,
        }

        response = _normalize_empty_agent_response(agent_result, "", history_len=60)

        assert "too long" in response
        assert "/compress" in response and "/new" in response


class TestNonempty400EnvelopeOverflowReply:
    """Failed turns that already carry the HTTP 400 envelope as ``final_response`` must still get
    the session-too-large rewrite (chat sanitizers would otherwise turn the envelope into a generic
    'provider failed' reply); every other failure with text keeps that text."""

    _ENVELOPE = 'HTTP 400: {"object":"error","model":"deepseek-v4-flash"}'

    def _failed(self, text):
        return {"final_response": text, "failed": True, "error": text, "api_calls": 1}

    def test_long_history_rewrites_envelope_to_session_too_large(self):
        response = _normalize_empty_agent_response(
            self._failed(self._ENVELOPE), self._ENVELOPE, history_len=138,
        )
        assert "too long" in response.lower()
        assert "/compress" in response
        assert self._ENVELOPE not in response

    @pytest.mark.parametrize("text", [
        "Billing or credits exhausted: HTTP 429: You exceeded your current quota",
        "API call failed after 3 retries: HTTP 429 rate limit exceeded",
        "HTTP 401: invalid authentication token",
    ])
    def test_non_overflow_failure_keeps_its_own_text(self, text):
        assert _normalize_empty_agent_response(self._failed(text), text, history_len=138) == text

    def test_curated_overflow_text_from_the_agent_survives(self):
        text = "Context compression timed out without reducing this conversation. No messages were dropped."
        result = {**self._failed(text), "compression_exhausted": True}
        assert _normalize_empty_agent_response(result, text, history_len=138) == text


class TestInterruptedTurnReason:
    """System stops surface a reasoned line; user steers stay silent (#84207)."""

    _SENTINEL = "Operation interrupted: waiting for model response (1.2s elapsed)."
    _SYSTEM_LINE = "Operation interrupted: system stop (gateway shutdown)."

    def _system(self, **overrides):
        return {
            "interrupted": True, "final_response": "", "api_calls": 2,
            "turn_exit_reason": "interrupted_by_system(gateway_shutdown)",
            "tool_interrupt_reason": "gateway shutdown",
            **overrides,
        }

    def test_system_interrupted_empty_response_gets_reason(self):
        response = _normalize_empty_agent_response(self._system(), "", history_len=5)
        assert response == self._SYSTEM_LINE

    def test_system_interrupted_sentinel_response_gets_reason(self):
        result = self._system(final_response=self._SENTINEL, error=self._SENTINEL)
        response = _normalize_empty_agent_response(result, self._SENTINEL, history_len=5)
        assert response == self._SYSTEM_LINE
        assert "waiting for model response" not in response

    def test_user_steer_interrupted_empty_response_stays_silent(self):
        result = {
            "interrupted": True, "final_response": "", "api_calls": 3,
            "turn_exit_reason": "interrupted_by_user",
            "tool_interrupt_reason": "explicit stop requested",
        }
        assert _normalize_empty_agent_response(result, "", history_len=5) == ""

    def test_user_stop_sentinel_response_is_silent_not_reasoned_prose(self):
        result = {
            "interrupted": True, "final_response": self._SENTINEL, "error": self._SENTINEL,
            "api_calls": 3, "turn_exit_reason": "interrupted_by_user",
            "tool_interrupt_reason": "explicit stop requested",
        }
        assert _normalize_empty_agent_response(result, self._SENTINEL, history_len=5) == ""

    def test_unknown_interrupted_empty_response_uses_canonical_line(self):
        result = {"interrupted": True, "final_response": "", "api_calls": 2}
        assert _normalize_empty_agent_response(result, "", history_len=5) == (
            "Operation interrupted: the turn stopped before a reason was recorded."
        )

    def test_system_interrupted_stale_retry_copy_gets_reason(self):
        stale = "Operation interrupted: retrying API call after error (retry 1/3)."
        result = self._system(final_response=stale, error=stale)
        response = _normalize_empty_agent_response(result, stale, history_len=5)
        assert response == self._SYSTEM_LINE
        assert "retrying API call" not in response

    def test_system_interrupted_partial_prose_stays_the_reply(self):
        """The cause is delivered beside it (test_interrupted_partial_delivery.py), not instead of it."""
        partial = "Here is the partial answer before the stop."
        result = self._system(final_response=partial, error=None)
        assert _normalize_empty_agent_response(result, partial, history_len=5) == partial

    def test_user_stop_during_retry_backoff_stays_silent(self):
        stale = "Operation interrupted during retry (connection reset, attempt 1/3)."
        result = {
            "interrupted": True, "final_response": stale, "error": stale,
            "api_calls": 2, "turn_exit_reason": "interrupted_by_user",
            "tool_interrupt_reason": "explicit stop requested",
        }
        assert _normalize_empty_agent_response(result, stale, history_len=5) == ""

    def test_system_stop_zero_api_calls_surfaces_reason(self):
        result = self._system(api_calls=0, final_response=self._SYSTEM_LINE, error=None)
        response = _normalize_empty_agent_response(result, self._SYSTEM_LINE, history_len=5)
        assert response == self._SYSTEM_LINE
        assert "interrupted before processing started" not in response

    def test_system_stop_zero_api_calls_empty_response_surfaces_reason(self):
        result = self._system(api_calls=0, error=None)
        assert _normalize_empty_agent_response(result, "", history_len=5) == self._SYSTEM_LINE

    def test_zero_call_lease_not_acquired_keeps_its_message(self):
        waited = (
            "Stopped waiting for another Hermes process on this session. "
            "Your message was not processed."
        )
        result = {
            "interrupted": True, "final_response": waited, "messages": [],
            "api_calls": 0, "completed": False,
        }
        assert _normalize_empty_agent_response(result, waited, history_len=5) == waited

    def test_zero_call_stopped_before_start_keeps_its_message(self):
        text = "Stopped before this turn started. Your message was not processed."
        result = {
            "interrupted": True, "final_response": text, "messages": [],
            "api_calls": 0, "completed": False,
        }
        assert _normalize_empty_agent_response(result, text, history_len=5) == text
