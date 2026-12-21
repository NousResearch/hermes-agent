"""A provider error-classifier hook that declines fallback (``hook_declines_fallback``) must veto the
early client-error fallback too, not only eager fallback and retry exhaustion: a spent image shrink or a
spent reasoning-disable retry used to call ``_try_activate_fallback`` regardless of the opt-out."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.error_classifier import ClassifiedError, FailoverReason


class _FakeApiError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(f"Error code: {status_code} - {message}")
        self.status_code = status_code
        self.message = message
        self.body = {"error": {"message": message, "type": "invalid_request_error"}}


class _Agent:
    log_prefix = ""
    verbose = False
    provider = "custom"
    model = "chat-only"
    base_url = "http://relay.example/v1"
    _fallback_chain = [object()]
    _fallback_index = 0
    _credential_pool = None

    def __init__(self):
        self.activated: list[object] = []

    def _has_pending_fallback(self):
        return True

    def _try_activate_fallback(self, **kwargs):
        self.activated.append(kwargs.get("reason"))
        return True

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def _settle(reason: FailoverReason, *, declines: bool):
    from agent.route_verdicts import route_visit
    from agent.turn_api_error import settle_unrecovered_error

    agent = _Agent()
    err = _FakeApiError(400, "rejected")
    classified = ClassifiedError(
        reason=reason, status_code=400, provider="custom", model=agent.model, message="rejected",
        retryable=True, should_fallback=not declines,
        error_context={"hook_declines_fallback": True} if declines else {},
    )
    retry = SimpleNamespace(
        # Both "spent" rungs are armed; only the one matching ``reason`` applies.
        image_shrink_retry_attempted=True, reasoning_mandatory_retry_visit=route_visit(agent),
        provider_stale_refresh_attempted=True, primary_recovery_attempted=False,
        restart_with_redirected_messages=False,
    )
    terminal = {"final_response": None, "terminal": True}
    with patch("agent.conversation_loop._credential_refresh_profile", lambda a: None), patch(
        "agent.conversation_loop._arm_fallback_restart", lambda agent, msgs, prompt, retry: prompt
    ), patch("agent.turn_api_error.settle_delivered_partial", lambda *a, **k: False), patch(
        "agent.turn_api_error.nonretryable_client_error_result", lambda *a, **k: terminal
    ), patch("agent.fallback_cooldown._mark_entitlement_rejected_model", lambda *a, **k: None):
        verdict = settle_unrecovered_error(
            agent, api_error=err, classified=classified, _retry=retry, status_code=400, error_msg=str(err),
            is_context_length_error=False, is_rate_limited=False, _is_zai_coding_overload=False,
            _provider="custom", _base="http://relay.example/v1", _model=agent.model, messages=[],
            api_messages=[], api_kwargs={}, active_system_prompt="", conversation_history=None,
            approx_tokens=10, retry_count=0, max_retries=3, compression_attempts=0, api_call_count=1,
        )
    return agent, verdict


@pytest.mark.parametrize("reason", [FailoverReason.image_too_large, FailoverReason.reasoning_mandatory])
def test_spent_retry_rung_honors_hook_fallback_opt_out(reason):
    agent, verdict = _settle(reason, declines=True)
    assert agent.activated == []
    assert verdict.action == "return"


@pytest.mark.parametrize("reason", [FailoverReason.image_too_large, FailoverReason.reasoning_mandatory])
def test_spent_retry_rung_still_falls_back_without_opt_out(reason):
    agent, verdict = _settle(reason, declines=False)
    assert agent.activated == [reason]
    assert verdict.action == "break"
