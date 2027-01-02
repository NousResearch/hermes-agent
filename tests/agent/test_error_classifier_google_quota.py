"""Google answers a minute throttle, a spent day, a model the plan leaves out and a spending cap with the same 429 and
the same "Please retry in 33s". Only the first clears that way (bodies as AI Studio sends them)."""

import time

import httpx
import openai
import pytest

from agent.agent_runtime_helpers import extract_api_error_context
from agent.credential_pool_model_cooldowns import pool_failure_reason
from agent.error_classifier import FailoverReason, classify_api_error
from agent.turn_recovery import _pool_error_context, _stamp_limit_reset

_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
_QUOTA = "You exceeded your current quota, please check your plan and billing details. Please retry in 33.6s."
_CAP = "Your project has exceeded its monthly spending cap."


def _google_429(message, quota_id=None, value="20"):
    limit = {"quotaValue": value} if value else {}
    details = [{"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{
        "quotaId": quota_id, **limit, "quotaDimensions": {"model": "gemini-3-pro", "location": "global"}}]},
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "33s"}] if quota_id else []
    body = [{"error": {"code": 429, "message": message, "status": "RESOURCE_EXHAUSTED", "details": details}}]
    response = httpx.Response(429, json=body, request=httpx.Request("POST", _URL))
    return openai.RateLimitError(f"Error code: 429 - {body}", response=response, body=body)


@pytest.mark.parametrize("error, reason, retryable, bench", [
    (_google_429(_QUOTA, "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"), "rate_limit", True, "rate_limit"),
    (_google_429("Resource has been exhausted (e.g. check quota)."), "rate_limit", True, "rate_limit"),
    # One model only: the key keeps serving the others.
    (_google_429(_QUOTA, "GenerateRequestsPerMinutePerProjectPerModel-FreeTier", "0"), "model_entitlement", False, "usage_window"),
    (_google_429(_QUOTA + " limit: 0, model: gemini-3-pro", "GenerateRequestsPerDayPerProjectPerModel-FreeTier", None),
     "model_entitlement", False, "usage_window"),  # a zero that Google left out of the details
    (_google_429(_QUOTA, "GenerateRequestsPerDayPerProjectPerModel-FreeTier"), "rate_limit", False, "usage_window"),
    # Every model of the project.
    (_google_429(_CAP), "billing", False, "billing"),
], ids=["minute", "bare", "no-allowance", "no-allowance-unstated", "day", "spending-cap"])
def test_google_429_is_retried_only_when_waiting_helps(error, reason, retryable, bench):
    verdict = classify_api_error(error, provider="gemini", model="gemini-3-pro")
    context = _pool_error_context(None, verdict, extract_api_error_context(error))
    assert (verdict.reason, verdict.retryable, verdict.should_fallback) == (FailoverReason(reason), retryable, True)
    assert pool_failure_reason(verdict.reason, context, verdict.billing_unverified) == bench


def test_spent_daily_quota_reopens_at_midnight_pacific_not_in_33_seconds(monkeypatch):
    """For the key pool, and for whoever schedules the next attempt (Kanban, subagents) from the turn's result."""
    now = 1798603200.0  # 2026-12-30 04:00 UTC, 20:00 in California
    monkeypatch.setattr(time, "time", lambda: now)
    error = _google_429(_QUOTA, "GenerateRequestsPerDayPerProjectPerModel-FreeTier")
    verdict, result = classify_api_error(error, provider="gemini", model="gemini-3-pro"), {"final_response": ""}
    _stamp_limit_reset(result, None, error, verdict)
    context = _pool_error_context(None, verdict, extract_api_error_context(error))
    assert context["reset_at"] == result["failure_resets_at"] == now + 4 * 3600
