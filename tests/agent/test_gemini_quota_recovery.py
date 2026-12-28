"""Model-local quotas on the current OpenAI-compatible Gemini transport."""
import time
from types import SimpleNamespace
import httpx
import pytest
from openai import RateLimitError, AuthenticationError
from agent.error_classifier import FailoverReason, classify_api_error
from agent.retry_utils import provider_retry_after_seconds
from agent.turn_recovery import compute_error_backoff
from agent.fallback_cooldown import _arm_rate_limit_cooldown
from agent import auxiliary_client as aux
from agent.auxiliary_rate_limit_backoff import rate_limit_wait

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
MODEL = "gemini-test-pro"

def quota_body(limit=250000, scope="model", delay="30s", message_delay="3.6787"):
    violation = {
        "quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_input_token_count",
        "quotaDimensions": {"model": MODEL, "location": "global"},
        "quotaValue": str(limit),
    }
    violations = [violation]
    if scope == "mixed":
        violations.append({"quotaMetric":"project_requests", "quotaDimensions":{"project":"test"}})
    if scope == "unknown":
        violation.pop("quotaDimensions")
    if scope == "malformed":
        violations[:] = ["not a violation"]
    details = [
        {"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":violations},
        {"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":delay},
    ]
    if scope == "text":
        details.pop(0)
    return {"error":{
        "code":429, "status":"RESOURCE_EXHAUSTED",
        "message":f"Quota exceeded for metric: generate_content_free_tier_input_token_count, limit: {limit}, model: {MODEL}. Please retry in {message_delay}s.",
        "details":details,
    }}

def error(body, header="2", status=429):
    response = httpx.Response(status, json=body,
        headers={} if header is None else {"Retry-After":header},
        request=httpx.Request("POST", BASE_URL + "/chat/completions"))
    cls = RateLimitError if status == 429 else AuthenticationError
    return cls("Gemini quota", response=response, body=body)

@pytest.mark.parametrize("scope", ["model","text","mixed","unknown","malformed"])
@pytest.mark.parametrize("limit", [0,250000])
def test_model_scope_requires_all_reported_violations(scope,limit):
    e=error(quota_body(limit=limit,scope=scope))
    verdict=classify_api_error(e,provider="gemini",model=MODEL,base_url=BASE_URL)
    if scope in {"model","text"}:
        assert verdict.reason == FailoverReason.upstream_rate_limit
        assert verdict.should_rotate_credential is False
        assert verdict.retryable is bool(limit)
        assert verdict.error_context["quota_zero"] is (limit==0)
        if limit:
            assert verdict.error_context["retry_after"] == 30
            assert verdict.error_context["reset_at"] >= time.time()+29
        else:
            assert "reset_at" not in verdict.error_context
    else:
        assert verdict.reason != FailoverReason.upstream_rate_limit
        assert "quota_scope" not in verdict.error_context

def test_unrelated_route_and_auth_denial_not_demoted():
    e=error(quota_body(limit=0))
    assert classify_api_error(e,provider="custom",model=MODEL,base_url="https://example.test/v1").reason != FailoverReason.upstream_rate_limit
    e=error(quota_body(limit=0),status=401)
    verdict=classify_api_error(e,provider="gemini",model=MODEL,base_url=BASE_URL)
    assert verdict.is_auth and verdict.should_rotate_credential
    assert "quota_scope" not in verdict.error_context

@pytest.mark.parametrize("delay,message_delay,header,expected",[
    ("3s","3.6787",None,3.6787), ("28.91s","28.91","2",28.91),
    ("3s","3","30",30.0), ({"seconds":"3","nanos":678700000},"3",None,3.6787),
    ("NaNs","25.57",None,25.57), ("-5s","27.86","NaN",27.86),
    ("750s","750",None,750.0),
])
def test_sdk_retryinfo_reaches_backoff_and_aux_rung(delay,message_delay,header,expected):
    e=error(quota_body(delay=delay,message_delay=message_delay),header=header)
    verdict=classify_api_error(e,provider="gemini",model=MODEL,base_url=BASE_URL)
    assert provider_retry_after_seconds(e) == pytest.approx(expected)
    assert verdict.error_context["retry_after"] == pytest.approx(expected)
    a=SimpleNamespace(provider="gemini",model=MODEL,base_url=BASE_URL, api_key="fixture",
        _emit_diagnostic_status=lambda *_:None,_buffer_diagnostic_status=lambda *_:None,
        _emit_diagnostic_wait=lambda *_:None,_client_log_context=lambda:"fixture")
    wait=compute_error_backoff(a,e,retry_count=1,max_retries=3,is_rate_limited=True,
        is_zai_coding_overload=False,base_url=BASE_URL,model=MODEL,error_context=verdict.error_context)
    assert wait == pytest.approx(expected)
    assert rate_limit_wait(e,1) == (pytest.approx(expected) if expected<=5 else None)

def test_same_provider_other_model_does_not_extend_primary_and_aux_quarantine_scopes():
    aux._reset_aux_unhealthy_cache()
    try:
        e=error(quota_body(delay="90s"))
        verdict=classify_api_error(e,provider="gemini",model=MODEL,base_url=BASE_URL)
        aux._quarantine_fallback_candidate("title","gemini","gemini",e,base_url=BASE_URL,
            reason="rate limit",model=MODEL,verdict=verdict)
        assert aux._is_provider_unhealthy("gemini",BASE_URL,MODEL)
        assert not aux._is_provider_unhealthy("gemini",BASE_URL,"gemini-other")
        assert not aux._is_provider_unhealthy("gemini",BASE_URL)
        a=SimpleNamespace(provider="gemini",model=MODEL,base_url=BASE_URL,_fallback_activated=False,
            _primary_runtime={"provider":"gemini","model":MODEL,"base_url":BASE_URL},_rate_limit_backoff_count=3)
        _arm_rate_limit_cooldown(a,verdict.reason,reset_at=verdict.error_context["reset_at"])
        deadline=a._rate_limited_until
        a.model="gemini-other";a._fallback_activated=True
        assert _arm_rate_limit_cooldown(a,verdict.reason,reset_at=time.time()+180)==None
        assert a._rate_limited_until==deadline
    finally:
        aux._reset_aux_unhealthy_cache()

@pytest.mark.parametrize("spelling",["RESOURCE_EXHAUSTED","RESOURCE EXHAUSTED","resource-exhausted"])
def test_nim_worker_capacity_does_not_rotate_credential_only_on_proven_route(spelling):
    e=error({"error":{"message":f"{spelling}: Worker local total request limit reached (32/32)"}})
    verdict=classify_api_error(e,provider="nvidia",model="model",base_url="https://integrate.api.nvidia.com/v1")
    assert verdict.reason==FailoverReason.overloaded and not verdict.should_rotate_credential
    unknown=classify_api_error(e,provider="custom",model="model",base_url="https://example.test")
    assert unknown.reason!=FailoverReason.overloaded

def test_explicit_billing_and_permission_refusals_keep_existing_policy():
    body=quota_body(limit=0)
    body["error"]["message"] += " Insufficient credits."
    assert classify_api_error(error(body),provider="gemini",model=MODEL,base_url=BASE_URL).reason != FailoverReason.upstream_rate_limit
    e=error({"error":{"message":"Worker local total request limit reached; account balance is too low"}})
    assert classify_api_error(e,provider="nvidia",model="model",base_url="https://integrate.api.nvidia.com/v1").reason != FailoverReason.overloaded

@pytest.mark.parametrize("limit,attempt,switch", [(250000,1,False),(250000,3,True),(0,1,True)])
def test_model_quota_current_turn_respects_bounded_retry_or_leaves_refused_model(limit,attempt,switch):
    from unittest.mock import MagicMock, patch
    from agent.turn_recovery import route_classified_error
    from agent.turn_retry_state import TurnRetryState
    e=error(quota_body(limit=limit,delay="3s"))
    verdict=classify_api_error(e,provider="gemini",model=MODEL,base_url=BASE_URL)
    a=MagicMock(provider="gemini",model=MODEL,base_url=BASE_URL)
    a._fallback_chain=[{"provider":"gemini","model":"gemini-other"}]
    a._fallback_index=0
    a._credential_pool=None
    a._try_activate_fallback.return_value=True
    with patch("agent.conversation_loop._arm_fallback_restart",return_value="system"):
        result=route_classified_error(a,e,verdict,TurnRetryState(),error_msg=str(e),
            error_context={"reset_at": verdict.error_context.get("reset_at")},
            recovered_with_pool=False, base_url=BASE_URL,model=MODEL,messages=[],
            api_messages=[],system_message="",active_system_prompt="",conversation_history=[],
            retry_count=attempt,max_retries=3,compression_attempts=0,max_compression_attempts=3,
            api_call_count=attempt,effective_task_id=None)
    if switch:
        a._try_activate_fallback.assert_called_once_with(reason=verdict.reason,reset_at=verdict.error_context.get("reset_at"))
        assert result.action=="break"
    else:
        a._try_activate_fallback.assert_not_called()
        assert result.action=="fallthrough"
