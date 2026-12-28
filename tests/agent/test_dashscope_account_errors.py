"""An overdue Alibaba account or a spent free quota is a billing problem, not a bad key or request."""

import httpx
import pytest
from openai import APIStatusError

from agent import auxiliary_error_policy as aux_errors
from agent.billing_links import build_billing_block
from agent.conversation_loop import _billing_failure_result
from agent.error_classifier import classify_api_error


def _refusal(status, code, message):
    body = {"code": code, "type": code, "message": message}
    request = httpx.Request("POST", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions")
    return APIStatusError(message, response=httpx.Response(status, json={"error": body}, request=request), body=body)


@pytest.mark.parametrize("provider,status,code,rotate,says", [
    ("alibaba", 403, "Arrearage", True, "overdue payment"),
    ("alibaba-cn", 400, "Arrearage", True, "overdue payment"),
    ("alibaba-coding-plan", 429, "PrepaidBillOverdue", True, "overdue payment"),
    ("alibaba", 403, "AllocationQuota.FreeTierOnly", False, "free quota for qwen3.8-max is used up"),
])
def test_account_wall_is_billing_and_says_what_to_pay_or_switch(provider, status, code, rotate, says):
    verdict = classify_api_error(_refusal(status, code, "Access denied."), provider=provider, model="qwen3.8-max")
    assert (verdict.reason.value, verdict.retryable, verdict.should_fallback) == ("billing", False, True)
    assert verdict.should_rotate_credential is rotate  # free quota is per model: the key keeps its other models
    result = _billing_failure_result(classified=verdict, summary="HTTP 403", messages=[], api_call_count=1,
                                     provider=provider, base_url="", model="qwen3.8-max")
    assert says in result["final_response"] and "key is fine" in result["final_response"]
    assert result["billing_block"]["billing_url"]


def test_free_quota_holds_back_one_model_and_an_overdue_account_the_provider():
    def label(code):
        error = _refusal(403, code, "Access denied.")
        return aux_errors.fallback_label(aux_errors.Failure(error, aux_errors.classify_attempt(error, "alibaba", model="qwen3.8-max")))
    assert label("AllocationQuota.FreeTierOnly") == aux_errors.MODEL_INCOMPATIBLE  # side tasks may still use qwen-plus
    assert label("Arrearage") == label("BudgetLimitExceeded") == aux_errors.PAYMENT_ERROR


@pytest.mark.parametrize("provider,base_url,portal", [
    ("alibaba", "https://dashscope.aliyuncs.com/compatible-mode/v1", "usercenter2.aliyun.com"),
    ("alibaba-cn", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "usercenter2-intl.console.alibabacloud.com"),
    ("custom", "https://coding-intl.dashscope.aliyuncs.com/v1", "usercenter2-intl.console.alibabacloud.com"),
    ("alibaba-cn", "", "usercenter2.aliyun.com"),
])
def test_billing_link_follows_the_region_of_the_endpoint(provider, base_url, portal):
    assert f"//{portal}/" in build_billing_block(provider=provider, base_url=base_url, model="m").billing_url


def test_other_dashscope_errors_keep_their_verdict():
    def reason(status, code):
        return classify_api_error(_refusal(status, code, "no"), provider="alibaba", model="m").reason.value
    assert (reason(401, "invalid_api_key"), reason(403, "access_denied")) == ("auth", "auth")
