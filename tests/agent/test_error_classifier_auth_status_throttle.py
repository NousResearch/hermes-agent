"""A throttle a gateway answers with an auth status (401/403) is a rate limit, not a rejected key."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import openai
import pytest

from agent.agent_runtime_helpers import recover_with_credential_pool
from agent.compaction.policy import stated_window
from agent.credential_auth_recovery import key_was_judged
from agent.credential_pool import load_pool
from agent.credential_pool.entries import _exhausted_until
from agent.credential_pool_errors import TRANSIENT_BACKOFF_SECONDS
from agent.error_classifier import FailoverReason, classify_api_error


def _classify(status: int, error: dict, provider: str = "custom"):
    response = httpx.Response(status, json={"error": error}, request=httpx.Request("POST", "http://gw/v1"))
    exc = openai.OpenAI(api_key="x", base_url="http://gw/v1")._make_status_error_from_response(response)
    return classify_api_error(exc, provider=provider, model="m")


@pytest.mark.parametrize("status", [401, 403])
@pytest.mark.parametrize("error", [
    {"message": "Rate limit burst, slow down", "type": "rate_limit_error", "code": "rate_limit_exceeded"},
    {"message": "slow down", "type": "rate_limit_error", "code": 1302},
    {"message": "Your account has reached its usage limit. Please try again later.", "code": "usage_limit_reached"},
])
def test_limit_named_by_code_or_type_is_retried_without_judging_the_key(status, error):
    result = _classify(status, error)
    assert (result.reason, result.retryable) == (FailoverReason.rate_limit, True)
    assert not key_was_judged(result)  # no forced OAuth refresh for a key that was never refused


def test_overload_named_as_a_throttle_on_a_401_does_not_refresh_the_login():
    result = _classify(401, {"message": "Service temporarily overloaded", "code": "rate_limit_exceeded"})
    assert result.reason is FailoverReason.overloaded
    assert not key_was_judged(result)


@pytest.mark.parametrize("status", [401, 403])
def test_throttled_key_gets_the_short_429_bench(status, tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    rows = [{"id": f"k{i}", "label": f"k{i}", "auth_type": "api_key", "priority": i, "source": "manual",
             "access_token": f"key-{i}-abcdefgh"} for i in range(2)]
    (tmp_path / "auth.json").write_text(json.dumps(
        {"version": 1, "providers": {}, "credential_pool": {"openrouter": rows}}))
    pool = load_pool("openrouter")
    agent = SimpleNamespace(
        _credential_pool=pool, provider="openrouter", requested_provider="openrouter", base_url="", model="m",
        api_key="key-0-abcdefgh", _credential_pool_entry_id="k0", _swap_credential=lambda entry: True)
    context = {"reason": "rate_limit_exceeded", "message": "slow down"}
    assert recover_with_credential_pool(
        agent, status_code=status, has_retried_429=True, error_context=context,
        classified_reason=_classify(status, {"message": "slow down", "code": "rate_limit_exceeded"}).reason)[0]
    benched = next(e for e in pool.entries() if e.id == "k0")
    assert benched.last_status == "exhausted"
    assert _exhausted_until(benched) - benched.last_status_at == TRANSIENT_BACKOFF_SECONDS[0]


@pytest.mark.parametrize("status", [401, 403])
@pytest.mark.parametrize("error", [
    {"message": "Incorrect API key provided", "type": "invalid_request_error", "code": "invalid_api_key"},
    {"message": "This key has no rate limit tier; access denied", "code": "access_denied"},  # wording is no proof
])
def test_refused_key_stays_auth(status, error):
    result = _classify(status, error)
    assert (result.reason, result.retryable) == (FailoverReason.auth, False)
    assert key_was_judged(result)


@pytest.mark.parametrize(("error", "reason"), [
    ({"message": "Access denied for this model", "type": "permission_error", "code": "rate_limit_exceeded"},
     FailoverReason.provider_policy_blocked),
    ({"message": "Insufficient credits", "type": "rate_limit_error"}, FailoverReason.billing),
])
def test_specific_403_causes_outrank_the_throttle_code(error, reason):
    assert _classify(403, error).reason is reason


@pytest.mark.parametrize(("message", "window"), [
    ("k3-256k supports only 256K context.", 262_144), ("kimi-next supports only 1M context.", 1_048_576)])
def test_window_named_on_a_401_compacts_without_judging_the_key(message, window):
    """Kimi answers a conversation too long for the selected model with 401."""
    result = _classify(401, {"message": message, "type": "invalid_authentication_error"}, "kimi-coding")
    assert (result.reason, result.should_compress, result.retryable) == (FailoverReason.context_overflow, True, True)
    assert not key_was_judged(result)
    assert stated_window(message) == window
