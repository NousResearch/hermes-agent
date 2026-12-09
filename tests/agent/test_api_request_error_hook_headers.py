"""api_request_error hook payload: allowlisted response headers of the failed HTTP response (fail-open)."""
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.api_request_hooks import ApiRequestHooksMixin, extract_error_response_headers

SECRET = "sk-ant...CRET"  # placeholder, not a real key


def _err(headers):
    return SimpleNamespace(response=SimpleNamespace(headers=headers))


def test_headers_allowlist_drops_secrets_and_unknowns():
    out = extract_error_response_headers(_err({
        "Request-Id": "req_123", "Retry-After": "5", "x-should-retry": "true", "CF-Ray": "abc-LHR",
        "Date": "Tue, 24 Nov 2026 00:00:00 GMT", "anthropic-ratelimit-requests-remaining": "0",
        "Anthropic-RateLimit-Unified-Reset": "1700000000",
        "authorization": f"Bearer {SECRET}", "x-api-key": SECRET, "Set-Cookie": "a=b", "cookie": "c=d",
        "content-type": "application/json", "server": "cloudflare",
    }))
    assert out == {
        "request-id": "req_123", "retry-after": "5", "x-should-retry": "true", "cf-ray": "abc-LHR",
        "date": "Tue, 24 Nov 2026 00:00:00 GMT", "anthropic-ratelimit-requests-remaining": "0",
        "anthropic-ratelimit-unified-reset": "1700000000",
    }
    assert SECRET not in repr(out)


def test_header_values_truncated_to_200():
    out = extract_error_response_headers(_err({"request-id": "x" * 500}))
    assert out == {"request-id": "x" * 200}


def test_real_httpx_headers_object():
    httpx = pytest.importorskip("httpx")
    resp = httpx.Response(429, headers={"request-id": "req_9", "x-api-key": SECRET})
    assert extract_error_response_headers(SimpleNamespace(response=resp)) == {"request-id": "req_9"}


def test_anthropic_sdk_error_exposes_headers():
    anthropic = pytest.importorskip("anthropic")
    httpx = pytest.importorskip("httpx")
    resp = httpx.Response(
        429, headers={"retry-after": "7", "authorization": SECRET},
        request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"),
    )
    err = anthropic.RateLimitError("Error", response=resp, body=None)
    assert extract_error_response_headers(err) == {"retry-after": "7"}


class _ExplodingHeaders:
    def items(self):
        raise RuntimeError("boom")


@pytest.mark.parametrize("error", [
    None, ValueError("x"), SimpleNamespace(response=None), SimpleNamespace(response=SimpleNamespace()),
    SimpleNamespace(response=SimpleNamespace(headers=42)), _err(_ExplodingHeaders()), _err({}),
    _err({"authorization": SECRET}),
])
def test_headers_fail_open_on_weird_errors(error):
    assert extract_error_response_headers(error) is None


def test_headers_fail_open_when_attribute_access_raises():
    class Bad:
        @property
        def response(self):
            raise RuntimeError("boom")

    assert extract_error_response_headers(Bad()) is None


def _hook_agent():
    agent = SimpleNamespace(
        session_id="s", platform="cli", model="m", provider="anthropic", base_url="u", api_mode="anthropic_messages",
    )
    agent._api_request_payload_for_hook = lambda kwargs: {}
    return agent


def _call(agent, **extra):
    ApiRequestHooksMixin._invoke_api_request_error_hook(
        agent, task_id="t", turn_id="u", api_request_id="r", api_call_count=1, api_start_time=0.0,
        api_kwargs=None, error_type="RateLimitError", error_message="Error", status_code=429, **extra,
    )


def test_hook_payload_forwards_response_headers_and_defaults_to_none():
    agent = _hook_agent()
    with patch("hermes_cli.lifecycle.has_hook", return_value=True), \
            patch("hermes_cli.lifecycle.invoke_hook") as invoke:
        _call(agent, response_headers={"request-id": "req_1"})
        assert invoke.call_args.kwargs["response_headers"] == {"request-id": "req_1"}
        _call(agent)  # existing callers that omit it
        assert invoke.call_args.kwargs["response_headers"] is None


class _StopAfterHook(Exception):
    pass


def test_handle_api_error_passes_response_headers_to_hook():
    from agent.turn_api_error import handle_api_error

    error = type("_RateLimit", (Exception,), {"status_code": 429})("slow down")
    error.response = SimpleNamespace(headers={
        "Retry-After": "9", "anthropic-ratelimit-requests-remaining": "0", "authorization": SECRET,
    })
    agent = SimpleNamespace(
        thinking_callback=None, provider="anthropic", model="m", base_url="", api_key=None,
        _extract_api_error_context=lambda e: {}, _invoke_api_request_error_hook=MagicMock(),
    )
    with patch("agent.turn_api_error.recover_before_classification", return_value=(False, "")), \
            patch("agent.interpreter_shutdown.interpreter_shutting_down", return_value=False), \
            patch("agent.turn_api_error.recover_after_classification", side_effect=_StopAfterHook):
        with pytest.raises(_StopAfterHook):
            handle_api_error(
                agent, api_error=error, _retry=None, thinking_spinner=None, messages=[], api_messages=[],
                api_kwargs={}, system_message="", active_system_prompt="", conversation_history=[],
                approx_tokens=0, retry_count=0, max_retries=1, compression_attempts=0, max_compression_attempts=1,
                api_call_count=1, api_request_id="r", api_start_time=0.0, effective_task_id="t", turn_id="u")
    agent._invoke_api_request_error_hook.assert_called_once()
    kw = agent._invoke_api_request_error_hook.call_args.kwargs
    assert kw["response_headers"] == {"retry-after": "9", "anthropic-ratelimit-requests-remaining": "0"}
    assert kw["status_code"] == 429
