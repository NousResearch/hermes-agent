"""``fallback.rate_limit_retries``: a rate-limited primary is asked again at its reset, then the chain takes over.

Real ``AIAgent.run_conversation``, profile config and ``openai`` errors; only the wire call and the wait itself are
replaced. A turn reads back as one list: the model of every request, and the seconds waited before a retry.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import httpx
import openai
import pytest

from run_agent import AIAgent

# OpenAI's token limit: no Retry-After, and the request bucket that refused nothing is listed first.
_TPM = "Rate limit reached for m on tokens per min (TPM): Limit 30000, Used 29900, Requested 1000. Please try again in {}."
_TPM_HEADERS = {"x-ratelimit-remaining-requests": "9999", "x-ratelimit-reset-requests": "6m0s",
                "x-ratelimit-remaining-tokens": "100", "x-ratelimit-reset-tokens": "59s"}
# Google's spent daily quota: it reopens at midnight Pacific and still says "retry in 33.6s".
_SPENT_DAY = [{"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [
    {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier", "quotaValue": "20"}]}]


def _429(message: str = "Rate limit exceeded", *, headers: dict | None = None, **fields) -> openai.RateLimitError:
    body = {"error": {"message": message, **fields}}
    response = httpx.Response(429, headers=headers, json=body, request=httpx.Request("POST", "https://primary.invalid/v1"))
    return openai.RateLimitError(f"Error code: 429 - {body}", response=response, body=body)


def _retry_after(seconds: int, message: str = "Rate limit exceeded", **fields) -> openai.RateLimitError:
    return _429(message, headers={"Retry-After": str(seconds)}, **fields)


def _failed_response(delay: str) -> SimpleNamespace:
    """The Responses API's 429: an HTTP 200 whose ``response.failed`` names the limit."""
    return SimpleNamespace(status="failed", output=[], output_text="", usage=None, model="primary",
                           error={"code": "rate_limit_exceeded", "message": _TPM.format(delay)})


def _answer(api_mode: str) -> SimpleNamespace:
    if api_mode == "codex_responses":
        content = [SimpleNamespace(type="output_text", text="ok")]
        return SimpleNamespace(status="completed", output=[SimpleNamespace(type="message", content=content)],
                               usage=None, model="m", error=None)
    message = SimpleNamespace(content="ok", tool_calls=None, reasoning=None, reasoning_content=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], model="m", usage=None)


@pytest.fixture
def run_turn(hermes_home, monkeypatch):
    monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda **_: [])
    monkeypatch.setattr("agent.model_metadata.get_model_context_length", lambda *_a, **_k: 200_000)

    def run(failures, *, api_mode="chat_completions", chain=None, **fallback):
        hermes_home.write_config({"fallback": fallback})
        turn = []

        def wait(_agent, seconds, *_a, **_k):
            turn.append(round(seconds))

        monkeypatch.setattr("agent.turn_api_error.interruptible_backoff_sleep", wait)
        monkeypatch.setattr("agent.turn_interrupt_exit.interruptible_backoff_sleep", wait)
        agent = AIAgent(
            provider="custom", model="primary", base_url="https://primary.invalid/v1", api_key="k", api_mode=api_mode,
            quiet_mode=True, skip_context_files=True, skip_memory=True,
            fallback_model=chain or [{"provider": "custom", "model": name, "base_url": f"https://{name}.invalid/v1",
                                      "api_key": "k"} for name in ("backup", "spare")],
        )
        answers = iter(failures)

        def send(_api_kwargs, **_):
            turn.append(agent.model)
            failure = next(answers, None)
            if isinstance(failure, Exception):
                raise failure
            return failure or _answer(agent.api_mode)

        monkeypatch.setattr(agent, "_interruptible_api_call", send)
        monkeypatch.setattr(agent, "_interruptible_streaming_api_call", send)
        result = agent.run_conversation("hello")
        return turn, result["completed"]

    return run


def test_without_the_setting_the_first_rate_limit_switches(run_turn):
    assert run_turn([_retry_after(8)]) == (["primary", "backup"], True)


@pytest.mark.parametrize(("retries", "failures", "expected"), [
    pytest.param(1, [_retry_after(8)], ["primary", 8, "primary"], id="primary-answers-at-its-reset"),
    pytest.param(1, [_retry_after(8)] * 2, ["primary", 8, "primary", "backup"], id="then-the-fallback"),
    pytest.param(9, [_retry_after(8)] * 3, ["primary", 8, "primary", 8, "primary", "backup"], id="api-max-retries-caps-it"),
    # The reset decides, whatever the error calls itself and wherever it says when.
    pytest.param(1, [_429(resets_in_seconds=30, type="usage_limit_reached")], ["primary", 30, "primary"], id="body-reset"),
    pytest.param(1, [_429(_TPM.format("8s"), headers=_TPM_HEADERS)], ["primary", 8, "primary"], id="healthy-bucket"),
    pytest.param(1, [_429(_TPM.format("20ms"), headers=_TPM_HEADERS)], ["primary", 1, "primary"], id="already-open"),
    pytest.param(1, [_retry_after(20, resets_in_seconds=8)], ["primary", 20, "primary"], id="later-of-two-resets"),
    pytest.param(1, [_retry_after(8, resets_in_seconds=61)], ["primary", "backup"], id="too-long"),
    pytest.param(1, [_429()], ["primary", "backup"], id="no-reset"),
    # A short wait is named but does not help, or another provider than the primary refused.
    pytest.param(1, [_429("Quota exceeded. Please retry in 33.6s.", status="RESOURCE_EXHAUSTED", details=_SPENT_DAY)],
                 ["primary", "backup"], id="spent-day"),
    pytest.param(1, [_retry_after(8, "Provider returned error", metadata={"provider_name": "Upstream"})],
                 ["primary", "backup"], id="openrouter-upstream"),
    pytest.param(1, [_429(), _retry_after(8)], ["primary", "backup", "spare"], id="only-the-primary"),
])
def test_rate_limited_primary_is_asked_again_before_the_switch(run_turn, retries, failures, expected):
    assert run_turn(failures, rate_limit_retries=retries) == (expected, True)


def test_a_limit_inside_a_failed_response_leaves_the_primary_its_retry(run_turn):
    """The Responses API reports a limit as HTTP 200 ``response.failed``, which switches at a second site."""
    def turn(failures, retries):
        return run_turn(failures, api_mode="codex_responses", rate_limit_retries=retries)

    assert turn([_failed_response("8s")], 0) == (["primary", "backup"], True)
    assert turn([_failed_response("8s")], 1) == (["primary", 8, "primary"], True)
    assert turn([_failed_response("8s")] * 2, 1) == (["primary", 8, "primary", "backup"], True)
    assert turn([_failed_response("6m0s")], 1) == (["primary", "backup"], True)


def test_a_chain_with_only_benched_credentials_still_waits_for_the_primary(run_turn, hermes_home):
    """Nothing in the chain can answer, so the primary's reset is the turn's only way to an answer. The ordinary
    backoff does not read a reset that only the body names, and is out of attempts before these 20 s are over."""
    (hermes_home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"openrouter": [{
        "id": "spent", "label": "spent", "auth_type": "api_key", "priority": 0, "source": "manual", "access_token": "k",
        "last_status": "exhausted", "last_status_at": time.time(), "last_error_code": 429,
        "last_error_reset_at": time.time() + 30_995,
    }]}}), encoding="utf-8")
    chain = [{"provider": "openrouter", "model": "backup"}]
    limited = _429(resets_in_seconds=20)

    assert run_turn([limited], chain=chain, rate_limit_retries=1) == (["primary", 20, "primary"], True)
    # Still limited: the chain is tried and refused, and the turn goes on with the ordinary backoff.
    assert run_turn([limited] * 2, chain=chain, rate_limit_retries=1) == (
        ["primary", 20, "primary", 0, "primary"], True)


def test_the_switch_threshold_still_applies_after_the_last_retry(run_turn):
    """``min_switch_reset_seconds`` means "never switch while the reset is near"; a retry count does not lift it."""
    assert run_turn([_retry_after(8)] * 3, rate_limit_retries=1, min_switch_reset_seconds=60) == (
        ["primary", 8, "primary", 8, "primary"], False)
