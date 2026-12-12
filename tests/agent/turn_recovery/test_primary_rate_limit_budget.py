"""Primary rate-limit retries driven by profile config and a scripted provider."""

import json
import time
from contextlib import closing
from itertools import pairwise
from threading import Event
from types import SimpleNamespace

import httpx
import pytest
from openai import APIStatusError, RateLimitError

import run_agent
from agent import (
    agent_runtime_helpers,
    context_compressor,
    error_classifier,
    fallback_cooldown,
    model_metadata,
    nous_rate_guard,
    provider_error_resets,
    turn_recovery,
)
from hermes_cli.config import load_config
from hermes_cli.fallback_config import get_fallback_chain
from run_agent import AIAgent

_EPOCH = 1_800_000_000
_PRIMARY = ("openrouter", "test/primary", "https://primary.invalid/v1")
_FALLBACK = ("custom", "test/fallback", "https://fallback.invalid/v1")
_BACKUP = ("custom", "test/backup", "https://backup.invalid/v1")
_NOUS = ("nous", "test/nous", "https://inference-api.nousresearch.com/v1")


class _Clock:
    elapsed = 0.0
    monotonic = staticmethod(time.monotonic)

    def time(self):
        return _EPOCH + self.elapsed

    def sleep(self, seconds):
        self.elapsed += seconds
        if self.elapsed > 120:
            pytest.fail("Retry wait exceeded the scripted turn's time limit")


def _provider_error(
    base_url, *, status=429, retry_after=None, headers=None,
    body_retry_after=None, message="Rate limit exceeded", **fields,
):
    headers = dict(headers or {})
    if retry_after is not None:
        headers["Retry-After"] = str(retry_after)
    if body_retry_after is not None:
        fields["retry_after"] = body_retry_after
    body = {"error": {"message": message, **fields}}
    response = httpx.Response(
        status, headers=headers, json=body,
        request=httpx.Request("POST", f"{base_url}/chat/completions"),
    )
    error_type = RateLimitError if status == 429 else APIStatusError
    return error_type(message, response=response, body=body)


@pytest.fixture
def run_turn(tmp_path, monkeypatch):
    home = tmp_path / "profiles" / "retry"
    home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))

    def unexpected_http(_transport, request):
        pytest.fail(f"Unexpected HTTP request: {request.method} {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", unexpected_http)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", unexpected_http)
    prewarmed = Event()
    prewarmed.set()
    monkeypatch.setattr(run_agent, "_openrouter_prewarm_done", prewarmed)
    # Keep out-of-band model discovery off the wire; it is not part of the turn's recovery policy.
    for module in (model_metadata, context_compressor):
        monkeypatch.setattr(module, "get_model_context_length", lambda *args, **kwargs: 128_000)
    monkeypatch.setattr(model_metadata, "fetch_endpoint_model_metadata", lambda *args, **kwargs: {})

    clock = _Clock()
    for module in (
        agent_runtime_helpers, error_classifier, fallback_cooldown,
        nous_rate_guard, provider_error_resets, turn_recovery,
    ):
        monkeypatch.setattr(module, "time", clock)

    def run(
        *, budget, failures, routes, waits, ceiling=3, switch_threshold=0,
        primary=_PRIMARY, fallbacks=(_FALLBACK, _BACKUP),
    ):
        settings = {"api_max_retries": ceiling}
        if budget is not None:
            settings["rate_limit_retry_before_fallback"] = budget
        provider, model, base_url = primary
        config = {
            "agent": settings,
            "model": {"default": model, "provider": provider, "base_url": base_url, "streaming": False},
            "compression": {"enabled": False},
            "fallback": {"min_switch_reset_seconds": switch_threshold},
            "fallback_providers": [
                {"provider": p, "model": m, "base_url": url}
                for p, m, url in fallbacks
            ],
        }
        (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
        switches = []

        def on_status(kind, message):
            if kind == "fallback":
                switches.append(str(message))

        with closing(AIAgent(
            provider=provider, model=model, base_url=base_url, api_key="fixture-key",
            fallback_model=get_fallback_chain(load_config()), enabled_toolsets=[],
            quiet_mode=True, skip_context_files=True, skip_memory=True,
            skip_background_review=True, cwd=str(home), status_callback=on_status,
        )) as agent:
            request_times = []

            def send(kwargs):
                index = len(request_times)
                route = (agent.provider, kwargs["model"], str(agent.base_url).rstrip("/"))
                if index >= len(routes):
                    pytest.fail(f"Unexpected extra request to {route}")
                if route != routes[index]:
                    pytest.fail(f"Request {index + 1} went to {route}; expected {routes[index]}")
                request_times.append(clock.time())
                if index < len(failures):
                    raise _provider_error(route[2], **failures[index])
                reply = SimpleNamespace(content=f"Answered by {kwargs['model']}", tool_calls=None)
                choice = SimpleNamespace(message=reply, finish_reason="stop")
                return SimpleNamespace(choices=[choice], model=kwargs["model"], usage=None)

            monkeypatch.setattr(agent, "_interruptible_api_call", send)
            result = agent.run_conversation("Hello")

        assert len(request_times) == len(routes)
        assert result["completed"] is True
        assert result["final_response"] == f"Answered by {routes[-1][1]}"
        for (old, new), expected in zip(pairwise(request_times), waits, strict=True):
            actual = new - old
            if expected:
                # The scheduler polls in slices, but must not resend before the provider's reset.
                assert expected <= actual < expected + 1
            else:
                assert actual == 0
        return switches

    return run


@pytest.mark.parametrize(
    ("budget", "ceiling", "threshold", "routes", "waits"),
    [
        pytest.param(None, 3, 0, (_PRIMARY, _FALLBACK), (0,), id="default-switches"),
        pytest.param(0, 3, 0, (_PRIMARY, _FALLBACK), (0,), id="zero-switches"),
        pytest.param(True, 3, 0, (_PRIMARY, _FALLBACK), (0,), id="boolean-is-not-a-count"),
        pytest.param(-1, 3, 0, (_PRIMARY, _FALLBACK), (0,), id="negative-is-not-a-count"),
        pytest.param(1, 3, 0, (_PRIMARY, _PRIMARY), (8,), id="one-retry-recovers"),
        pytest.param(1, 3, 0, (_PRIMARY, _PRIMARY, _FALLBACK), (8, 0), id="one-retry-then-switch"),
        pytest.param(2, 4, 0, (_PRIMARY, _PRIMARY, _PRIMARY, _FALLBACK), (8, 8, 0), id="two-retries-then-switch"),
        pytest.param(8, 1, 0, (_PRIMARY, _FALLBACK), (0,), id="ceiling-one-total-attempt"),
        pytest.param(8, 2, 0, (_PRIMARY, _PRIMARY, _FALLBACK), (8, 0), id="ceiling-two-total-attempts"),
        pytest.param(1, 3, 120, (_PRIMARY, _PRIMARY, _PRIMARY), (8, 8), id="existing-threshold-still-vetoes"),
    ],
)
def test_configured_retry_count_bounds_primary_attempts(run_turn, budget, ceiling, threshold, routes, waits):
    run_turn(
        budget=budget, ceiling=ceiling, switch_threshold=threshold,
        failures=[{"retry_after": 8}] * (len(routes) - 1), routes=routes, waits=waits,
    )


@pytest.mark.parametrize(
    ("failures", "routes", "waits"),
    [
        pytest.param(({"retry_after": 60},), (_PRIMARY, _PRIMARY), (60,), id="live-wait-cap-is-inclusive"),
        pytest.param(({"resets_at": _EPOCH + 11},), (_PRIMARY, _PRIMARY), (11,), id="payload-only-absolute-reset"),
        pytest.param(({},), (_PRIMARY, _FALLBACK), (0,), id="no-reset"),
        pytest.param(({"resets_at": _EPOCH},), (_PRIMARY, _FALLBACK), (0,), id="reset-not-in-future"),
        pytest.param(({"retry_after": 61},), (_PRIMARY, _FALLBACK), (0,), id="long-header-wait"),
        pytest.param(({"retry_after": 8, "resets_at": _EPOCH + 61},), (_PRIMARY, _FALLBACK), (0,),
                     id="short-header-does-not-override-long-reset"),
        pytest.param(({"retry_after": 61, "resets_at": _EPOCH + 8},), (_PRIMARY, _FALLBACK), (0,),
                     id="short-reset-does-not-override-long-header"),
        pytest.param(({"retry_after": 8, "headers": {"X-RateLimit-Reset": str(_EPOCH + 61)}},),
                     (_PRIMARY, _FALLBACK), (0,), id="short-retry-after-with-long-reset-header"),
        pytest.param(({"retry_after": 8, "headers": {"X-RateLimit-Reset": str(_EPOCH + 11)}},),
                     (_PRIMARY, _PRIMARY), (11,), id="wait-for-longer-reset-header"),
        pytest.param(({"retry_after": 8, "body_retry_after": 61},),
                     (_PRIMARY, _FALLBACK), (0,), id="short-header-with-long-body-retry-after"),
        pytest.param(({"retry_after": 8, "headers": {
            "x-ratelimit-remaining-requests": "0",
            "x-ratelimit-reset-requests": "8s",
            "x-ratelimit-remaining-tokens": "150000",
            "x-ratelimit-reset-tokens": "6m0s",
        }},), (_PRIMARY, _PRIMARY), (8,), id="healthy-token-bucket-does-not-block-retry"),
        pytest.param(({"headers": {
            "x-ratelimit-remaining-requests": "100",
            "x-ratelimit-reset-requests": "6m0s",
            "x-ratelimit-remaining-tokens": "0",
            "x-ratelimit-reset-tokens": "8s",
        }},), (_PRIMARY, _PRIMARY), (8,), id="healthy-request-bucket-does-not-mask-token-reset"),
        pytest.param(({"type": "tokens", "code": "rate_limit_exceeded",
                       "message": "Rate limit reached: 100 remaining, 1000 requested.",
                       "headers": {"x-ratelimit-remaining-tokens": "100", "x-ratelimit-reset-tokens": "8s"}},),
                     (_PRIMARY, _PRIMARY), (8,), id="named-token-limit-can-have-positive-balance"),
        pytest.param(({"message": "Rate limit reached on tokens per min (TPM): 100 remaining, 1000 requested.",
                       "headers": {"x-ratelimit-remaining-tokens": "100", "x-ratelimit-reset-tokens": "8s"}},),
                     (_PRIMARY, _PRIMARY), (8,), id="named-tpm-refusal-without-structured-type"),
        pytest.param(({"type": "tokens", "retry_after": 8,
                       "headers": {"x-ratelimit-remaining-tokens": "100", "x-ratelimit-reset-tokens": "61s"}},),
                     (_PRIMARY, _FALLBACK), (0,), id="named-token-limit-still-obeys-wait-cap"),
        pytest.param(({"headers": {"x-ratelimit-remaining-tokens": "100", "x-ratelimit-reset-tokens": "8s"}},),
                     (_PRIMARY, _FALLBACK), (0,), id="positive-token-balance-without-token-refusal"),
        pytest.param(({"retry_after": 8, "code": "terminal_quota_exhausted"},), (_PRIMARY, _FALLBACK), (0,),
                     id="terminal-quota-with-short-signal"),
        pytest.param(({"status": 402, "retry_after": 8, "message": "Insufficient credits"},),
                     (_PRIMARY, _FALLBACK), (0,), id="billing-with-short-signal"),
        pytest.param(({"retry_after": 8, "message": "Hard billing limit reached for this key"},),
                     (_PRIMARY, _FALLBACK), (0,), id="hard-billing-429-with-short-signal"),
        pytest.param(({"retry_after": 8, "message": "Provider returned error",
                       "metadata": {"provider_name": "Upstream"}},),
                     (_PRIMARY, _FALLBACK), (0,), id="upstream-with-short-signal"),
        pytest.param(({}, {"retry_after": 8}), (_PRIMARY, _FALLBACK, _BACKUP), (0, 0), id="primary-only"),
    ],
)
def test_only_short_transient_primary_throttles_wait_before_switch(run_turn, failures, routes, waits):
    run_turn(budget=1, failures=failures, routes=routes, waits=waits)


@pytest.mark.parametrize("budget", [0, 1])
def test_named_nous_exhausted_bucket_switches_with_rate_limit_cooldown(run_turn, budget):
    switches = run_turn(
        budget=budget, primary=_NOUS, routes=(_NOUS, _FALLBACK), waits=(0,),
        failures=({"retry_after": 60, "headers": {
            "x-ratelimit-remaining-requests-1h": "0",
            "x-ratelimit-reset-requests-1h": "60",
        }},),
    )
    (notice,) = switches
    assert "(rate limit:" in notice
    assert "Primary retry eligible in" in notice


@pytest.mark.parametrize("fallback", [_PRIMARY, _NOUS], ids=["same-route", "missing-nous-login"])
def test_unusable_fallback_keeps_ordinary_retry_timing(run_turn, fallback):
    assert not run_turn(
        budget=1, fallbacks=(fallback,), routes=(_PRIMARY, _PRIMARY), waits=(0,),
        failures=({"resets_at": _EPOCH + 11},),
    )


@pytest.mark.parametrize(
    ("failures", "routes", "waits"),
    [
        pytest.param(
            ({"resets_at": _EPOCH + 8}, {"retry_after": 20}, {"retry_after": 20}),
            (_PRIMARY, _PRIMARY, _PRIMARY, _FALLBACK), (8, 20, 0),
            id="veto-waits-without-spending-count",
        ),
        pytest.param(
            ({"retry_after": 20}, {"resets_in_seconds": 8}),
            (_PRIMARY, _PRIMARY, _PRIMARY), (20, 8),
            id="veto-still-waits-after-count-is-spent",
        ),
    ],
)
def test_threshold_veto_waits_independently_of_retry_count(run_turn, failures, routes, waits):
    run_turn(budget=1, ceiling=4, switch_threshold=10, failures=failures, routes=routes, waits=waits)
