"""OpenRouter ``service_tier: "flex"``: tier word, route gate, per-model endpoint lookup, request body,
served-tier cost and capacity-error classification. Mocked HTTP only, never a real key."""

import io
import json
from decimal import Decimal
from types import SimpleNamespace

import pytest

from agent.fast_mode import SERVICE_TIER_WORDS, STATIC_TIERS, parse_service_tier, service_tier_word
from agent.usage_pricing import CanonicalUsage, estimate_usage_cost, with_served_service_tier
from hermes_cli import models, models_reasoning_caps as caps

MODEL = "thinkingmachines/inkling-2-small"
OR_URL = "https://openrouter.ai/api/v1"


def _endpoints(*tiers):
    return json.dumps({"data": {"id": MODEL, "endpoints": [{"tag": f"p{i}", "service_tier": t}
                                                           for i, t in enumerate(tiers)]}}).encode()


@pytest.fixture
def endpoints_http(monkeypatch):
    """Patch the catalog opener; ``calls`` records URLs, ``state['body']`` is the response (or an Exception)."""
    state = {"body": _endpoints("flex", None, "priority"), "calls": []}

    def opener(req, *, timeout, **_kw):
        state["calls"].append(req.full_url)
        if isinstance(state["body"], Exception):
            raise state["body"]
        return io.BytesIO(state["body"])

    monkeypatch.setattr(models, "_urlopen_model_catalog_request", opener)
    monkeypatch.setattr(caps, "_flex_memo", {})
    monkeypatch.setattr(caps, "_flex_failed_at", {})
    monkeypatch.setattr(models, "_flex_unknown_logged", set())
    return state


def test_flex_is_a_static_tier_word_that_is_never_fast():
    assert parse_service_tier("flex") == "flex" and parse_service_tier("FLEX") == "flex"
    assert SERVICE_TIER_WORDS["flex"] == "flex" and "flex" in STATIC_TIERS
    assert service_tier_word("flex") == "flex" and service_tier_word("priority") == "fast"
    assert parse_service_tier("fast") == "priority"  # unchanged


def test_flex_gate_allows_only_an_explicit_openrouter_route(endpoints_http):
    assert models.resolve_fast_mode_overrides(MODEL, provider="openrouter", base_url=OR_URL, tier="flex") == {
        "service_tier": "flex"}
    assert models.resolve_fast_mode_overrides(MODEL, provider="openrouter", tier="flex") == {"service_tier": "flex"}
    for provider, base_url in (("openai", "https://api.openai.com/v1"), ("openai-codex", "https://chatgpt.com/backend-api/codex"),
                               ("anthropic", "https://api.anthropic.com"), ("bedrock", None), ("custom", "http://localhost:8080/v1"),
                               ("nous", "https://inference-api.nousresearch.com/v1"), ("openrouter", "https://proxy.example/v1"),
                               (None, None)):
        assert models.resolve_fast_mode_overrides(MODEL, provider=provider, base_url=base_url, tier="flex") is None, provider
    # Flex is its own branch: the fast-mode gate and the other tiers stay as they were.
    assert models.resolve_fast_mode_overrides(MODEL, provider="openrouter", base_url=OR_URL) is None
    assert not models.model_supports_fast_mode(MODEL)
    assert models.resolve_fast_mode_overrides("gpt-6-sol", provider="openai", base_url="https://api.openai.com/v1") == {
        "service_tier": "priority"}


def test_flex_requires_a_flex_endpoint_but_is_sent_when_unknown(endpoints_http, caplog):
    endpoints_http["body"] = _endpoints(None, "priority")  # no flex endpoint
    assert models.resolve_fast_mode_overrides(MODEL, provider="openrouter", base_url=OR_URL, tier="flex") is None
    endpoints_http["body"] = OSError("offline")
    other = "vendor/other-model"
    with caplog.at_level("INFO", logger="hermes_cli.models"):
        for _ in range(2):
            assert models.resolve_fast_mode_overrides(other, provider="openrouter", base_url=OR_URL, tier="flex") == {
                "service_tier": "flex"}
    assert sum("unknown" in r.getMessage() for r in caplog.records) == 1  # logged once


def test_endpoints_lookup_is_cached_in_memory_and_on_disk(endpoints_http):
    assert caps.openrouter_model_has_flex(MODEL) is True
    assert endpoints_http["calls"] == [f"{OR_URL}/models/{MODEL}/endpoints"]
    assert caps.openrouter_model_has_flex(MODEL + ":floor") is True  # variant suffix ignored, memory hit
    caps._flex_memo.clear()  # a new process: the disk mirror under HERMES_HOME answers
    assert caps.openrouter_model_has_flex(MODEL) is True
    assert len(endpoints_http["calls"]) == 1
    endpoints_http["body"] = b"not json"
    assert caps.openrouter_model_has_flex("a/b") is None and caps.openrouter_model_has_flex("a/b") is None
    assert len(endpoints_http["calls"]) == 2  # a failure is not retried within the failure TTL


def test_request_body_has_top_level_flex_and_provider_prefs_in_extra_body(endpoints_http):
    from agent.transports import get_transport
    from providers import get_provider_profile

    overrides = models.resolve_fast_mode_overrides(MODEL, provider="openrouter", base_url=OR_URL, tier="flex")
    kw = get_transport("chat_completions").build_kwargs(
        model=MODEL, messages=[{"role": "user", "content": "Hi"}], provider_profile=get_provider_profile("openrouter"),
        provider_preferences={"only": ["primeintellect"]}, request_overrides=overrides)
    assert kw["service_tier"] == "flex" and "service_tier" not in kw.get("extra_body", {})
    assert kw["extra_body"]["provider"] == {"only": ["primeintellect"]}


def test_served_flex_tier_is_kept_and_priced_from_the_reported_cost():
    usage = CanonicalUsage(input_tokens=1000, output_tokens=100,
                           raw_usage={"cost": 0.000123, "prompt_tokens": 1000})
    served = with_served_service_tier(usage, SimpleNamespace(service_tier="flex"))
    assert served.raw_usage["service_tier"] == "flex"
    cost = estimate_usage_cost(MODEL, served, provider="openrouter", base_url=OR_URL)
    assert cost.status == "actual" and cost.amount_usd == Decimal("0.000123")
    # Another served tier or no reported cost: the existing estimate path, no flex price is hard-coded.
    for u in (with_served_service_tier(usage, SimpleNamespace(service_tier="default")),
              with_served_service_tier(CanonicalUsage(input_tokens=10), SimpleNamespace(service_tier="flex"))):
        assert estimate_usage_cost(MODEL, u, provider="openrouter", base_url=OR_URL).status != "actual"


class _ApiError(Exception):
    def __init__(self, status, body):
        super().__init__(json.dumps(body))
        self.status_code, self.body = status, body


@pytest.mark.parametrize("status,body", [
    (429, {"error": {"code": 429, "message": "Provider returned error",
                     "metadata": {"provider_name": "PrimeIntellect", "raw": "flex capacity unavailable"}}}),
    (429, {"error": {"code": 429, "message": "Resource Unavailable"}}),
    (502, {"error": {"code": 502, "message": "Provider returned error",
                     "metadata": {"provider_name": "PrimeIntellect", "raw": "flex tier at capacity"}}}),
    (503, {"error": {"code": 503, "message": "No available model provider that meets your routing requirements"}}),
])
def test_flex_capacity_errors_are_retryable_and_never_context_overflow(status, body):
    from agent.error_classifier import classify_api_error
    c = classify_api_error(_ApiError(status, body), provider="openrouter", model=MODEL, base_url=OR_URL)
    assert c.retryable and not c.should_compress, c.reason
    assert c.reason.value in {"rate_limit", "upstream_rate_limit", "overloaded", "server_error"}
