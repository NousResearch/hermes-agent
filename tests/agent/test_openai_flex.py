"""OpenAI Flex (``service_tier: "flex"``): a pinned tier that is cheaper and slower, never Fast.

Flex is sent only to the first-party OpenAI API, only for the models OpenAI lists for it, and is
never mapped onto another provider's tier. Its responses price at half of Standard, and its
capacity 429 (``flex_unavailable``) backs off on the same key instead of benching it.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.error_classifier import FailoverReason, classify_api_error
from agent.fast_mode import parse_service_tier
from agent.usage_pricing import CanonicalUsage, estimate_usage_cost, with_served_service_tier
from gateway.session_local import effort_fields
from hermes_cli.models import resolve_fast_mode_overrides
from hermes_cli.models_catalog_static import _OPENAI_FLEX_MODELS, _OPENAI_ULTRAFAST_MODELS
from hermes_cli.models_fast_regions import model_supports_flex

_OPENAI = {"provider": "openai-api", "base_url": "https://api.openai.com/v1"}
# A current OpenAI model without Flex: OpenAI stopped adding it at GPT-6.2.
_NO_FLEX_MODEL = min(_OPENAI_ULTRAFAST_MODELS - _OPENAI_FLEX_MODELS)
_FLEX_MODEL = min(_OPENAI_FLEX_MODELS)


def test_flex_is_a_config_word():
    assert parse_service_tier("flex") == "flex"


def test_every_listed_model_gets_flex_on_the_direct_api():
    for model in _OPENAI_FLEX_MODELS:
        for spelling in (model, f"openai/{model}"):
            assert model_supports_flex(spelling), spelling
            assert resolve_fast_mode_overrides(spelling, tier="flex", **_OPENAI) == {"service_tier": "flex"}


@pytest.mark.parametrize("model,provider,base_url", [
    (_NO_FLEX_MODEL, "openai-api", "https://api.openai.com/v1"),  # not listed for Flex
    (_FLEX_MODEL, "openai-codex", "https://chatgpt.com/backend-api/codex"),  # Codex has no Flex tier
    (_FLEX_MODEL, "openai-api", "https://eu.api.openai.com/v1"),  # no regional host documents Flex
    (_FLEX_MODEL, "openrouter", "https://openrouter.ai/api/v1"),  # aggregators never get first-party tiers
    (_FLEX_MODEL, "openai-api", "https://proxy.example/v1"),
    ("claude-opus-5-5", "anthropic", "https://api.anthropic.com"),  # Anthropic speed bills MORE
])
def test_flex_is_never_sent_where_openai_does_not_offer_it(model, provider, base_url):
    assert resolve_fast_mode_overrides(model, provider=provider, base_url=base_url, tier="flex") is None


def test_a_flex_session_is_not_labelled_fast():
    flex = effort_fields({}, "flex", _FLEX_MODEL, "openai-api", "https://api.openai.com/v1")
    priority = effort_fields({}, "priority", _FLEX_MODEL, "openai-api", "https://api.openai.com/v1")

    assert flex["service_tier"] == "flex" and flex["fast"] is False
    assert priority["fast"] is True


def test_cli_and_gateway_turn_routes_pin_flex():
    import cli as cli_mod
    from gateway.run import GatewayRunner

    stub = SimpleNamespace(model=_FLEX_MODEL, api_key="k", base_url=_OPENAI["base_url"], provider="openai-api",
                           api_mode="codex_responses", acp_command=None, acp_args=[], _credential_pool=None,
                           service_tier="flex")
    assert cli_mod.HermesCLI._resolve_turn_agent_config(stub, "hi")["request_overrides"] == {"service_tier": "flex"}
    runner = object.__new__(GatewayRunner)
    runner._service_tier = "flex"
    rk = {"api_key": "k", "base_url": _OPENAI["base_url"], "provider": "openai-api", "api_mode": "codex_responses",
          "command": None, "args": [], "credential_pool": None, "max_tokens": None}
    assert runner._resolve_turn_agent_config("hi", _FLEX_MODEL, rk)["request_overrides"] == {"service_tier": "flex"}


def _usage(served_tier=None) -> CanonicalUsage:
    usage = CanonicalUsage(input_tokens=50_000, output_tokens=10_000, cache_read_tokens=20_000)
    return with_served_service_tier(usage, SimpleNamespace(service_tier=served_tier))


def test_a_served_flex_response_prices_at_half_of_standard():
    priced = 0
    for model in sorted(_OPENAI_FLEX_MODELS):
        standard = estimate_usage_cost(model, _usage(), provider="openai-api")
        if standard.status != "estimated":
            continue  # no Standard rate on record: nothing to halve
        flex = estimate_usage_cost(model, _usage("flex"), provider="openai-api")
        assert flex.status == "estimated", model
        assert flex.amount_usd * 2 == standard.amount_usd, model
        priced += 1
    assert priced, "at least one Flex model must have a Standard rate to check against"


def test_flex_capacity_429_backs_off_on_the_same_key():
    """The real SDK error: its string carries the body, where OpenAI names ``flex_unavailable``."""
    import httpx
    import openai

    body = {"error": {"message": "Flex processing is temporarily unavailable.", "type": "invalid_request_error",
                      "code": "flex_unavailable"}}
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    response = httpx.Response(429, json=body, headers={"retry-after-ms": "2000"}, request=request)
    error = openai.RateLimitError(f"Error code: 429 - {body}", response=response, body=body)

    verdict = classify_api_error(error, provider="openai-api", model=_FLEX_MODEL)

    assert verdict.reason == FailoverReason.overloaded
    assert not verdict.should_rotate_credential
