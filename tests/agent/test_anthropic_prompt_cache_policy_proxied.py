"""Regression tests for proxied OpenRouter and Nous Portal prompt-cache policy.

When ``OPENROUTER_BASE_URL`` or a Nous Portal base URL points at a gateway or
local proxy (Helicone, Cloudflare AI Gateway, wire-accounting proxy, regional
mirror), ``base_url_host_matches`` against ``openrouter.ai`` /
``nousresearch.com`` is False. ``anthropic_prompt_cache_policy`` must still
recognize the route by its registered provider slug/alias, while auto-selected
non-OpenRouter relays resolve as ``custom`` so strict relays do not receive
unsupported ``cache_control`` markers.
"""

from __future__ import annotations

import pytest

from agent.agent_runtime_helpers import plan_cache_sections_for_destination
from hermes_cli import runtime_provider as rp
from hermes_cli.runtime_provider_backends import _resolve_openrouter_runtime
from tests.agent.test_anthropic_prompt_cache_policy import _make_agent

_PROXY_URLS = (
    "http://127.0.0.1:8787/v1",
    "https://gateway.ai.cloudflare.com/v1/acct/gw/openrouter",
)


def _sample_messages() -> list[dict]:
    return [
        {"role": "system", "content": "You are Hermes.\n" * 40},
        {"role": "user", "content": "Read the config."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
        {"role": "user", "content": "Summarize it."},
    ]


def _count_markers(messages: list[dict]) -> int:
    count = 0
    for msg in messages:
        if "cache_control" in msg:
            count += 1
        content = msg.get("content")
        if isinstance(content, list):
            count += sum(
                1
                for part in content
                if isinstance(part, dict) and "cache_control" in part
            )
    return count


class TestProxiedOpenRouterCachePolicy:
    @pytest.mark.parametrize("provider", ["openrouter", "or", " OpenRouter "])
    @pytest.mark.parametrize("base_url", _PROXY_URLS)
    @pytest.mark.parametrize(
        "model",
        ["anthropic/claude-sonnet-4.6", "moonshotai/kimi-k2.6", "k2-thinking"],
    )
    def test_proxied_openrouter_claude_and_kimi_cache_with_envelope_layout(
        self, provider, base_url, model
    ):
        agent = _make_agent(
            provider=provider,
            base_url=base_url,
            api_mode="chat_completions",
            model=model,
        )
        assert agent._anthropic_prompt_cache_policy() == (True, False)

    def test_proxied_openrouter_anthropic_messages_uses_native_layout(self):
        agent = _make_agent(
            provider="openrouter",
            base_url="http://127.0.0.1:8787/v1",
            api_mode="anthropic_messages",
            model="anthropic/claude-sonnet-4.6",
        )
        assert agent._anthropic_prompt_cache_policy() == (True, True)

    def test_proxied_openrouter_explicit_capability_false_still_wins(self):
        proxy = "http://127.0.0.1:8787/v1"
        agent = _make_agent(
            provider="openrouter",
            base_url=proxy,
            api_mode="chat_completions",
            model="anthropic/claude-sonnet-4.6",
        )
        agent._custom_providers = [
            {
                "name": "local-proxy",
                "base_url": proxy,
                "models": {"anthropic/claude-sonnet-4.6": {"prompt_caching": False}},
            }
        ]
        assert agent._anthropic_prompt_cache_policy() == (False, False)


class TestProxiedNousPortalCachePolicy:
    @pytest.mark.parametrize("provider", ["nous", "nous-portal", "nousresearch"])
    @pytest.mark.parametrize(
        "model",
        [
            "anthropic/claude-sonnet-4.6",
            "moonshotai/kimi-k2.6",
            "qwen/qwen3-plus",
        ],
    )
    def test_proxied_nous_portal_eligible_models_cache_with_envelope_layout(
        self, provider, model
    ):
        agent = _make_agent(
            provider=provider,
            base_url="http://127.0.0.1:8787/v1",
            api_mode="chat_completions",
            model=model,
        )
        assert agent._anthropic_prompt_cache_policy() == (True, False)

    @pytest.mark.parametrize(
        "model", ["anthropic/claude-sonnet-4.6", "qwen/qwen3-plus"]
    )
    def test_unregistered_nous_research_custom_name_does_not_cache(self, model):
        """A custom ``providers.nous-research`` entry is not a registered Nous alias
        and must not gain cache markers on a non-nousresearch.com host."""
        agent = _make_agent(
            provider="nous-research",
            base_url="https://relay.example.com/v1",
            api_mode="chat_completions",
            model=model,
        )
        assert agent._anthropic_prompt_cache_policy() == (False, False)


class TestProxiedWireLayoutEndToEnd:
    """Exercise ``plan_cache_sections_for_destination`` directly and via ``_resolve_openrouter_runtime``."""

    @pytest.mark.parametrize("provider", ["openrouter", "or", "nous", "nous-portal"])
    def test_plan_cache_sections_emits_markers_for_proxied_provider(self, provider):
        planned, _ = plan_cache_sections_for_destination(
            _sample_messages(),
            tools=[{"type": "function", "function": {"name": "read_file"}}],
            provider=provider,
            base_url="http://127.0.0.1:8787/v1",
            api_mode="chat_completions",
            model="anthropic/claude-sonnet-4.6",
            cache_disabled=False,
            cache_ttl="5m",
        )
        assert _count_markers(planned) > 0

    @pytest.mark.parametrize("url_source", ["config", "explicit", "custom_env"])
    @pytest.mark.parametrize(
        "model", ["anthropic/claude-sonnet-4.6", "kimi-k2-thinking"]
    )
    def test_auto_generic_relay_resolves_as_custom_with_no_cache_markers(
        self, monkeypatch, url_source, model
    ):
        relay = "https://strict-relay.example.com/v1"
        for var in ("OPENROUTER_BASE_URL", "CUSTOM_BASE_URL", "OPENAI_BASE_URL"):
            monkeypatch.delenv(var, raising=False)
        model_cfg = {"provider": "auto", "base_url": relay} if url_source == "config" else {}
        if url_source == "custom_env":
            monkeypatch.setenv("CUSTOM_BASE_URL", relay)
        monkeypatch.setattr(rp, "_get_model_config", lambda: model_cfg)

        resolved = _resolve_openrouter_runtime(
            requested_provider="auto",
            explicit_api_key="test-relay-key",
            explicit_base_url=relay if url_source == "explicit" else None,
        )
        assert resolved["provider"] == "custom"
        assert resolved["base_url"] == relay
        assert resolved["api_key"] == "test-relay-key"

        planned, _ = plan_cache_sections_for_destination(
            _sample_messages(),
            tools=[{"type": "function", "function": {"name": "read_file"}}],
            provider=resolved["provider"],
            base_url=resolved["base_url"],
            api_mode=resolved["api_mode"],
            model=model,
            cache_disabled=False,
            cache_ttl="5m",
        )
        assert _count_markers(planned) == 0

    @pytest.mark.parametrize("requested", ["openrouter", "or"])
    @pytest.mark.parametrize("url_source", ["explicit", "custom_env"])
    @pytest.mark.parametrize(
        "model", ["anthropic/claude-sonnet-4.6", "kimi-k2-thinking"]
    )
    def test_openrouter_config_overridden_by_relay_resolves_as_custom_with_no_markers(
        self, monkeypatch, requested, url_source, model
    ):
        """With ``provider: openrouter`` saved in config, overriding the endpoint via
        ``--base-url`` or ``CUSTOM_BASE_URL`` must resolve as ``custom`` with 0 markers."""
        relay = "https://strict-relay.example.com/v1"
        for var in ("OPENROUTER_BASE_URL", "CUSTOM_BASE_URL", "OPENAI_BASE_URL"):
            monkeypatch.delenv(var, raising=False)
        if url_source == "custom_env":
            monkeypatch.setenv("CUSTOM_BASE_URL", relay)
        monkeypatch.setattr(rp, "_get_model_config", lambda: {"provider": "openrouter"})

        resolved = _resolve_openrouter_runtime(
            requested_provider=requested,
            explicit_api_key="test-relay-key",
            explicit_base_url=relay if url_source == "explicit" else None,
        )
        assert resolved["provider"] == "custom"
        assert resolved["base_url"] == relay
        assert resolved["api_key"] == "test-relay-key"

        planned, _ = plan_cache_sections_for_destination(
            _sample_messages(),
            tools=[{"type": "function", "function": {"name": "read_file"}}],
            provider=resolved["provider"],
            base_url=resolved["base_url"],
            api_mode=resolved["api_mode"],
            model=model,
            cache_disabled=False,
            cache_ttl="5m",
        )
        assert _count_markers(planned) == 0

    @pytest.mark.parametrize(
        "route_kind",
        ["env_mirror_auto", "env_mirror_case_insensitive", "explicit_provider_config", "or_alias_config"],
    )
    def test_deliberate_openrouter_mirror_keeps_openrouter_label_and_caches(
        self, monkeypatch, route_kind
    ):
        mirror = "https://or-mirror.example.com/v1"
        for var in ("OPENROUTER_BASE_URL", "CUSTOM_BASE_URL", "OPENAI_BASE_URL"):
            monkeypatch.delenv(var, raising=False)
        explicit_base = None
        if route_kind == "env_mirror_auto":
            monkeypatch.setenv("OPENROUTER_BASE_URL", mirror)
            monkeypatch.setattr(rp, "_get_model_config", dict)
            requested = "auto"
        elif route_kind == "env_mirror_case_insensitive":
            monkeypatch.setenv("OPENROUTER_BASE_URL", "https://OR-Mirror.example.com/v1/")
            monkeypatch.setattr(rp, "_get_model_config", dict)
            requested = "auto"
            explicit_base = mirror
        else:
            monkeypatch.setattr(
                rp,
                "_get_model_config",
                lambda: {"provider": "openrouter", "base_url": mirror},
            )
            requested = "or" if route_kind == "or_alias_config" else "openrouter"

        resolved = _resolve_openrouter_runtime(
            requested_provider=requested,
            explicit_api_key="test-mirror-key",
            explicit_base_url=explicit_base,
        )
        assert resolved["provider"] == "openrouter"
        assert resolved["base_url"] == mirror

        planned, _ = plan_cache_sections_for_destination(
            _sample_messages(),
            tools=[{"type": "function", "function": {"name": "read_file"}}],
            provider=resolved["provider"],
            base_url=resolved["base_url"],
            api_mode=resolved["api_mode"],
            model="anthropic/claude-sonnet-4.6",
            cache_disabled=False,
            cache_ttl="5m",
        )
        assert _count_markers(planned) > 0
