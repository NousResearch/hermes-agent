"""GPT-6.3 Astra Persistent mode (dual protocol), max preservation (-900k parity), and zero Ultrafast."""

from __future__ import annotations

import base64
import json
from types import SimpleNamespace

import pytest


def _chatgpt_oauth_token(account: str = "acct-63") -> str:
    enc = lambda obj: base64.urlsafe_b64encode(json.dumps(obj).encode()).rstrip(b"=").decode()
    return f"{enc({'alg': 'RS256'})}.{enc({'https://api.openai.com/auth': {'chatgpt_account_id': account}})}.sig"


CODEX_URL = "https://chatgpt.com/backend-api/codex"
PUBLIC_OPENAI_URLS = (
    "https://api.openai.com/v1",
    "https://us.api.openai.com/v1",
    "https://eu.api.openai.com/v1",
)
ASTRA63_VARIANTS = ("gpt-6.3-astra", "gpt-6.3-astra-900k")


@pytest.mark.parametrize("provider,url,target,expected", [
    ("openai-codex", CODEX_URL, "gpt-6.2-astra", "max"),
    ("openai-api", PUBLIC_OPENAI_URLS[0], "gpt-6.2-astra", "max"),
    ("openai-codex", "https://relay.example/v1", "gpt-6.3-astra", "max"),
    ("openai-api", PUBLIC_OPENAI_URLS[0], "gpt-6.3-astra-900k", "persistent"),
])
def test_persistent_follows_final_destination(provider, url, target, expected):
    from agent.reasoning_effort import offered_effort_levels
    from agent.transports.codex import ResponsesApiTransport

    transport = ResponsesApiTransport()
    initial = "gpt-6.2-astra" if expected == "persistent" else "gpt-6.3-astra-900k"
    kwargs = transport.build_kwargs(
        initial, [{"role": "user", "content": "test"}], provider=provider, base_url=url,
        is_codex_backend=provider == "openai-codex", request_overrides={"model": target},
        reasoning_config={"enabled": True, "effort": "persistent"},
    )
    wire = transport.preflight_kwargs(kwargs, sanitize_harmony_tokens=True)
    active = expected == "persistent"
    assert ("persistent" in offered_effort_levels(provider, target, url)) == active
    assert any(tool["type"] == "clock" for tool in wire.get("tools", [])) == active
    if active:
        assert wire["reasoning"]["experimental"]["persistent"]["deadline"] == "24h"
        assert "effort" not in wire["reasoning"]
    else:
        assert wire["reasoning"]["effort"] == expected
        assert "experimental" not in wire["reasoning"]


class TestAstra63MaxAnd900kParity:
    @pytest.mark.parametrize("model", [
        "gpt-6.3-astra",
        "gpt-6.3-astra-900k",
        "openai/gpt-6.3-astra",
        "openai-codex/gpt-6.3-astra",
        "openai-codex/gpt-6.3-astra-900k",
    ])
    def test_effort_vocabulary_preserves_max_and_excludes_none(self, model):
        from agent.reasoning_effort import CODEX_ASTRA_EFFORTS, clamp_effort, codex_supported_efforts

        supported = codex_supported_efforts(model)
        assert supported is CODEX_ASTRA_EFFORTS
        assert clamp_effort("max", supported) == "max"
        assert clamp_effort("ultra", supported) == "max"
        assert clamp_effort("none", supported) == "low"
        assert clamp_effort("minimal", supported) == "low"

    @pytest.mark.parametrize("model", ASTRA63_VARIANTS)
    def test_final_responses_payload_preserves_max_on_codex_oauth(self, model):
        from agent.reasoning_effort import session_effort_wire
        from agent.transports.codex import ResponsesApiTransport

        transport = ResponsesApiTransport()
        wire_label = session_effort_wire("max", "openai-codex", model, "codex_responses", CODEX_URL)
        params = transport.build_kwargs(
            model,
            [{"role": "system", "content": "You are Hermes."}, {"role": "user", "content": "test"}],
            provider="openai-codex",
            base_url=CODEX_URL,
            is_codex_backend=True,
            reasoning_config={"enabled": True, "effort": "max"},
            request_overrides={"service_tier": "priority", "temperature": 0.7, "logprobs": True},
        )
        wire = transport.preflight_kwargs(params, sanitize_harmony_tokens=True)

        assert wire["model"] == "gpt-6.3-astra"
        assert wire["reasoning"]["effort"] == wire_label == "max"
        assert wire["service_tier"] == "priority"
        assert "temperature" not in wire
        assert "logprobs" not in wire
        assert "instructions" not in wire
        assert wire["input"][0]["role"] == "developer"

    @pytest.mark.parametrize("model", ASTRA63_VARIANTS)
    @pytest.mark.parametrize("base_url", PUBLIC_OPENAI_URLS)
    def test_final_responses_payload_preserves_max_on_public_openai_api(self, model, base_url):
        from agent.reasoning_effort import session_effort_wire
        from agent.transports.codex import ResponsesApiTransport

        transport = ResponsesApiTransport()
        wire_label = session_effort_wire("max", "openai-api", model, "codex_responses", base_url)
        params = transport.build_kwargs(
            model,
            [{"role": "system", "content": "You are Hermes."}, {"role": "user", "content": "test"}],
            provider="openai-api",
            base_url=base_url,
            is_codex_backend=False,
            reasoning_config={"enabled": True, "effort": "max"},
            request_overrides={"service_tier": "priority", "temperature": 0.4},
        )
        wire = transport.preflight_kwargs(params, sanitize_harmony_tokens=True)

        assert wire["model"] == "gpt-6.3-astra"
        assert wire["reasoning"]["effort"] == wire_label == "max"
        assert wire["service_tier"] == "priority"
        assert "temperature" not in wire

    def test_900k_variant_matches_base_wire_payload_and_context_windows(self, monkeypatch, tmp_path):
        from agent import model_metadata as metadata
        from agent.transports.codex import ResponsesApiTransport

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        assert metadata.is_codex_context_variant("gpt-6.3-astra-900k")
        assert metadata._resolve_codex_oauth_context_length_with_source("gpt-6.3-astra") == (272_000, "fallback")
        assert metadata._resolve_codex_oauth_context_length_with_source("gpt-6.3-astra-900k") == (900_000, "fallback")

        monkeypatch.setattr(metadata, "_codex_oauth_context_cache", {})
        monkeypatch.setattr(metadata, "_codex_oauth_max_context_cache", {})
        monkeypatch.setattr(metadata.model_metadata_http, "get", lambda *a, **k: SimpleNamespace(
            status_code=200,
            json=lambda: {"models": [{
                "slug": "gpt-6.3-astra", "context_window": 272_000, "max_context_window": 872_000,
            }]},
        ))
        token = _chatgpt_oauth_token("ctx")
        assert metadata.get_model_context_length(
            "gpt-6.3-astra", provider="openai-codex", base_url=CODEX_URL, api_key=token,
        ) == 272_000
        assert metadata.get_model_context_length(
            "gpt-6.3-astra-900k", provider="openai-codex", base_url=CODEX_URL, api_key=token,
        ) == 872_000

        transport = ResponsesApiTransport()
        msgs = [{"role": "system", "content": "You are Hermes."}, {"role": "user", "content": "Hi"}]
        for effort in ("low", "high", "max", "persistent"):
            base_kw = transport.build_kwargs(
                "gpt-6.3-astra", msgs, provider="openai-codex", base_url=CODEX_URL,
                is_codex_backend=True, reasoning_config={"enabled": True, "effort": effort},
            )
            var_kw = transport.build_kwargs(
                "gpt-6.3-astra-900k", msgs, provider="openai-codex", base_url=CODEX_URL,
                is_codex_backend=True, reasoning_config={"enabled": True, "effort": effort},
            )
            assert transport.preflight_kwargs(var_kw, sanitize_harmony_tokens=True) == (
                transport.preflight_kwargs(base_kw, sanitize_harmony_tokens=True)
            )


class TestDualProtocolPersistentMode:
    @pytest.mark.parametrize("model", ASTRA63_VARIANTS)
    def test_codex_oauth_maps_persistent_to_disabled_on_the_wire(self, model):
        """Per openai/codex rust-v0.177.3, local 'persistent' maps to wire effort 'disabled'."""
        from agent.reasoning_effort import session_effort_wire
        from agent.transports.codex import ResponsesApiTransport

        transport = ResponsesApiTransport()
        assert session_effort_wire("persistent", "openai-codex", model, "codex_responses", CODEX_URL) == "persistent"
        params = transport.build_kwargs(
            model,
            [{"role": "system", "content": "You are Hermes."}, {"role": "user", "content": "Run long task"}],
            tools=[],
            provider="openai-codex",
            base_url=CODEX_URL,
            is_codex_backend=True,
            reasoning_config={"enabled": True, "effort": "persistent"},
            request_overrides={"temperature": 0.5, "logprobs": True, "prompt_cache_retention": "24h"},
        )
        wire = transport.preflight_kwargs(params, sanitize_harmony_tokens=True)

        assert wire["model"] == "gpt-6.3-astra"
        assert wire["reasoning"] == {"effort": "disabled", "summary": "auto"}
        assert "experimental" not in wire["reasoning"]
        assert "tools" not in wire
        assert not ({"temperature", "logprobs", "prompt_cache_retention"} & wire.keys())

    @pytest.mark.parametrize("model", ASTRA63_VARIANTS)
    @pytest.mark.parametrize("base_url", PUBLIC_OPENAI_URLS)
    def test_public_responses_api_emits_deadline_24h_and_clock_tool(self, model, base_url):
        """Public Responses API omits reasoning.effort, sets experimental.persistent.deadline='24h', and adds clock."""
        from agent.reasoning_effort import session_effort_wire
        from agent.transports.codex import ResponsesApiTransport

        transport = ResponsesApiTransport()
        assert session_effort_wire("persistent", "openai-api", model, "codex_responses", base_url) == "persistent"
        client_tool = {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up a record",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        params = transport.build_kwargs(
            model,
            [{"role": "system", "content": "You are Hermes."}, {"role": "user", "content": "Solve hard task"}],
            tools=[client_tool],
            provider="openai-api",
            base_url=base_url,
            is_codex_backend=False,
            reasoning_config={"enabled": True, "effort": "persistent"},
            request_overrides={"temperature": 0.5, "top_p": 0.9, "prompt_cache_retention": "24h"},
        )
        wire = transport.preflight_kwargs(params, sanitize_harmony_tokens=True)

        assert wire["model"] == "gpt-6.3-astra"
        assert wire["reasoning"] == {
            "experimental": {"persistent": {"deadline": "24h"}},
            "summary": "auto",
        }
        assert "effort" not in wire["reasoning"]
        assert "context" not in wire["reasoning"]
        assert {"type": "clock"} in wire["tools"]
        assert sum(1 for t in wire["tools"] if t.get("type") == "clock") == 1
        assert any(t.get("type") == "function" and t.get("name") == "lookup" for t in wire["tools"])
        assert wire["tool_choice"] == "auto"
        assert wire["parallel_tool_calls"] is True
        assert not ({"temperature", "top_p", "prompt_cache_retention"} & wire.keys())

    def test_public_responses_api_adds_clock_even_with_empty_tools_and_aliases_client_clock(self):
        from agent.transports.codex import ResponsesApiTransport

        transport = ResponsesApiTransport()
        empty_kw = transport.build_kwargs(
            "gpt-6.3-astra",
            [{"role": "user", "content": "Solve"}],
            tools=[],
            provider="openai-api",
            base_url="https://api.openai.com/v1",
            is_codex_backend=False,
            reasoning_config={"enabled": True, "effort": "persistent"},
        )
        empty_wire = transport.preflight_kwargs(empty_kw)
        assert empty_wire["tools"] == [{"type": "clock"}]

        client_clock = {
            "type": "function",
            "function": {"name": "clock", "description": "Local clock", "parameters": {"type": "object", "properties": {}}},
        }
        aliased_kw = transport.build_kwargs(
            "gpt-6.3-astra",
            [{"role": "user", "content": "Solve"}],
            tools=[client_clock],
            provider="openai-api",
            base_url="https://api.openai.com/v1",
            is_codex_backend=False,
            reasoning_config={"enabled": True, "effort": "persistent"},
        )
        aliased_wire = transport.preflight_kwargs(aliased_kw)
        assert {"type": "clock"} in aliased_wire["tools"]
        assert any(t.get("type") == "function" and t.get("name") == "hermes_clock" for t in aliased_wire["tools"])

        fake_resp = SimpleNamespace(
            status="completed",
            output=[
                SimpleNamespace(type="clock_call", status="in_progress", id="clk_1"),
                SimpleNamespace(
                    type="function_call", status="completed", id="fc_1", call_id="call_1",
                    name="hermes_clock", arguments="{}",
                ),
            ],
        )
        normalized = transport.normalize_response(fake_resp)
        assert normalized.finish_reason == "tool_calls"
        assert normalized.tool_calls[0].name == "clock"

    def test_clock_call_item_does_not_mark_completed_response_incomplete(self):
        from agent.codex_responses_adapter import _normalize_codex_response

        fake_resp = SimpleNamespace(
            status="completed",
            output=[
                SimpleNamespace(type="clock_call", status="in_progress", id="clk_1"),
                SimpleNamespace(
                    type="message", role="assistant", status="completed",
                    content=[SimpleNamespace(type="output_text", text="Finished.")],
                ),
            ],
        )
        msg, finish_reason = _normalize_codex_response(fake_resp, issuer_kind="other:https://api.openai.com/v1")
        assert msg.content == "Finished."
        assert finish_reason == "stop"

    def test_sanitize_astra_guard_preserves_persistent_and_strips_conflicting_effort(self):
        from agent.transports.codex import ResponsesApiTransport, _sanitize_astra_request_kwargs

        # Public Responses API: never injects effort="low", strips any conflicting effort and context, ensures clock tool.
        pub_kwargs = {
            "reasoning": {
                "experimental": {"persistent": {"deadline": "24h"}},
                "effort": "high",
                "context": "all_turns",
                "summary": "auto",
            },
            "temperature": 0.9,
            "include": ["reasoning.encrypted_content", "message.output_text.logprobs"],
        }
        _sanitize_astra_request_kwargs(pub_kwargs, "gpt-6.3-astra", "https://api.openai.com/v1")
        assert pub_kwargs["reasoning"] == {
            "experimental": {"persistent": {"deadline": "24h"}},
            "summary": "auto",
        }
        assert "effort" not in pub_kwargs["reasoning"]
        assert "context" not in pub_kwargs["reasoning"]
        assert pub_kwargs["tools"] == [{"type": "clock"}]
        assert "temperature" not in pub_kwargs
        assert pub_kwargs["include"] == ["reasoning.encrypted_content"]

        # Raw override {"reasoning": {"effort": "persistent"}} + client clock tool aliases clock and maps back cleanly.
        transport = ResponsesApiTransport()
        client_clock = {
            "type": "function",
            "function": {"name": "clock", "description": "Local clock", "parameters": {"type": "object", "properties": {}}},
        }
        override_kw = transport.build_kwargs(
            "gpt-6.3-astra-900k",
            [{"role": "user", "content": "Solve"}],
            tools=[client_clock],
            provider="openai-api",
            base_url="https://api.openai.com/v1",
            is_codex_backend=False,
            request_overrides={"reasoning": {"effort": "persistent", "context": "all_turns", "summary": "auto"}},
        )
        override_wire = transport.preflight_kwargs(override_kw)
        assert override_wire["reasoning"] == {
            "experimental": {"persistent": {"deadline": "24h"}},
            "summary": "auto",
        }
        assert {"type": "clock"} in override_wire["tools"]
        assert any(t.get("type") == "function" and t.get("name") == "hermes_clock" for t in override_wire["tools"])
        fake_resp = SimpleNamespace(
            status="completed",
            output=[
                SimpleNamespace(
                    type="function_call", status="completed", id="fc_ov", call_id="call_ov",
                    name="hermes_clock", arguments="{}",
                ),
            ],
        )
        assert transport.normalize_response(fake_resp).tool_calls[0].name == "clock"

        # Empty or whitespace-only experimental.persistent dict defaults deadline to "24h".
        for empty_persistent in ({}, {"deadline": ""}, {"deadline": "   "}):
            empty_kw = {
                "reasoning": {
                    "experimental": {"persistent": dict(empty_persistent)},
                    "summary": "auto",
                },
            }
            _sanitize_astra_request_kwargs(empty_kw, "gpt-6.3-astra-900k", "https://api.openai.com/v1")
            assert empty_kw["reasoning"] == {
                "experimental": {"persistent": {"deadline": "24h"}},
                "summary": "auto",
            }
            assert {"type": "clock"} in empty_kw["tools"]

        # Codex OAuth GPT-6.3: experimental.persistent override is stripped and translated to effort="disabled".
        codex_exp = {
            "reasoning": {
                "experimental": {"persistent": {"deadline": "24h"}},
                "context": "all_turns",
                "summary": "auto",
            },
        }
        _sanitize_astra_request_kwargs(codex_exp, "gpt-6.3-astra-900k", CODEX_URL)
        assert codex_exp["reasoning"] == {"effort": "disabled", "summary": "auto"}
        assert "tools" not in codex_exp

        # Non-6.3 models (GPT-6.2 Astra / GPT-6 Astra): experimental.persistent is stripped and effort clamped to low..max.
        for older_model in ("gpt-6.2-astra", "gpt-6-astra"):
            older_with_effort = {
                "reasoning": {
                    "experimental": {"persistent": {"deadline": "24h"}},
                    "effort": "max",
                    "summary": "auto",
                },
            }
            _sanitize_astra_request_kwargs(older_with_effort, older_model, "https://api.openai.com/v1")
            assert older_with_effort["reasoning"] == {"effort": "max", "summary": "auto"}
            assert "tools" not in older_with_effort

            older_no_effort = {
                "reasoning": {"experimental": {"persistent": {"deadline": "24h"}}, "summary": "auto"},
            }
            _sanitize_astra_request_kwargs(older_no_effort, older_model, "https://api.openai.com/v1")
            assert older_no_effort["reasoning"] == {"effort": "low", "summary": "auto"}
            assert "tools" not in older_no_effort

        # Raw override {"reasoning": {"effort": "persistent"}} on Codex OAuth maps to effort="disabled".
        override_codex = {"reasoning": {"effort": "persistent", "context": "all_turns", "summary": "auto"}}
        _sanitize_astra_request_kwargs(override_codex, "gpt-6.3-astra-900k", CODEX_URL)
        assert override_codex["reasoning"] == {"effort": "disabled", "summary": "auto"}
        assert "tools" not in override_codex

    def test_codex_app_server_preserves_persistent_for_astra63_and_clamps_others(self, monkeypatch):
        import hermes_cli.config as config
        from agent.codex_runtime import _codex_turn_effort

        monkeypatch.setattr(config, "load_config_readonly", lambda: {"agent": {"reasoning_effort": "high"}})

        for model in ASTRA63_VARIANTS:
            agent = SimpleNamespace(
                provider="openai-codex", base_url=CODEX_URL,
                reasoning_config={"enabled": True, "effort": "persistent"},
            )
            assert _codex_turn_effort(agent, model) == "persistent"

            disabled_agent = SimpleNamespace(
                provider="openai-codex", base_url=CODEX_URL,
                reasoning_config={"enabled": False, "effort": "persistent"},
            )
            assert _codex_turn_effort(disabled_agent, model) is None

        older = SimpleNamespace(
            provider="openai-codex", base_url=CODEX_URL,
            reasoning_config={"enabled": True, "effort": "persistent"},
        )
        # A model without Persistent is sent the chat's ordinary effort, not its strongest level.
        assert _codex_turn_effort(older, "gpt-6.2-astra") == "high"

    def test_authority_mutations_and_chat_completions_clamp_for_persistent(self):
        from agent.reasoning_effort import clamp_chat_reasoning
        from hermes_cli.codex_models import codex_model_requires_account_discovery
        from persistence.authority.runtime import ModelPick, ReasoningPick, parse_mutation

        # Canonical authority accepts persistent for both reasoning and model mutations.
        reasoning_cmd = parse_mutation("reasoning", {"effort": "persistent"})
        assert reasoning_cmd == ReasoningPick(effort="persistent")
        assert reasoning_cmd.payload() == {"effort": "persistent"}

        model_cmd = parse_mutation("model", {"model": "gpt-6.3-astra", "reasoning": "persistent"})
        assert model_cmd == ModelPick(model="gpt-6.3-astra", reasoning="persistent")
        assert model_cmd.payload() == {"model": "gpt-6.3-astra", "reasoning": "persistent"}

        # Chat Completions endpoints never accept persistent: must clamp to max even on api.openai.com.
        for model in ASTRA63_VARIANTS:
            clamped = clamp_chat_reasoning(
                {"enabled": True, "effort": "persistent"}, model, "https://api.openai.com/v1",
            )
            assert clamped["effort"] == "max"
            assert codex_model_requires_account_discovery(model) is True
        assert codex_model_requires_account_discovery("openai/gpt-6.3-astra") is True

    def test_non_persistent_models_and_routes_clamp_persistent_safely(self, monkeypatch):
        import hermes_cli.config as config
        from agent.anthropic_adapter import ADAPTIVE_EFFORT_MAP
        from agent.gemini_model_family import build_gemini_thinking_config
        from agent.lmstudio_reasoning import resolve_lmstudio_effort
        from agent.reasoning_effort import session_effort_wire
        from agent.transports.codex import ResponsesApiTransport

        monkeypatch.setattr(config, "load_config_readonly", lambda: {"agent": {"reasoning_effort": "high"}})
        transport = ResponsesApiTransport()
        # Older Astra / GPT-6.2 / GPT-5.6 / legacy models clamp persistent -> max or xhigh, never disabled/clock.
        for model, expected in (
            ("gpt-6.2-astra", "max"),
            ("gpt-6-astra", "max"),
            ("gpt-5.6-sol", "max"),
            ("gpt-5.5", "xhigh"),
        ):
            kw = transport.build_kwargs(
                model, [{"role": "user", "content": "Hi"}],
                provider="openai-codex", base_url=CODEX_URL, is_codex_backend=True,
                reasoning_config={"enabled": True, "effort": "persistent"},
            )
            assert kw["reasoning"]["effort"] == expected
            assert "experimental" not in kw["reasoning"]
            assert "tools" not in kw
            # The session states the chat's ordinary effort: that is what the agent sends this route.
            assert session_effort_wire("persistent", "openai-codex", model, "codex_responses", CODEX_URL) == "high"

        # OpenRouter / non-OpenAI routes: the agent sends the chat's ordinary effort there, and the session says
        # so. The transport's own clamp of a bare ``persistent`` is max; it never emits experimental.persistent or clock.
        assert session_effort_wire("persistent", "openrouter", "openai/gpt-6.3-astra") == "high"
        or_kw = transport.build_kwargs(
            "openai/gpt-6.3-astra", [{"role": "user", "content": "Hi"}],
            provider="openrouter", base_url="https://openrouter.ai/api/v1", is_codex_backend=False,
            reasoning_config={"enabled": True, "effort": "persistent"},
        )
        assert or_kw["reasoning"]["effort"] == "max"
        assert "experimental" not in or_kw["reasoning"]
        assert "tools" not in or_kw

        # Other providers map persistent cleanly to their strongest tier.
        assert ADAPTIVE_EFFORT_MAP["persistent"] == "max"
        assert build_gemini_thinking_config("gemini-4-argon", {"enabled": True, "effort": "persistent"})["thinkingLevel"] == "high"
        assert resolve_lmstudio_effort({"enabled": True, "effort": "persistent"}, None) == "xhigh"


class TestAstra63ZeroUltrafastAndCatalogCapabilities:
    @pytest.mark.parametrize("model", [
        "gpt-6.3-astra",
        "gpt-6.3-astra-900k",
        "openai/gpt-6.3-astra",
        "openai-codex/gpt-6.3-astra-900k",
    ])
    def test_zero_ultrafast_on_astra63_while_priority_fast_remains_supported(self, model):
        from agent.codex_service_tiers import ultrafast_offered
        from hermes_cli.models import model_supports_ultrafast, resolve_fast_mode_overrides

        assert model_supports_ultrafast(model) is False
        for provider, base_url in (
            ("openai-api", "https://api.openai.com/v1"),
            ("openai-api", "https://us.api.openai.com/v1"),
            ("openai-api", "https://eu.api.openai.com/v1"),
            ("openai-codex", CODEX_URL),
        ):
            assert resolve_fast_mode_overrides(model, provider=provider, base_url=base_url, tier="ultrafast") is None
            assert ultrafast_offered(model, provider=provider, base_url=base_url) is False
        for provider, base_url in (
            ("openai-api", "https://api.openai.com/v1"),
            ("openai-api", "https://us.api.openai.com/v1"),
            ("openai-codex", CODEX_URL),
        ):
            assert resolve_fast_mode_overrides(model, provider=provider, base_url=base_url, tier="priority") == {
                "service_tier": "priority",
            }

    def test_codex_catalog_gates_persistent_capability_and_never_sets_ultrafast(self, monkeypatch):
        from agent import codex_service_tiers as tiers
        from agent import model_metadata as mm
        from hermes_cli import auth_codex
        from hermes_cli.inventory import _apply_capabilities

        monkeypatch.setattr(mm, "_codex_oauth_context_cache", {})
        monkeypatch.setattr(mm, "_codex_oauth_max_context_cache", {})
        monkeypatch.setattr(tiers, "_catalogs", {})

        catalog_by_account = {
            "WITH_PERSISTENT": [{
                "slug": "gpt-6.3-astra",
                "context_window": 272_000,
                "max_context_window": 872_000,
                "service_tiers": [{"id": "priority"}, {"id": "ultrafast"}],
                "supported_reasoning_levels": [
                    {"effort": "low"}, {"effort": "medium"}, {"effort": "high"},
                    {"effort": "xhigh"}, {"effort": "max"}, {"effort": "ultra"},
                    {"effort": "persistent"},
                ],
            }],
            "NO_PERSISTENT": [{
                "slug": "gpt-6.3-astra",
                "context_window": 272_000,
                "max_context_window": 872_000,
                "service_tiers": [{"id": "priority"}],
                "supported_reasoning_levels": [
                    {"effort": "low"}, {"effort": "medium"}, {"effort": "high"},
                    {"effort": "xhigh"}, {"effort": "max"},
                ],
            }],
        }

        def fake_get(url, **kwargs):
            acct = kwargs["headers"]["ChatGPT-Account-ID"]
            return SimpleNamespace(status_code=200, json=lambda: {"models": catalog_by_account[acct]})

        monkeypatch.setattr(mm.model_metadata_http, "get", fake_get)

        monkeypatch.setattr(
            auth_codex, "resolve_codex_runtime_credentials",
            lambda **kw: {"api_key": _chatgpt_oauth_token("WITH_PERSISTENT")},
        )
        rows = [
            {"slug": "openai-codex", "models": ["gpt-6.3-astra", "gpt-6.3-astra-900k", "gpt-6.2-astra"]},
            {"slug": "openai-api", "api_url": "https://api.openai.com/v1", "models": ["gpt-6.3-astra"]},
            {"slug": "openrouter", "api_url": "https://openrouter.ai/api/v1", "models": ["openai/gpt-6.3-astra"]},
        ]
        _apply_capabilities(rows)
        codex_caps = rows[0]["capabilities"]
        assert codex_caps["gpt-6.3-astra"]["persistent_reasoning"] is True
        assert codex_caps["gpt-6.3-astra-900k"]["persistent_reasoning"] is True
        assert codex_caps["gpt-6.3-astra"].get("ultrafast", False) is False
        assert codex_caps["gpt-6.3-astra-900k"].get("ultrafast", False) is False
        assert codex_caps["gpt-6.2-astra"].get("persistent_reasoning", False) is False
        assert rows[1]["capabilities"]["gpt-6.3-astra"]["persistent_reasoning"] is True
        assert rows[1]["capabilities"]["gpt-6.3-astra"].get("ultrafast", False) is False
        assert rows[2]["capabilities"]["openai/gpt-6.3-astra"].get("persistent_reasoning", False) is False

        # When the signed-in account's Codex catalog omits 'persistent', the capability stays off.
        monkeypatch.setattr(
            auth_codex, "resolve_codex_runtime_credentials",
            lambda **kw: {"api_key": _chatgpt_oauth_token("NO_PERSISTENT")},
        )
        rows_no = [{"slug": "openai-codex", "models": ["gpt-6.3-astra", "gpt-6.3-astra-900k"]}]
        _apply_capabilities(rows_no)
        assert rows_no[0]["capabilities"]["gpt-6.3-astra"].get("persistent_reasoning", False) is False
        assert rows_no[0]["capabilities"]["gpt-6.3-astra-900k"].get("persistent_reasoning", False) is False


@pytest.mark.parametrize(("entry", "expected"), [
    ({"base_url": "https://api.openai.com/v1"}, True),
    ({"base_url": "https://api.openai.com/v1", "api_mode": "codex_responses"}, True),
    ({"base_url": "https://api.openai.com/v1", "api_mode": "chat_completions"}, False),
    ({"base_url": "https://relay.example.test/v1", "api_mode": "codex_responses"}, False),
    ({"base_url": "https://relay.example.test/v1"}, False),
])
def test_named_connection_offers_persistent_only_on_official_responses_route(monkeypatch, entry, expected):
    """A named connection is judged as the ``custom`` runtime it resolves to (PR 171036 review)."""
    from agent.codex_service_tiers import persistent_offered
    from hermes_cli import config as config_mod
    from hermes_cli import runtime_provider as rp

    cfg = {"providers": {"my-openai": dict(entry, api_key="sk-test")}}
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    monkeypatch.setattr(config_mod, "load_config", lambda: cfg, raising=False)
    for name in ("my-openai", "custom:my-openai"):
        assert persistent_offered("gpt-6.3-astra", provider=name, base_url=entry["base_url"]) is expected, name
    assert persistent_offered("gpt-6.2-astra", provider="my-openai", base_url=entry["base_url"]) is False
    # An unconfigured name never borrows the official host's answer.
    assert persistent_offered("gpt-6.3-astra", provider="nobody", base_url="https://api.openai.com/v1") is False
