"""Tests for OpenCode Responses ``tool_choice`` sanitization in ResponsesApiTransport."""

import pytest

from agent.transports import get_transport


@pytest.fixture
def transport():
    import agent.transports.codex
    return get_transport("codex_responses")


class TestOpenCodeToolChoiceSanitization:
    """OpenCode Go ``subq-*`` and ``muse-ember*`` / ``muse-spark*`` Responses routes reject
    object-shaped or unsupported ``tool_choice`` values injected by ``request_overrides`` or
    post-build ``llm_request`` middleware (e.g. ``manage-context`` forcing ``tool_call``)."""

    _OPENCODE_URL = "https://opencode.ai/zen/go/v1"
    _TOOLS = [{
        "type": "function",
        "function": {
            "name": "tool_call",
            "description": "Invoke a deferred tool.",
            "parameters": {"type": "object", "properties": {"calls": {"type": "array"}}},
        },
    }]
    _MSGS = [{"role": "user", "content": "hi"}]

    def test_subq_preserves_auto_and_none_and_clamps_unsupported_overrides(self, transport):
        base_kw = transport.build_kwargs(
            model="subq-savant-1.4-free", messages=self._MSGS, tools=self._TOOLS,
            provider="opencode-go", base_url=self._OPENCODE_URL,
        )
        assert base_kw["tool_choice"] == "auto"

        for allowed_tc, expected in (("none", "none"), ({"type": "none"}, "none"), ("auto", "auto")):
            kw = transport.build_kwargs(
                model="subq-savant-1.4-free", messages=self._MSGS, tools=self._TOOLS,
                provider="opencode-go", base_url=self._OPENCODE_URL,
                request_overrides={"tool_choice": allowed_tc},
            )
            assert kw["tool_choice"] == expected

        for rejected_tc in (
            {"type": "function", "name": "tool_call"},
            {"type": "auto"},
            {"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "tool_call"}]},
            "required",
        ):
            kw = transport.build_kwargs(
                model="subq-savant-1.4-free", messages=self._MSGS, tools=self._TOOLS,
                provider="opencode-go", base_url=self._OPENCODE_URL,
                request_overrides={"tool_choice": rejected_tc},
            )
            assert kw["tool_choice"] == "auto", f"failed to clamp {rejected_tc!r}"

    def test_subq_omits_tool_choice_when_tools_absent(self, transport):
        kw_plain = transport.build_kwargs(
            model="subq-savant-1.4-free", messages=self._MSGS, tools=[],
            provider="opencode-go", base_url=self._OPENCODE_URL,
        )
        assert "tool_choice" not in kw_plain

        kw_override = transport.build_kwargs(
            model="subq-savant-1.4-free", messages=self._MSGS, tools=[],
            provider="opencode-go", base_url=self._OPENCODE_URL,
            request_overrides={"tool_choice": "required"},
        )
        assert "tool_choice" not in kw_override

    @pytest.mark.parametrize("model", ["muse-ember-1.1-free", "muse-spark-1.3-contributor"])
    def test_muse_models_allow_only_auto(self, transport, model):
        base_kw = transport.build_kwargs(
            model=model, messages=self._MSGS, tools=self._TOOLS,
            provider="opencode-go", base_url=self._OPENCODE_URL,
        )
        assert base_kw["tool_choice"] == "auto"

        for unsupported_tc in (
            "none",
            "required",
            {"type": "none"},
            {"type": "auto"},
            {"type": "function", "name": "tool_call"},
        ):
            kw = transport.build_kwargs(
                model=model, messages=self._MSGS, tools=self._TOOLS,
                provider="opencode-go", base_url=self._OPENCODE_URL,
                request_overrides={"tool_choice": unsupported_tc},
            )
            assert kw["tool_choice"] == "auto", (model, unsupported_tc)

    @pytest.mark.parametrize(
        "model,provider,base_url",
        [
            ("subq-savant-1.4-free", "opencode-go", _OPENCODE_URL),
            ("opencode-go/subq-savant-1.4-free", "opencode-go", _OPENCODE_URL),
            ("muse-ember-1.1-free", "opencode-go-bridge", _OPENCODE_URL),
            ("subq-savant-1.4-free", "custom-proxy", _OPENCODE_URL),
        ],
    )
    def test_preflight_sanitizes_post_middleware_forced_tool_choice(self, transport, model, provider, base_url):
        kw = transport.build_kwargs(
            model=model, messages=self._MSGS, tools=self._TOOLS,
            provider=provider, base_url=base_url,
        )
        mutated = {**kw, "tool_choice": {"type": "function", "name": "tool_call"}}
        preflighted = transport.preflight_kwargs(mutated)
        assert preflighted["tool_choice"] == "auto"

    def test_preflight_direct_is_opencode_responses_flag(self, transport):
        raw_kw = {
            "model": "subq-savant-1.4-free",
            "instructions": "test",
            "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
            "store": False,
            "tools": [{"type": "function", "name": "terminal", "description": "run", "parameters": {"type": "object"}}],
            "tool_choice": {"type": "function", "name": "terminal"},
        }
        preflighted = transport.preflight_kwargs(raw_kw, is_opencode_responses=True)
        assert preflighted["tool_choice"] == "auto"

    def test_unrestricted_opencode_and_non_opencode_routes_untouched_including_after_fallback(self, transport):
        for model in ("gpt-5.6-luna", "grok-4.7"):
            for tc in ({"type": "function", "name": "terminal"}, "required"):
                kw = transport.build_kwargs(
                    model=model, messages=self._MSGS, tools=self._TOOLS,
                    provider="opencode-go", base_url=self._OPENCODE_URL,
                    request_overrides={"tool_choice": tc},
                )
                assert kw["tool_choice"] == tc
                assert transport.preflight_kwargs(kw)["tool_choice"] == tc

        for provider, base_url in (
            ("openai-codex", "https://api.openai.com/v1"),
            ("custom", "https://api.subq.ai/v1"),
        ):
            forced = {"type": "function", "name": "terminal"}
            kw = transport.build_kwargs(
                model="subq-savant-1.4-free", messages=self._MSGS, tools=self._TOOLS,
                provider=provider, base_url=base_url,
                request_overrides={"tool_choice": forced},
            )
            assert kw["tool_choice"] == forced
            assert transport.preflight_kwargs(kw)["tool_choice"] == forced

        # Fallback isolation: after an OpenCode build_kwargs, a subsequent non-OpenCode build_kwargs
        # on the same transport instance must reset _last_is_opencode_responses so preflight preserves forced choice.
        transport.build_kwargs(
            model="subq-savant-1.4-free", messages=self._MSGS, tools=self._TOOLS,
            provider="opencode-go", base_url=self._OPENCODE_URL,
        )
        fallback_kw = transport.build_kwargs(
            model="gpt-6-luna", messages=self._MSGS, tools=self._TOOLS,
            provider="openai-codex", base_url="https://chatgpt.com/backend-api/codex",
        )
        fallback_mutated = {**fallback_kw, "tool_choice": {"type": "function", "name": "terminal"}}
        assert transport.preflight_kwargs(fallback_mutated)["tool_choice"] == {"type": "function", "name": "terminal"}
