"""Unit tests for the plugin LLM facade (``agent.plugin_llm``).

These tests exercise the trust gate, JSON parsing, schema validation,
image input encoding, and the auxiliary-client invocation contract.
The auxiliary client itself is stubbed via ``make_plugin_llm_for_test``
so we don't hit real providers.
"""

from __future__ import annotations

import asyncio
import base64
from types import SimpleNamespace
from typing import Any

import pytest

from agent.plugin_llm import (
    PluginLlmCompleteResult,
    PluginLlmImageInput,
    PluginLlmStructuredResult,
    PluginLlmTextInput,
    PluginLlmTrustError,
    _build_structured_messages,
    _check_overrides,
    _coerce_allowlist,
    _parse_structured_text,
    _TrustPolicy,
    make_plugin_llm_for_test,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fake_response(text: str, *, prompt: int = 4, completion: int = 6) -> SimpleNamespace:
    """Build an OpenAI-shaped response with the given text + token usage."""
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=text, role="assistant"),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
        ),
    )

def _trusted_policy(plugin_id: str = "trusted-plugin", **overrides: Any) -> _TrustPolicy:
    defaults = dict(
        allow_provider_override=True,
        allowed_providers=None,
        allow_any_provider=True,
        allow_model_override=True,
        allowed_models=None,
        allow_any_model=True,
        allow_agent_id_override=True,
        allow_profile_override=True,
    )
    defaults.update(overrides)
    return _TrustPolicy(plugin_id=plugin_id, **defaults)

# ---------------------------------------------------------------------------
# Trust gate
# ---------------------------------------------------------------------------

class TestTrustGate:

    def test_overrides_independent(self):
        """Each override is gated independently — turning on
        ``allow_model_override`` does NOT also grant provider override."""
        policy = _TrustPolicy(
            plugin_id="model-only",
            allow_model_override=True,
            allow_any_model=True,
        )
        # model alone passes
        _, m, _, _ = _check_overrides(
            policy,
            requested_provider=None,
            requested_model="gpt-4o",
            requested_agent_id=None,
            requested_profile=None,
        )
        assert m == "gpt-4o"
        # provider alone is still denied
        with pytest.raises(PluginLlmTrustError, match="cannot override the provider"):
            _check_overrides(
                policy,
                requested_provider="anthropic",
                requested_model=None,
                requested_agent_id=None,
                requested_profile=None,
            )

    def test_provider_allowlist_accepts_listed_case_insensitively(self):
        policy = _TrustPolicy(
            plugin_id="restricted",
            allow_provider_override=True,
            allowed_providers=frozenset({"openrouter"}),
            allow_any_provider=False,
        )
        p, _, _, _ = _check_overrides(
            policy,
            requested_provider="OpenRouter",
            requested_model=None,
            requested_agent_id=None,
            requested_profile=None,
        )
        assert p == "OpenRouter"

    def test_all_overrides_when_fully_trusted(self):
        policy = _trusted_policy()
        result = _check_overrides(
            policy,
            requested_provider="openrouter",
            requested_model="anthropic/claude-3-5-sonnet",
            requested_agent_id="ada",
            requested_profile="work",
        )
        assert result == ("openrouter", "anthropic/claude-3-5-sonnet", "ada", "work")


class TestAllowlistCoercion:

    def test_list_of_strings(self):
        ranges, allow_any = _coerce_allowlist(["A", "B"])
        assert ranges == frozenset({"a", "b"})
        assert allow_any is False

    def test_star_alone_means_any(self):
        ranges, allow_any = _coerce_allowlist(["*"])
        assert ranges == frozenset()
        assert allow_any is True

# ---------------------------------------------------------------------------
# Structured message building
# ---------------------------------------------------------------------------

class TestStructuredMessageBuilding:
    def test_text_only_input(self):
        messages = _build_structured_messages(
            instructions="Extract the action items",
            inputs=[PluginLlmTextInput(text="meeting notes go here")],
            json_mode=False,
            json_schema=None,
            schema_name=None,
            system_prompt=None,
        )
        assert len(messages) == 1
        assert messages[0]["role"] == "user"
        parts = messages[0]["content"]
        assert parts[0]["type"] == "text"
        assert "Extract the action items" in parts[0]["text"]
        assert parts[1] == {"type": "text", "text": "meeting notes go here"}

    def test_image_bytes_encoded_as_data_url(self):
        png_bytes = b"\x89PNG\r\n\x1a\nfake"
        messages = _build_structured_messages(
            instructions="Read the image",
            inputs=[
                PluginLlmImageInput(data=png_bytes, mime_type="image/png"),
                PluginLlmTextInput(text="prefer printed text"),
            ],
            json_mode=False,
            json_schema=None,
            schema_name=None,
            system_prompt=None,
        )
        parts = messages[0]["content"]
        assert parts[1]["type"] == "image_url"
        url = parts[1]["image_url"]["url"]
        assert url.startswith("data:image/png;base64,")
        decoded = base64.b64decode(url.split(",", 1)[1])
        assert decoded == png_bytes
        assert parts[2] == {"type": "text", "text": "prefer printed text"}

    def test_image_url_passed_through(self):
        messages = _build_structured_messages(
            instructions="Caption this",
            inputs=[PluginLlmImageInput(url="https://example.com/cat.jpg")],
            json_mode=False,
            json_schema=None,
            schema_name=None,
            system_prompt=None,
        )
        img_part = messages[0]["content"][1]
        assert img_part["type"] == "image_url"
        assert img_part["image_url"]["url"] == "https://example.com/cat.jpg"

# ---------------------------------------------------------------------------
# JSON parsing
# ---------------------------------------------------------------------------

class TestJsonParsing:


    def test_schema_validation_accepts_match(self):
        pytest.importorskip("jsonschema")
        schema = {
            "type": "object",
            "properties": {"language": {"type": "string"}},
            "required": ["language"],
        }
        parsed, ct = _parse_structured_text(
            text='{"language": "French"}',
            json_mode=False,
            json_schema=schema,
        )
        assert parsed == {"language": "French"}
        assert ct == "json"

    def test_a_reply_whose_strings_hold_code_fences_parses_as_a_whole(self):
        """A valid JSON reply is parsed as it is, not from a ``` block inside one of its strings;
        a fenced or prose-wrapped reply still parses from its fence."""
        whole = '{"code": "```hello```"}'
        assert _parse_structured_text(text=whole, json_mode=True, json_schema=None) == (
            {"code": "```hello```"}, "json")
        wrapped = 'Here it is:\n```json\n{"code": "x"}\n```'
        assert _parse_structured_text(text=wrapped, json_mode=True, json_schema=None) == ({"code": "x"}, "json")

    def test_a_fenced_block_that_parses_stays_the_answer_and_the_whole_reply_is_the_fallback(self):
        """The released order first: a fenced block that parses (and fits the schema) is the answer,
        even inside a JSON string. The whole reply is tried only when that fails; when both fail,
        the error is the fenced block's, as before."""
        assert _parse_structured_text(text='{"a": "```1```"}', json_mode=True, json_schema=None) == (1, "json")
        schema = {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}
        assert _parse_structured_text(text='{"code": "```1```"}', json_mode=False, json_schema=schema) == (
            {"code": "```1```"}, "json")
        with pytest.raises(ValueError, match="is not of type 'object'"):
            _parse_structured_text(text='{"other": "```1```"}', json_mode=False, json_schema=schema)
        assert _parse_structured_text(text='{"code": 1, "x": "```hello```"}', json_mode=False,
                                      json_schema=schema) == (None, "text")

    def test_a_whole_reply_fallback_that_exhausts_recursion_keeps_the_released_answer(self):
        """A recursive schema over a deeply nested reply makes validation hit the recursion limit.
        The released parser answered text here; the whole-reply fallback must not raise instead."""
        text = "[" * 300 + '"```hello```"' + "]" * 300
        schema = {"type": ["array", "string"], "items": {"$ref": "#"}}
        assert _parse_structured_text(text=text, json_mode=False, json_schema=schema) == (None, "text")

    def test_a_whole_reply_fallback_never_adds_an_error_of_its_own(self, monkeypatch):
        """The fenced block does not parse, and the whole reply cannot be used either: parsing it hits
        the recursion limit, or the plugin's schema is invalid or holds a ``$ref`` that does not
        resolve. The released parser answered text in each case; the fallback must not raise instead."""
        import json

        text = '{"a": "```hello```"}'
        loads = json.loads

        def nested_too_deep(candidate, *args, **kwargs):
            if candidate == text:
                raise RecursionError("maximum recursion depth exceeded while decoding a JSON array")
            return loads(candidate, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(json, "loads", nested_too_deep)
            assert _parse_structured_text(text=text, json_mode=True, json_schema=None) == (None, "text")
        pytest.importorskip("jsonschema")
        for schema in ({"type": "nonsense"}, {"$ref": "#/missing"}):
            assert _parse_structured_text(text=text, json_mode=False, json_schema=schema) == (None, "text")

    def test_a_reply_that_breaks_the_schema_is_an_error(self):
        """With ``jsonschema`` installed, parsed JSON that does not match ``json_schema`` raises."""
        pytest.importorskip("jsonschema")
        schema = {"type": "object", "properties": {"kind": {"type": "string"}}, "required": ["kind"]}
        with pytest.raises(ValueError, match="did not match schema"):
            _parse_structured_text(text='{"kind": 1}', json_mode=False, json_schema=schema)

# ---------------------------------------------------------------------------
# End-to-end facade
# ---------------------------------------------------------------------------

class TestPluginLlmFacade:
    def test_complete_uses_active_model_by_default(self):
        captured: dict = {}

        def fake_caller(**kwargs):
            captured.update(kwargs)
            return "auto", "default", _fake_response("Hello world.")

        llm = make_plugin_llm_for_test(
            plugin_id="my-plugin",
            policy=_TrustPolicy(plugin_id="my-plugin"),
            sync_caller=fake_caller,
        )
        result = llm.complete([{"role": "user", "content": "hi"}])
        assert isinstance(result, PluginLlmCompleteResult)
        assert result.text == "Hello world."
        assert captured["provider_override"] is None
        assert captured["model_override"] is None
        assert captured["profile_override"] is None
        assert result.usage.input_tokens == 4
        assert result.usage.total_tokens == 10

    def test_complete_passes_through_trusted_overrides(self):
        captured: dict = {}

        def fake_caller(**kwargs):
            captured.update(kwargs)
            return "anthropic", "claude-3-opus", _fake_response("ok")

        llm = make_plugin_llm_for_test(
            plugin_id="my-plugin",
            policy=_trusted_policy("my-plugin"),
            sync_caller=fake_caller,
        )
        result = llm.complete(
            [{"role": "user", "content": "hi"}],
            provider="anthropic",
            model="claude-3-opus",
            profile="work",
            agent_id="ada",
            temperature=0.0,
            max_tokens=128,
            timeout=10.0,
            purpose="extract",
        )
        # The recorded provider/model in the result come from the override,
        # since the stub caller echoed those values.
        assert result.provider == "anthropic"
        assert result.model == "claude-3-opus"
        assert captured["provider_override"] == "anthropic"
        assert captured["model_override"] == "claude-3-opus"
        assert captured["profile_override"] == "work"
        assert captured["temperature"] == 0.0
        assert captured["max_tokens"] == 128
        assert captured["timeout"] == 10.0

    @pytest.mark.parametrize(("content", "reasoning", "text"), [
        (None, {"reasoning_content": "the summary"}, "the summary"),
        ("", {"reasoning": "the summary"}, "the summary"),
        (" kept as sent ", {"reasoning": "thinking"}, " kept as sent "),
        ([{"type": "refusal"}], {"reasoning": "thinking"}, ""),
        (None, {}, ""),
    ])
    def test_a_reasoning_only_reply_is_the_text_of_a_plain_completion(self, content, reasoning, text):
        response = _fake_response(content)
        vars(response.choices[0].message).update(reasoning)

        async def acall(**_kwargs):
            return "auto", "default", response

        llm = make_plugin_llm_for_test(
            plugin_id="my-plugin", policy=_TrustPolicy(plugin_id="my-plugin"),
            sync_caller=lambda **_kwargs: ("auto", "default", response), async_caller=acall)
        messages = [{"role": "user", "content": "hi"}]
        assert llm.complete(messages).text == asyncio.run(llm.acomplete(messages)).text == text

    def test_reasoning_never_answers_a_structured_call(self):
        response = _fake_response(None)
        response.choices[0].message.reasoning = '```json\n{"draft": 1}\n```'
        llm = make_plugin_llm_for_test(
            plugin_id="my-plugin", policy=_TrustPolicy(plugin_id="my-plugin"),
            sync_caller=lambda **_kwargs: ("auto", "default", response))
        result = llm.complete_structured(
            instructions="Extract", input=[PluginLlmTextInput(text="x")], json_schema={"required": ["final"]})
        assert (result.text, result.parsed, result.content_type) == ("", None, "text")

    def test_complete_structured_returns_parsed_json(self):
        def fake_caller(**_kwargs):
            return "openai", "gpt-4o", _fake_response(
                '{"language": "French", "is_question": true, "confidence": 0.99}'
            )

        llm = make_plugin_llm_for_test(
            plugin_id="my-plugin",
            policy=_TrustPolicy(plugin_id="my-plugin"),
            sync_caller=fake_caller,
        )
        result = llm.complete_structured(
            instructions="Detect language",
            input=[PluginLlmTextInput(text="Comment ça va?")],
            json_mode=True,
        )
        assert isinstance(result, PluginLlmStructuredResult)
        assert result.parsed == {
            "language": "French",
            "is_question": True,
            "confidence": 0.99,
        }
        assert result.content_type == "json"

    def test_complete_structured_with_image_passes_image_url_part(self):
        captured: dict = {}

        def fake_caller(**kwargs):
            captured.update(kwargs)
            return "openai", "gpt-4o", _fake_response('{"caption": "ok"}')

        llm = make_plugin_llm_for_test(
            plugin_id="my-plugin",
            policy=_TrustPolicy(plugin_id="my-plugin"),
            sync_caller=fake_caller,
        )
        png = b"fake-bytes"
        llm.complete_structured(
            instructions="Caption this",
            input=[PluginLlmImageInput(data=png, mime_type="image/png")],
            json_mode=True,
        )
        msgs = captured["messages"]
        user_msg = next(m for m in msgs if m["role"] == "user")
        image_parts = [p for p in user_msg["content"] if p.get("type") == "image_url"]
        assert len(image_parts) == 1
        assert image_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")

# ---------------------------------------------------------------------------
# Native tool-choice callback
# ---------------------------------------------------------------------------

_TOOL = {"type": "function", "function": {"name": "lookup", "description": "Look up a record", "parameters": {"type": "object"}}}


def test_complete_with_tools_preserves_native_proposal_and_host_route():
    captured = {}
    response = _fake_response(None)
    response.choices[0].message.tool_calls = [SimpleNamespace(
        id="call_original", type="function", function=SimpleNamespace(name="lookup", arguments='{"q":"one"}'))]

    def caller(**kw):
        captured.update(kw)
        return "openrouter", "actual-model", response

    llm = make_plugin_llm_for_test(plugin_id="my-plugin", policy=_trusted_policy("my-plugin"), sync_caller=caller)
    result = llm.complete_with_tools([{"role": "user", "content": "find"}], [_TOOL],
                                     provider="openrouter", model="chosen", timeout=12, purpose="choice")
    assert [(c.id, c.name, c.arguments) for c in result.tool_calls] == [("call_original", "lookup", '{"q":"one"}')]
    assert result.text == ""
    assert (result.provider, result.model, result.usage.total_tokens) == ("openrouter", "actual-model", 10)
    assert result.audit["purpose"] == "choice"
    assert captured["tools"] == [_TOOL]
    assert (captured["provider_override"], captured["model_override"], captured["timeout"]) == ("openrouter", "chosen", 12)


def test_complete_with_tools_keeps_plain_reply_without_calls():
    llm = make_plugin_llm_for_test(plugin_id="p", policy=_TrustPolicy(plugin_id="p"),
                                   sync_caller=lambda **kw: ("auto", "m", _fake_response("Direct answer")))
    result = llm.complete_with_tools([{"role": "user", "content": "answer"}], [_TOOL])
    assert (result.text, result.tool_calls) == ("Direct answer", [])


@pytest.mark.parametrize("bad_tools", [
    [], [{"type": "function", "function": {"name": "lookup"}}],
    [_TOOL, _TOOL], [{"type": "function", "function": {"name": "", "parameters": {}}}],
    [{"type": "web", "function": {"name": "lookup", "parameters": {}}}],
])
def test_complete_with_tools_rejects_invalid_offer_before_provider(bad_tools):
    llm = make_plugin_llm_for_test(plugin_id="p", policy=_TrustPolicy(plugin_id="p"),
                                   sync_caller=lambda **kw: pytest.fail("provider invoked"))
    with pytest.raises(ValueError):
        llm.complete_with_tools([{"role": "user", "content": "x"}], bad_tools)


@pytest.mark.parametrize("name,arguments,call_id", [
    ("other", "{}", "id"), ("lookup", {"q": "x"}, "id"),
    ("lookup", "not-json", "id"), ("lookup", "[]", "id"),
    ("lookup", "{}", ""),
])
def test_complete_with_tools_refuses_malformed_provider_call(name, arguments, call_id):
    response = _fake_response(None)
    response.choices[0].message.tool_calls = [SimpleNamespace(
        id=call_id, type="function", function=SimpleNamespace(name=name, arguments=arguments))]
    llm = make_plugin_llm_for_test(plugin_id="p", policy=_TrustPolicy(plugin_id="p"),
                                   sync_caller=lambda **kw: ("auto", "m", response))
    with pytest.raises(ValueError):
        llm.complete_with_tools([{"role": "user", "content": "x"}], [_TOOL])


def test_complete_with_tools_applies_trust_gate_before_provider():
    llm = make_plugin_llm_for_test(plugin_id="p", policy=_TrustPolicy(plugin_id="p"),
                                   sync_caller=lambda **kw: pytest.fail("provider invoked"))
    with pytest.raises(PluginLlmTrustError):
        llm.complete_with_tools([{"role": "user", "content": "x"}], [_TOOL], model="other")


def test_complete_with_tools_host_transport_forwards_native_schemas(monkeypatch):
    import agent.auxiliary_client as auxiliary

    captured = {}

    def host_call(**kw):
        captured.update(kw)
        response = _fake_response(None)
        response.choices[0].message.tool_calls = [SimpleNamespace(
            id="host-id", type="function", function=SimpleNamespace(name="lookup", arguments="{}"))]
        response.model = "host-model"
        return response

    monkeypatch.setattr(auxiliary, "call_llm", host_call)
    llm = make_plugin_llm_for_test(plugin_id="p", policy=_trusted_policy("p"))
    result = llm.complete_with_tools([{"role": "user", "content": "x"}], [_TOOL],
                                     provider="openrouter", model="choice", timeout=9)
    assert captured["tools"] == [_TOOL]
    assert (captured["provider"], captured["model"], captured["timeout"]) == ("openrouter", "choice", 9)
    assert (result.tool_calls[0].id, result.model) == ("host-id", "host-model")


# ---------------------------------------------------------------------------
# Async surface
# ---------------------------------------------------------------------------

class TestAsyncSurface:

    def test_acomplete_structured_parses_json(self):
        async def fake_async(**_kwargs):
            return "openai", "gpt-4o", _fake_response('{"x": 42}')

        llm = make_plugin_llm_for_test(
            plugin_id="my-plugin",
            policy=_TrustPolicy(plugin_id="my-plugin"),
            async_caller=fake_async,
        )

        async def _run() -> PluginLlmStructuredResult:
            return await llm.acomplete_structured(
                instructions="Extract x",
                input=[PluginLlmTextInput(text="data")],
                json_mode=True,
            )

        result = asyncio.run(_run())
        assert result.parsed == {"x": 42}
        assert result.content_type == "json"

# ---------------------------------------------------------------------------
# Config-driven trust gate (round-trip via plugins.entries.<id>.llm)
# ---------------------------------------------------------------------------

class TestConfigDrivenPolicy:
    def test_policy_loaded_from_yaml(self, tmp_path, monkeypatch):
        from agent.plugin_llm import _resolve_trust_policy

        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        (hermes_home / "config.yaml").write_text(
            """
plugins:
  entries:
    my-plugin:
      llm:
        allow_provider_override: true
        allowed_providers: [openrouter, anthropic]
        allow_model_override: true
        allowed_models:
          - openai/gpt-4o-mini
          - anthropic/claude-3-5-haiku
        allow_profile_override: false
""",
            encoding="utf-8",
        )
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))
        from hermes_cli import config as _config_mod
        _config_mod._config_cache = None  # type: ignore[attr-defined]

        policy = _resolve_trust_policy("my-plugin")
        assert policy.allow_provider_override is True
        assert policy.allow_model_override is True
        assert policy.allow_profile_override is False
        assert policy.allowed_providers == frozenset({"openrouter", "anthropic"})
        assert policy.allowed_models == frozenset({
            "openai/gpt-4o-mini", "anthropic/claude-3-5-haiku",
        })

    @pytest.mark.parametrize("flag", ["provider", "model", "agent_id", "profile", "task"])
    def test_a_quoted_override_flag_means_what_it_says(self, tmp_path, monkeypatch, flag):
        from agent.plugin_llm import _resolve_trust_policy

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        for value, allowed in (("false", False), ("off", False), ("0", False), ("true", True), ("yes", True)):
            (tmp_path / "config.yaml").write_text(
                f'plugins:\n  entries:\n    my-plugin:\n      llm:\n        allow_{flag}_override: "{value}"\n',
                encoding="utf-8")
            assert getattr(_resolve_trust_policy("my-plugin"), f"allow_{flag}_override") is allowed, value

    def test_missing_plugin_entry_yields_default_deny(self, tmp_path, monkeypatch):
        from agent.plugin_llm import _resolve_trust_policy

        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        (hermes_home / "config.yaml").write_text("plugins: {}\n", encoding="utf-8")
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))
        from hermes_cli import config as _config_mod
        _config_mod._config_cache = None  # type: ignore[attr-defined]

        policy = _resolve_trust_policy("never-configured")
        assert policy.allow_provider_override is False
        assert policy.allow_model_override is False
        assert policy.allow_profile_override is False
        assert policy.allow_agent_id_override is False

# ---------------------------------------------------------------------------
# Plugin context wiring
# ---------------------------------------------------------------------------

class TestPluginContextIntegration:

    def test_ctx_llm_uses_manifest_key_for_policy(self):
        from hermes_cli.plugins import PluginContext, PluginManifest, PluginManager

        manifest = PluginManifest(
            name="bare-name", source="test", key="image_gen/openai"
        )
        manager = PluginManager()
        ctx = PluginContext(manifest, manager)
        assert ctx.llm._plugin_id == "image_gen/openai"  # type: ignore[attr-defined]

# ---------------------------------------------------------------------------
# Attribution (result.provider / result.model / audit log)
# ---------------------------------------------------------------------------

class TestAttribution:
    """Verifies that the result object and the audit log carry the real
    provider/model that ``call_llm`` ended up using, NOT the placeholder
    fallbacks ('auto', 'default') from earlier drafts."""

    def test_response_model_wins_over_model_override(self):
        """Providers often canonicalise the model name (e.g. ``gpt-4o``
        → ``gpt-4o-2024-08-06``). Whatever they actually returned wins
        for the recorded model so the audit log reflects reality."""
        from agent.plugin_llm import _resolve_attribution

        response = SimpleNamespace(model="gpt-4o-2024-08-06", choices=[])
        provider, model = _resolve_attribution(
            provider_override="openrouter",
            model_override="openai/gpt-4o",
            response=response,
        )
        assert model == "gpt-4o-2024-08-06"
        # Provider override is unaffected by response.model.
        assert provider == "openrouter"

    def test_response_model_used_even_when_no_overrides(self, monkeypatch):
        """The provider's canonical model name should still flow through
        when no overrides are set."""
        from agent import plugin_llm
        import agent.auxiliary_client as ac

        monkeypatch.setattr(ac, "_read_main_provider", lambda: "openrouter")
        monkeypatch.setattr(ac, "_read_main_model", lambda: "openai/gpt-4o")

        response = SimpleNamespace(model="openai/gpt-4o-2024-08-06", choices=[])
        provider, model = plugin_llm._resolve_attribution(
            provider_override=None,
            model_override=None,
            response=response,
        )
        assert provider == "openrouter"
        assert model == "openai/gpt-4o-2024-08-06"

# ---------------------------------------------------------------------------
# Hook-mode integration (ctx.llm called from a post_tool_call callback)
# ---------------------------------------------------------------------------
