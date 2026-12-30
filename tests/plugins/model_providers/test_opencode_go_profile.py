"""Unit tests for OpenCode Go reasoning-control wiring."""

from __future__ import annotations

import pytest
from datetime import UTC


@pytest.fixture
def opencode_go_profile():
    """Resolve the registered OpenCode Go provider profile."""
    import model_tools
    import providers

    profile = providers.get_provider_profile("opencode-go")
    assert profile is not None, "opencode-go provider profile must be registered"
    return profile


@pytest.fixture
def opencode_zen_profile():
    """Resolve the registered OpenCode Zen provider profile."""
    import model_tools
    import providers

    profile = providers.get_provider_profile("opencode-zen")
    assert profile is not None, "opencode-zen provider profile must be registered"
    return profile


class TestOpenCodeZenOxReasoning:
    """Ox Alpha Free uses OpenCode Zen's native reasoning_effort control."""

    @pytest.mark.parametrize("reasoning_config", [None, {"enabled": False}])
    def test_unset_or_disabled_preserves_server_default(
        self, opencode_zen_profile, reasoning_config
    ):
        extra_body, top_level = opencode_zen_profile.build_api_kwargs_extras(
            reasoning_config=reasoning_config,
            model="x-preview-f-free",
        )
        assert extra_body == {}
        assert top_level == {}

    def test_other_zen_models_are_untouched(self, opencode_zen_profile):
        extra_body, top_level = opencode_zen_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "max"},
            model="gemini-3-flash",
        )
        assert extra_body == {}
        assert top_level == {}

    def test_max_reaches_chat_completions_request(self, opencode_zen_profile):
        from agent.transports.chat_completions import ChatCompletionsTransport

        kwargs = ChatCompletionsTransport().build_kwargs(
            model="x-preview-f-free",
            messages=[{"role": "user", "content": "ping"}],
            tools=None,
            provider_profile=opencode_zen_profile,
            reasoning_config={"enabled": True, "effort": "max"},
            base_url="https://opencode.ai/zen/v1",
        )
        assert "extra_body" not in kwargs
        assert kwargs["reasoning_effort"] == "max"

    def test_unsupported_efforts_clamp_to_wire_vocabulary(self, opencode_zen_profile):
        """medium/xhigh are not on Ox Alpha's wire (400 raw); they must clamp
        to the nearest supported level, never pass through."""
        for requested, expected in (("medium", "low"), ("xhigh", "max")):
            _, top_level = opencode_zen_profile.build_api_kwargs_extras(
                reasoning_config={"enabled": True, "effort": requested},
                model="x-preview-f-free",
            )
            assert top_level == {"reasoning_effort": expected}, requested


class TestOpenCodeGoKimiReasoning:
    """Kimi K2 models use Moonshot's thinking + reasoning_effort shape on OpenCode Go."""

    def test_disabled_emits_thinking_disabled_without_effort(self, opencode_go_profile):
        extra_body, top_level = opencode_go_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": False},
            model="kimi-k2.6",
        )
        assert extra_body == {"thinking": {"type": "disabled"}}
        assert top_level == {}

    def test_minimal_effort_clamps_to_low(self, opencode_go_profile):
        # "minimal" is below Moonshot's floor — the shared clamp degrades it
        # to "low" (nearest supported) instead of dropping the ask and
        # leaving the server default (which was MORE thinking than asked).
        extra_body, top_level = opencode_go_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "minimal"},
            model="kimi-k2.6",
        )
        assert extra_body == {}
        assert top_level == {"reasoning_effort": "low"}

    @pytest.mark.parametrize(
        "effort",
        [
            "xhigh",
            "max",
        ],
    )
    def test_strong_efforts_clamp_to_high(self, opencode_go_profile, effort):
        extra_body, top_level = opencode_go_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": effort},
            model="moonshotai/kimi-k2.6",
        )
        assert extra_body == {}
        assert top_level == {"reasoning_effort": "high"}

    def test_low_and_medium_pass_through(self, opencode_go_profile):
        for effort in ("low", "medium"):
            extra_body, top_level = opencode_go_profile.build_api_kwargs_extras(
                reasoning_config={"enabled": True, "effort": effort},
                model="kimi-k2.5",
            )
            assert extra_body == {}
            assert top_level == {"reasoning_effort": effort}

    def test_no_config_preserves_server_default(self, opencode_go_profile):
        extra_body, top_level = opencode_go_profile.build_api_kwargs_extras(
            reasoning_config=None,
            model="kimi-k2.6",
        )
        assert extra_body == {}
        assert top_level == {}


class TestOpenCodeGoDeepSeekThinking:
    """DeepSeek V4 models use DeepSeek-style thinking controls on OpenCode Go."""


    def test_xhigh_and_max_normalize_to_max(self, opencode_go_profile):
        for effort in ("xhigh", "max"):
            extra_body, top_level = opencode_go_profile.build_api_kwargs_extras(
                reasoning_config={"enabled": True, "effort": effort},
                model="deepseek/deepseek-v4-pro",
            )
            assert extra_body == {}
            assert top_level == {"reasoning_effort": "max"}

    @pytest.mark.parametrize("model", ["deepseek-flash", "deepseek/deepseek-flash"])
    def test_version_less_canonical_id_gets_the_controls(self, opencode_go_profile, model):
        """The canonical version-less Flash id must reach the wire like the versioned ids:
        the asked effort, and an explicit thinking-off when reasoning is disabled."""
        _, top_level = opencode_go_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "high"},
            model=model,
        )
        assert top_level == {"reasoning_effort": "high"}
        extra_body, top_level = opencode_go_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": False},
            model=model,
        )
        assert extra_body == {"thinking": {"type": "disabled"}}
        assert top_level == {}


class TestOpenCodeGoGLM52Reasoning:
    """GLM-5.2 uses its native high/max reasoning_effort knob on OpenCode Go."""


    @pytest.mark.parametrize("model", ["glm-5-2", "glm-5p2"])
    def test_alias_spellings_recognized(self, opencode_go_profile, model):
        _extra_body, top_level = opencode_go_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "max"},
            model=model,
        )
        assert top_level == {"reasoning_effort": "max"}


class TestOpenCodeGoModelGating:
    """Other OpenCode Go models must not receive Kimi/DeepSeek/GLM controls."""

    @pytest.mark.parametrize(
        "model",
        [
            "glm-5.1",
            "glm-5",
            "qwen3.6-plus",
            "minimax-m2.7",
            "deepseek-v3.1",
            "deepseek-chat",
            "",
            None,
        ],
    )
    def test_non_target_models_emit_nothing(self, opencode_go_profile, model):
        extra_body, top_level = opencode_go_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "high"},
            model=model,
        )
        assert extra_body == {}
        assert top_level == {}


class TestOpenCodeGoFullKwargsIntegration:
    """End-to-end transport kwargs include the profile-provided controls."""

    def test_kimi_reasoning_reaches_extra_body_and_top_level(self, opencode_go_profile):
        from agent.transports.chat_completions import ChatCompletionsTransport

        kwargs = ChatCompletionsTransport().build_kwargs(
            model="kimi-k2.6",
            messages=[{"role": "user", "content": "ping"}],
            tools=None,
            provider_profile=opencode_go_profile,
            reasoning_config={"enabled": True, "effort": "high"},
            base_url="https://opencode.ai/zen/go/v1",
        )
        assert "extra_body" not in kwargs
        assert kwargs["reasoning_effort"] == "high"

    def test_deepseek_thinking_reaches_extra_body_and_top_level(
        self, opencode_go_profile
    ):
        from agent.transports.chat_completions import ChatCompletionsTransport

        kwargs = ChatCompletionsTransport().build_kwargs(
            model="deepseek-v4-pro",
            messages=[{"role": "user", "content": "ping"}],
            tools=None,
            provider_profile=opencode_go_profile,
            reasoning_config={"enabled": True, "effort": "high"},
            base_url="https://opencode.ai/zen/go/v1",
        )
        assert "extra_body" not in kwargs
        assert kwargs["reasoning_effort"] == "high"



def test_opencode_go_plan_windows_reach_usage_through_profile_hook(opencode_go_profile, monkeypatch):
    """The Go plan's rolling/weekly/monthly windows feed /usage via the profile hook — no core table entry."""
    from datetime import datetime, timezone

    from agent.account_usage import fetch_account_usage

    class _Response:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"usage": {
                "rolling": {"status": "ok", "percent": 3, "resetsAt": "2026-09-16T21:44:55.176Z"},
                "weekly": {"status": "ok", "percent": 2, "resetsAt": "2026-09-21T00:00:00.176Z"},
                "monthly": {"status": "ok", "percent": 2, "resetsAt": "2026-10-13T02:13:38.176Z"},
            }}

    class _Client:
        def __init__(self, timeout=None):
            self.urls = []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get(self, url, headers=None):
            self.urls.append(url)
            return _Response()

    monkeypatch.setattr("httpx.Client", _Client)
    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider",
        # /v1 stripped, as anthropic_messages routing leaves it — the hook must not reuse this base_url.
        lambda requested, explicit_base_url=None, explicit_api_key=None: {
            "provider": "opencode-go", "base_url": "https://opencode.ai/zen/go", "api_key": "sk-test"},
    )

    snapshot = fetch_account_usage("opencode-go")

    assert snapshot is not None and snapshot.provider == "opencode-go"
    assert [(w.label, w.used_percent) for w in snapshot.windows] == [
        ("Rolling window", 3.0), ("Weekly", 2.0), ("Monthly", 2.0)]
    assert snapshot.windows[0].reset_at == datetime(2026, 9, 16, 21, 44, 55, 176000, tzinfo=UTC)


def test_go_usage_never_coerces_a_command_key_or_resolves_an_ambient_replacement(opencode_go_profile, monkeypatch):
    from agent.account_usage import fetch_account_usage
    from agent.command_token_source import CommandTokenSource

    conversions = []

    class EmptyKey(CommandTokenSource):
        def __str__(self):
            conversions.append(True)
            return ""

    key = EmptyKey("synthetic-never-run")
    monkeypatch.setattr("agent.command_token_source._mint", lambda *a: pytest.fail("unexpected mint"))
    monkeypatch.setattr("httpx.Client.get", lambda *a, **kw: pytest.fail("unexpected request"))
    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider",
                        lambda **kw: pytest.fail("ambient credential lookup"))
    assert fetch_account_usage(opencode_go_profile.name, api_key=key) is None
    assert opencode_go_profile.fetch_account_usage(api_key=key) is None
    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", lambda **kw: {"api_key": key})
    assert opencode_go_profile.fetch_account_usage() is None
    assert not conversions



_TOOL_RESULT_MESSAGES = [
    {"role": "user", "content": "Give the tool result."},
    {"role": "assistant", "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "echo", "arguments": "{}"}}
    ]},
    {"role": "tool", "tool_call_id": "call_1", "content": "hola-subq"},
]


def _responses_wire_payload(*, model, provider, base_url, reasoning_config):
    """Serialized JSON body of a real Responses request, captured at the HTTP layer.

    Builds kwargs through the real transport, then sends them through the OpenAI
    SDK against an ``httpx.MockTransport`` — no network, no authenticated call.
    """
    import httpx
    from openai import OpenAI

    from agent.transports.codex import ResponsesApiTransport

    captured = {}

    def capture(request):
        captured["method"] = request.method
        captured["path"] = request.url.path
        import json as _json

        captured["payload"] = _json.loads(request.content)
        return httpx.Response(200, json={"id": "resp_local", "object": "response"})

    request = ResponsesApiTransport().build_kwargs(
        model, _TOOL_RESULT_MESSAGES, provider=provider, base_url=base_url,
        reasoning_config=reasoning_config,
    )
    with OpenAI(api_key="local-test-key", base_url=base_url, max_retries=0,
               http_client=httpx.Client(transport=httpx.MockTransport(capture))) as sdk:
        assert sdk.responses.create(**request).id == "resp_local"
    return captured


class TestOpenCodeGoResponsesEffortVocabulary:
    """muse-ember/subq on Go are Responses-only and announce ``max`` in the Go catalog.

    Without a profile declaration the Responses transport clamped onto the legacy
    Codex ladder, demoting a configured ``max`` to ``xhigh`` (and ``minimal`` to
    ``low``) on the wire even though the relay accepts both. These tests assert
    on the serialized HTTP JSON (``reasoning.effort``), not the internal clamp.
    """

    @pytest.mark.parametrize("model", ["muse-ember-1.1", "muse-ember-1.1-free", "opencode-go/muse-ember-1.1"])
    def test_muse_ember_declares_full_announced_vocabulary(self, opencode_go_profile, model):
        assert opencode_go_profile.supported_reasoning_efforts(model) == (
            "minimal", "low", "medium", "high", "xhigh", "max")

    @pytest.mark.parametrize("model", ["subq-savant-1.4", "subq-savant-1.4-free", "subq-savant-1.5"])
    def test_subq_declares_announced_vocabulary(self, opencode_go_profile, model):
        assert opencode_go_profile.supported_reasoning_efforts(model) == ("low", "high", "max")

    @pytest.mark.parametrize("model", ["glm-5.2", "deepseek-v4-pro", "", None])
    def test_other_go_models_keep_default_ladder(self, opencode_go_profile, model):
        assert opencode_go_profile.supported_reasoning_efforts(model) is None

    @pytest.mark.parametrize("effort", ["minimal", "high", "xhigh", "max"])
    def test_configured_effort_reaches_responses_wire_json(self, opencode_go_profile, effort):
        from hermes_cli.runtime_provider import resolve_runtime_provider
        from hermes_constants import resolve_reasoning_config

        model = "muse-ember-1.1"
        config = {"agent": {"reasoning_effort": effort}}
        runtime = resolve_runtime_provider(
            requested="opencode-go", explicit_api_key="local-test-key", target_model=model)
        assert runtime["api_mode"] == "codex_responses"

        captured = _responses_wire_payload(
            model=model, provider=runtime["provider"], base_url=runtime["base_url"],
            reasoning_config=resolve_reasoning_config(config, model),
        )
        assert captured["method"] == "POST"
        assert captured["path"] == "/zen/go/v1/responses"
        payload = captured["payload"]
        assert payload["model"] == model
        assert payload["reasoning"]["effort"] == effort
        outputs = [item["output"] for item in payload["input"] if item["type"] == "function_call_output"]
        assert outputs == ["hola-subq"]

    @pytest.mark.parametrize("model", ["muse-ember-1.1-free", "subq-savant-1.4-free"])
    def test_max_is_not_demoted_to_xhigh_on_the_wire(self, opencode_go_profile, model):
        from hermes_cli.runtime_provider import resolve_runtime_provider
        from hermes_constants import resolve_reasoning_config

        runtime = resolve_runtime_provider(
            requested="opencode-go", explicit_api_key="local-test-key", target_model=model)
        captured = _responses_wire_payload(
            model=model, provider=runtime["provider"], base_url=runtime["base_url"],
            reasoning_config=resolve_reasoning_config({"agent": {"reasoning_effort": "max"}}, model),
        )
        assert captured["payload"]["reasoning"]["effort"] == "max"

    def test_delegation_model_map_effort_survives_to_wire_json(self, opencode_go_profile, monkeypatch):
        """The real delegation chain for a ``model_map`` option, end to wire JSON.

        The official model_map plugin is not in this repo; this registers a
        minimal provider with the same name and contract (``options`` in
        ``delegation.backends.model_map``, one named route per task) so core's
        real ``resolve_task_routes`` -> ``_route_overrides`` ->
        ``_resolve_child_runtime`` chain runs unmodified. Only a fake API key
        (env) and the HTTP transport (MockTransport) are stubbed — no
        authenticated network call, no simulated provider resolution.
        """
        from types import SimpleNamespace

        from agent.delegation_provider import DelegationProvider
        from agent.delegation_registry import _registry
        from agent.subagents.config import _resolve_child_runtime
        from agent.subagents.routes import resolve_task_routes
        from agent.subagents.spawn import _route_overrides

        class ModelMap(DelegationProvider):
            @property
            def name(self):
                return "model_map"

            def task_parameters(self, config):
                options = self.settings(config).get("options") or []
                return {"option": {"type": "string", "enum": [o["name"] for o in options]}}

            def route_task(self, task, config):
                for option in self.settings(config).get("options") or []:
                    if option["name"] == task.get("option"):
                        return {"provider": option["provider"], "model": option["model"],
                                "reasoning_effort": option.get("reasoning_effort"),
                                "label": option["name"]}
                return dict(config)

        plugin = ModelMap()
        _registry.register(plugin)
        monkeypatch.setenv("OPENCODE_GO_API_KEY", "local-test-key")
        config = {
            "backend": "model_map",
            "backends": {"model_map": {"options": [
                {"name": "ember", "provider": "opencode-go", "model": "muse-ember-1.1",
                 "reasoning_effort": "max"},
            ]}},
        }
        parent = SimpleNamespace(
            model="parent-model", provider="openrouter", base_url="https://openrouter.ai/api/v1",
            reasoning_config={"enabled": True, "effort": "low"}, request_overrides={})
        try:
            routes, error = resolve_task_routes(
                [{"goal": "Check the tool result", "option": "ember"}], config, parent)
            assert error is None and len(routes) == 1, (routes, error)
            route, = routes
            assert route.error is None, route.error
            assert (route.backend, route.reasoning_effort) == ("model_map", "max")

            route_args = _route_overrides(route)
            # Keys only _build_child_agent consumes; the runtime resolver takes the rest.
            for argument in ("profile_home", "route_instructions", "route_toolsets",
                             "override_request_overrides", "override_service_tier"):
                route_args.pop(argument)
            child = _resolve_child_runtime(parent, config, None, model=route.creds["model"], **route_args)
        finally:
            _registry.restore_registration("model_map", plugin, None)

        assert child["api_mode"] == "codex_responses"
        assert child["provider"] == "opencode-go"
        captured = _responses_wire_payload(
            model=child["model"], provider=child["provider"], base_url=child["base_url"],
            reasoning_config=child["reasoning_config"],
        )
        assert captured["method"] == "POST"
        assert captured["path"] == "/zen/go/v1/responses"
        payload = captured["payload"]
        assert payload["model"] == "muse-ember-1.1"
        assert payload["reasoning"]["effort"] == "max"
        outputs = [item["output"] for item in payload["input"] if item["type"] == "function_call_output"]
        assert outputs == ["hola-subq"]
