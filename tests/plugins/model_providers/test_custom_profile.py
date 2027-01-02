"""Unit tests for the custom provider profile's reasoning wiring.

``provider=custom`` covers any OpenAI-compatible endpoint the user points
Hermes at — local Ollama, vLLM, llama.cpp, and hosted reasoning APIs like
GLM-5.2 on Volcengine ARK. Before #57601's salvage, ``CustomProfile`` emitted
nothing when reasoning was *enabled*, so a configured ``reasoning_effort``
was silently dropped for every custom endpoint.

These tests pin the wire-shape contract:
    - disabled on Ollama  → extra_body.think = False + reasoning_effort=none
    - disabled elsewhere  → reasoning_effort=none, no think (strict APIs 422)
    - enabled + effort    → top-level reasoning_effort (native OpenAI-compat
                          format GLM/ARK expect), passed through verbatim
                          including ``max``/``xhigh``
    - enabled + no effort → nothing emitted (endpoint's server default applies)
    - ollama_num_ctx      → extra_body.options.num_ctx, orthogonal to reasoning
"""

from __future__ import annotations

import pytest


@pytest.fixture
def custom_profile():
    """Resolve the registered custom profile via the global registry.

    Importing ``model_tools`` triggers plugin discovery, which registers the
    ``custom`` profile. Going through ``get_provider_profile`` keeps the test
    honest — if the registered class is ever downgraded to a plain
    ``ProviderProfile``, the assertions below collapse.
    """
    import tools.schemas
    import providers

    profile = providers.get_provider_profile("custom")
    assert profile is not None, "custom provider profile must be registered"
    return profile


class TestCustomReasoningWireShape:
    """``build_api_kwargs_extras`` produces the correct wire format."""

    def test_no_reasoning_config_emits_nothing(self, custom_profile):
        """Unset reasoning → omit everything so the endpoint's default applies."""
        eb, tl = custom_profile.build_api_kwargs_extras(
            reasoning_config=None, model="glm-5.2"
        )
        assert eb == {}
        assert tl == {}

    def test_disabled_sends_think_false(self, custom_profile):
        """enabled=False on an Ollama URL → reasoning_effort='none' + think=False.

        Both fields are required on Ollama: /v1/chat/completions silently
        ignores extra_body.think (only /api/chat honours it — ollama#14820)
        but respects top-level reasoning_effort (#25758). think=False stays
        for proxies and the native /api/chat path.
        """
        eb, tl = custom_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": False},
            model="qwen3",
            base_url="http://127.0.0.1:11434/v1",
        )
        assert eb == {"think": False}
        assert tl == {"reasoning_effort": "none"}

    def test_effort_none_sends_think_false(self, custom_profile):
        """effort='none' is the disable alias → same dual emission on Ollama."""
        eb, tl = custom_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "none"},
            model="qwen3",
            base_url="http://localhost:11434/v1",
        )
        assert eb == {"think": False}
        assert tl == {"reasoning_effort": "none"}

    def test_disabled_omits_think_without_base_url(self, custom_profile):
        """Unknown custom endpoint — do not send the Ollama-only flag."""
        eb, tl = custom_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": False}, model="glm-5.2"
        )
        assert "think" not in eb
        assert tl == {"reasoning_effort": "none"}

    @pytest.mark.parametrize(
        "base_url",
        [
            "http://127.0.0.1:8080/v1",
            "http://localhost:1234/v1",
            "https://api.groq.com/openai/v1",
        ],
    )
    def test_disabled_omits_think_on_non_ollama_relays(self, custom_profile, base_url):
        eb, tl = custom_profile.build_api_kwargs_extras(
            reasoning_config={"effort": "none"},
            model="llama3",
            base_url=base_url,
        )
        assert "think" not in eb
        assert tl == {"reasoning_effort": "none"}

    def test_disabled_sends_think_false_on_ollama_cloud_host(self, custom_profile):
        eb, tl = custom_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": False},
            model="qwen3",
            base_url="https://ollama.com/v1",
        )
        assert eb == {"think": False}
        assert tl == {"reasoning_effort": "none"}

    @pytest.mark.parametrize(
        "base_url",
        [
            "http://myhost:99999/v1",  # out-of-range port: OpenAI client accepts it
            "http://localhost:80a/v1",  # non-integer port
            "http://localhost:11434./v1",  # trailing-dot port
        ],
    )
    def test_malformed_port_does_not_raise(self, custom_profile, base_url):
        """Malformed ports must not raise — urlparse's ``port`` is ValueError-happy.

        The OpenAI client accepts ``http://myhost:99999/v1`` at construction
        (only httpx fails later), so these URLs reach ``build_api_kwargs_extras``
        in production. The heuristic must treat them as non-Ollama rather than
        killing the kwargs build.
        """
        eb, tl = custom_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": False},
            model="qwen3",
            base_url=base_url,
        )
        assert "think" not in eb
        assert tl == {"reasoning_effort": "none"}

    @pytest.mark.parametrize(
        "effort", ["minimal", "low", "medium", "high", "xhigh", "max"]
    )
    def test_enabled_effort_goes_top_level(self, custom_profile, effort):
        """enabled + effort → TOP-LEVEL reasoning_effort, passed through verbatim.

        GLM-5.2/ARK and OpenAI-compatible reasoning APIs read reasoning_effort
        as a top-level string, not nested in extra_body. ``max`` is GLM's
        native deep-reasoning level and must survive.
        """
        eb, tl = custom_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": effort}, model="glm-5.2"
        )
        assert tl == {"reasoning_effort": effort}
        assert "reasoning_effort" not in eb
        assert "think" not in eb


    @pytest.mark.parametrize(
        "reasoning_config, expected",
        [({"enabled": True, "effort": "high"}, "default"), ({"enabled": False, "effort": "medium"}, "none")],
    )
    def test_groq_host_clamps_effort_to_groq_vocabulary(self, custom_profile, reasoning_config, expected):
        """api.groq.com accepts top-level reasoning_effort only as 'none' / 'default' (#75089).

        Drives the main transport so the clamp is proven where production reads it.
        """
        from agent.transports.chat_completions import ChatCompletionsTransport

        kwargs = ChatCompletionsTransport().build_kwargs(
            model="qwen/qwen3.6-27b", messages=[{"role": "user", "content": "ping"}], tools=None,
            provider_profile=custom_profile, reasoning_config=reasoning_config,
            base_url="https://api.groq.com/openai/v1", provider_name="custom",
        )
        assert kwargs["reasoning_effort"] == expected
        assert "think" not in kwargs.get("extra_body", {}) and "reasoning" not in kwargs.get("extra_body", {})


class TestCustomReasoningWithNumCtx:
    """Ollama num_ctx and reasoning are independent and compose."""

    def test_num_ctx_alone(self, custom_profile):
        eb, tl = custom_profile.build_api_kwargs_extras(
            reasoning_config=None, ollama_num_ctx=8192, model="qwen3"
        )
        assert eb == {"options": {"num_ctx": 8192}}
        assert tl == {}


def _write_custom_provider_config(
    base_url: str,
    model: str,
    model_cfg: dict,
    *,
    extra_body: dict | None = None,
) -> None:
    import hermes_yaml as yaml
    from hermes_constants import get_hermes_home

    entry: dict = {"api": base_url, "models": {model: model_cfg}}
    if extra_body is not None:
        entry["extra_body"] = extra_body
    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(yaml.safe_dump({"providers": {"omlx": entry}}))


class TestCustomThinkingFieldOverride:
    """Per-model thinking_field/thinking_subkey config overrides."""

    def test_thinking_field_with_subkey(self, custom_profile):
        """Model with thinking_field + thinking_subkey emits nested structure."""
        base_url = "http://127.0.0.1:8000/v1"
        model = "Qwen3.6-35B-A3B-bf16"
        _write_custom_provider_config(
            base_url,
            model,
            {"thinking_field": "chat_template_kwargs", "thinking_subkey": "enable_thinking"},
        )
        eb, tl = custom_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": False},
            model=model,
            base_url=base_url,
        )
        assert eb == {"chat_template_kwargs": {"enable_thinking": False}}
        assert "think" not in eb
        assert tl == {"reasoning_effort": "none"}

    def test_thinking_field_without_subkey(self, custom_profile):
        """Model with thinking_field but no subkey emits a flat boolean."""
        base_url = "http://localhost:11434/v1"
        model = "some-model"
        _write_custom_provider_config(
            base_url, model, {"thinking_field": "disable_reasoning"}
        )
        eb, tl = custom_profile.build_api_kwargs_extras(
            reasoning_config={"effort": "none"},
            model=model,
            base_url=base_url,
        )
        assert eb == {"disable_reasoning": False}
        assert "think" not in eb
        assert tl == {"reasoning_effort": "none"}

    def test_no_override_falls_back_to_ollama_guard(self, custom_profile):
        """Without an override, think=False is emitted only on Ollama URLs."""
        ollama_url = "http://localhost:11434/v1"
        _write_custom_provider_config(ollama_url, "other-model", {"thinking_field": "unused"})
        eb, tl = custom_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": False},
            model="qwen3",
            base_url=ollama_url,
        )
        assert eb == {"think": False}
        assert tl == {"reasoning_effort": "none"}

        omlx_url = "http://127.0.0.1:8000/v1"
        eb_non_ollama, tl_non_ollama = custom_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": False},
            model="qwen3",
            base_url=omlx_url,
        )
        assert "think" not in eb_non_ollama
        assert tl_non_ollama == {"reasoning_effort": "none"}

    def test_missing_base_url_omits_think(self, custom_profile):
        """Without base_url, lookup is skipped and the non-Ollama contract holds."""
        eb, tl = custom_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": False},
        )
        assert "think" not in eb
        assert tl == {"reasoning_effort": "none"}

    def test_always_thinks_model_keeps_low_effort_with_override(self, custom_profile):
        """MiniMax always-thinking models keep reasoning_effort='low' when disabled."""
        base_url = "http://127.0.0.1:8000/v1"
        model = "minimax/MiniMax-M4"
        _write_custom_provider_config(
            base_url,
            model,
            {"thinking_field": "chat_template_kwargs", "thinking_subkey": "enable_thinking"},
        )
        eb, tl = custom_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": False},
            model=model,
            base_url=base_url,
        )
        assert eb == {"chat_template_kwargs": {"enable_thinking": False}}
        assert tl == {"reasoning_effort": "low"}

    def test_override_not_emitted_when_reasoning_enabled(self, custom_profile):
        """The thinking-off override must not fire when reasoning is enabled."""
        base_url = "http://127.0.0.1:8000/v1"
        model = "Qwen3.6-35B-A3B-bf16"
        _write_custom_provider_config(
            base_url,
            model,
            {"thinking_field": "chat_template_kwargs", "thinking_subkey": "enable_thinking"},
        )
        eb, tl = custom_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "high"},
            model=model,
            base_url=base_url,
        )
        assert "chat_template_kwargs" not in eb
        assert tl == {"reasoning_effort": "high"}

    def test_main_and_aux_builders_merge_existing_template_mapping(self, custom_profile):
        """Both request builders preserve unrelated keys in chat_template_kwargs."""
        from agent.auxiliary_client import _build_call_kwargs
        from agent.transports.chat_completions import ChatCompletionsTransport

        base_url = "http://127.0.0.1:8000/v1"
        model = "Qwen3.6-35B-A3B-bf16"
        template_defaults = {"preserve_me": True}
        _write_custom_provider_config(
            base_url,
            model,
            {"thinking_field": "chat_template_kwargs", "thinking_subkey": "enable_thinking"},
            extra_body={"chat_template_kwargs": dict(template_defaults)},
        )

        # Main transport with extra_body_additions and with request_overrides.
        for extra_params in (
            {"extra_body_additions": {"chat_template_kwargs": dict(template_defaults)}},
            {"request_overrides": {"extra_body": {"chat_template_kwargs": dict(template_defaults)}}},
        ):
            kwargs = ChatCompletionsTransport().build_kwargs(
                model=model,
                messages=[{"role": "user", "content": "ping"}],
                tools=None,
                provider_profile=custom_profile,
                reasoning_config={"enabled": False},
                base_url=base_url,
                provider_name="custom",
                **extra_params,
            )
            assert kwargs["reasoning_effort"] == "none"
            assert kwargs["extra_body"]["chat_template_kwargs"] == {
                "enable_thinking": False,
                "preserve_me": True,
            }

        # Auxiliary builder reads provider extra_body from isolated config.yaml.
        aux_kwargs = _build_call_kwargs(
            provider="custom",
            model=model,
            messages=[],
            base_url=base_url,
            reasoning_config={"enabled": False},
        )
        assert aux_kwargs["reasoning_effort"] == "none"
        assert aux_kwargs["extra_body"]["chat_template_kwargs"] == {
            "preserve_me": True,
            "enable_thinking": False,
        }

        # Auxiliary builder also preserves caller keys and overrides stale enable_thinking=True.
        aux_override_kwargs = _build_call_kwargs(
            provider="custom",
            model=model,
            messages=[],
            base_url=base_url,
            reasoning_config={"enabled": False},
            extra_body={"chat_template_kwargs": {"enable_thinking": True, "caller_keep": "yes"}},
        )
        assert aux_override_kwargs["reasoning_effort"] == "none"
        assert aux_override_kwargs["extra_body"]["chat_template_kwargs"] == {
            "preserve_me": True,
            "caller_keep": "yes",
            "enable_thinking": False,
        }


class TestCustomResponsesEffortVocabulary:
    """The Responses transport honours a custom endpoint's configured ``max`` (#114249).

    A custom relay's models are not on the OpenAI per-model ladder; without the
    profile declaration the Responses transport clamped a configured ``max`` to
    ``xhigh`` while chat-completions on the same provider forwarded ``max``.
    """

    def test_named_relay_keeps_configured_max_where_chat_completions_does(self, custom_profile):
        from agent.transports.codex import _resolve_reasoning

        reasoning = {"enabled": True, "effort": "max"}
        _, top_level = custom_profile.build_api_kwargs_extras(
            reasoning_config=reasoning, base_url="https://relay.example/v1"
        )
        effort, enabled = _resolve_reasoning(
            "deepseek-flash",
            {"provider": "custom:relay", "base_url": "https://relay.example/v1", "reasoning_config": reasoning},
        )
        assert (effort, enabled) == (top_level["reasoning_effort"], True) == ("max", True)

    def test_custom_entry_at_the_official_openai_origin_keeps_the_per_model_ladder(self):
        """api.openai.com's vocabulary is known per model; the custom declaration must not
        put ``max`` on the wire for a slug OpenAI rejects it on."""
        from agent.transports.codex import _resolve_reasoning

        effort, enabled = _resolve_reasoning(
            "gpt-5.2",
            {
                "provider": "custom:oai",
                "base_url": "https://api.openai.com/v1",
                "reasoning_config": {"enabled": True, "effort": "max"},
            },
        )
        assert (effort, enabled) == ("xhigh", True)
