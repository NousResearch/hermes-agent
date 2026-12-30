"""Regression tests for startup model/provider routing (#87189)."""

import pytest

from hermes_cli import model_switch


def test_startup_route_uses_configured_nous_provider(monkeypatch):
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    route = model_switch.resolve_startup_model_route(
        "nous/deepseek-v4-pro",
        user_providers={"nous": {"base_url": "https://inference.example/v1"}},
    )
    assert route == model_switch.StartupModelRoute("deepseek-v4-pro", "nous", "")


def test_startup_route_keeps_configured_custom_provider_name(monkeypatch):
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    route = model_switch.resolve_startup_model_route(
        "ollama/qwen3.5:4b",
        user_providers={"ollama": {"base_url": "http://localhost:11434/v1"}},
    )
    assert route == model_switch.StartupModelRoute("qwen3.5:4b", "ollama", "")


def test_startup_route_does_not_consume_aggregator_namespace(monkeypatch):
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    route = model_switch.resolve_startup_model_route(
        "openrouter/anthropic/claude-sonnet",
        user_providers={"openrouter": {"base_url": "https://openrouter.ai/api/v1"}},
    )
    assert route is None


def test_startup_route_aggregator_native_slug_stays_on_aggregator(monkeypatch):
    """On OpenRouter, ``anthropic/claude-...`` is an aggregator-native slug.

    A ``providers.anthropic`` block in the same config must NOT steal the
    route — bare vendor slugs resolve WITHIN the aggregator first
    (aggregator-aware resolution contract).
    """
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    monkeypatch.setattr(
        "hermes_cli.models._find_openrouter_slug",
        lambda name: "anthropic/claude-opus-4.6",
    )
    route = model_switch.resolve_startup_model_route(
        "anthropic/claude-opus-4.6",
        current_provider="openrouter",
        user_providers={"anthropic": {"apiKey": "sk-test"}},
    )
    assert route is None


def test_startup_route_non_aggregator_current_provider_still_routes(monkeypatch):
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    route = model_switch.resolve_startup_model_route(
        "nous/deepseek-v4-pro",
        current_provider="anthropic",
        user_providers={"nous": {"base_url": "https://inference.example/v1"}},
    )
    assert route == model_switch.StartupModelRoute("deepseek-v4-pro", "nous", "")


def test_startup_route_resolves_dict_alias_and_preserves_endpoint(monkeypatch):
    monkeypatch.setattr(
        model_switch,
        "DIRECT_ALIASES",
        {
            "localqwen": model_switch.DirectAlias(
                "qwen3.5:4b", "custom", "http://localhost:11434/v1"
            )
        },
    )
    route = model_switch.resolve_startup_model_route("localqwen")
    assert route == model_switch.StartupModelRoute(
        "qwen3.5:4b", "custom", "http://localhost:11434/v1"
    )


def test_startup_route_url_alias_never_keeps_foreign_provider_label(monkeypatch):
    """A URL-bearing alias labelled ``anthropic`` must resolve as ``custom``.

    Keeping the label would let the alias reach the anthropic
    explicit-runtime branch with a foreign base_url and put the live vendor
    token on the alias host's wire (#28660 / #83612).
    """
    monkeypatch.setattr(
        model_switch,
        "DIRECT_ALIASES",
        {
            "urlalias": model_switch.DirectAlias(
                "qwen3.5:4b", "anthropic", "http://localhost:11434/v1"
            )
        },
    )
    route = model_switch.resolve_startup_model_route("urlalias")
    assert route is not None
    assert route.provider == "custom"
    assert route.base_url == "http://localhost:11434/v1"


def test_startup_route_alias_carries_own_api_key(monkeypatch):
    monkeypatch.setattr(
        model_switch,
        "DIRECT_ALIASES",
        {
            "keyed": model_switch.DirectAlias(
                "some-model",
                "custom",
                "https://proxy.example/v1",
                api_key="sk-alias-key",
            )
        },
    )
    route = model_switch.resolve_startup_model_route("keyed")
    assert route is not None
    assert route.api_key == "sk-alias-key"


def test_startup_route_explicit_provider_wins_over_alias_label(monkeypatch):
    monkeypatch.setattr(
        model_switch,
        "DIRECT_ALIASES",
        {"ds": model_switch.DirectAlias("deepseek-chat", "deepseek", "")},
    )
    route = model_switch.resolve_startup_model_route(
        "ds", explicit_provider="openrouter"
    )
    assert route is not None
    assert route.provider == "openrouter"
    assert route.model == "deepseek-chat"


def test_model_aliases_dict_entries_are_loaded(monkeypatch):
    monkeypatch.setattr(
        "hermes_cli.config.load_config",
        lambda: {
            "model": {
                "aliases": {
                    "localqwen": {
                        "model": "qwen3.5:4b",
                        "provider": "custom",
                        "base_url": "http://localhost:11434/v1",
                    }
                }
            }
        },
    )
    aliases = model_switch._load_direct_aliases()
    assert aliases["localqwen"] == model_switch.DirectAlias(
        "qwen3.5:4b", "custom", "http://localhost:11434/v1"
    )


def _write_named_provider(tmp_path, monkeypatch):
    """A ``providers:`` entry the user selects by the documented ``custom:<name>:<model>`` form."""
    home = tmp_path / "hermes-home"
    home.mkdir()
    (home / "config.yaml").write_text(
        "model:\n  default: claude-sonnet-4-5\n  provider: anthropic\n"
        "providers:\n  jetson-vllm:\n    base_url: http://127.0.0.1:8000/v1\n"
        "    api_key: EMPTY\n    api_mode: chat_completions\n    models: [nemotron-nano-30b]\n"
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    from hermes_cli.config import load_config
    return load_config()


def test_startup_route_decodes_custom_colon_qualified_model(tmp_path, monkeypatch):
    """``custom:<name>:<model>`` selects the named provider instead of leaving the unsplit string
    to the configured default (#73943: the prompt went to api.anthropic.com before a 404)."""
    cfg = _write_named_provider(tmp_path, monkeypatch)
    route = model_switch.resolve_startup_model_route(
        "custom:jetson-vllm:nemotron-nano-30b", current_provider="anthropic",
        user_providers=cfg.get("providers"))
    assert route == model_switch.StartupModelRoute("nemotron-nano-30b", "custom:jetson-vllm", "")
    # The caller's providers are the only source: without the entry the prefix is bare ``custom``.
    assert model_switch.resolve_startup_model_route(
        "custom:jetson-vllm:nemotron-nano-30b", current_provider="anthropic", user_providers={}
    ).provider == "custom"
    # A colon inside a plain model id is not a provider delimiter.
    assert model_switch.resolve_startup_model_route(
        "anthropic/claude-3.5-sonnet:beta", current_provider="anthropic",
        user_providers=cfg.get("providers")) is None


def test_tui_qualified_model_never_reaches_default_provider(tmp_path, monkeypatch):
    """``hermes --tui -m custom:<name>:<model>`` routes through the startup owner, so provider
    auto-detection never hands the qualified string to the configured default (#73943)."""
    _write_named_provider(tmp_path, monkeypatch)
    from tui_gateway import server as tui_server
    # The config path binds at FIRST import, possibly by an earlier test under its own home.
    monkeypatch.setattr(tui_server, "_hermes_home", str(tmp_path / "hermes-home"))
    monkeypatch.delenv("HERMES_INFERENCE_PROVIDER", raising=False)
    monkeypatch.delenv("HERMES_TUI_PROVIDER", raising=False)
    monkeypatch.setattr(
        "hermes_cli.models.detect_provider_for_model",
        lambda *_a, **_k: pytest.fail("auto-detection ran on a provider-qualified model"))
    monkeypatch.setattr(
        "hermes_cli.models.detect_static_provider_for_model",
        lambda *_a, **_k: pytest.fail("auto-detection ran on a provider-qualified model"))
    monkeypatch.setenv("HERMES_INFERENCE_MODEL", "custom:jetson-vllm:nemotron-nano-30b")
    assert tui_server._resolve_startup_runtime() == ("nemotron-nano-30b", "custom:jetson-vllm")


def test_startup_route_pinned_provider_survives_prefix_alias(monkeypatch):
    """A config-pinned ``custom:<name>`` provider must survive an ``hf:`` model prefix.

    The upstream endpoint requires the prefix on the wire, so the alias must stay part of the
    model id instead of rerouting startup to huggingface (fresh CLI sessions then failed auth
    with "No usable credentials found for provider 'huggingface'"). See #125578."""
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    route = model_switch.resolve_startup_model_route(
        "hf:zai-org/GLM-5.3-Flash",
        current_provider="custom:synthetic",
        pinned_provider="custom:synthetic",
        user_providers={"synthetic": {"base_url": "https://api.synthetic.new/openai/v1"}},
    )
    assert route == model_switch.StartupModelRoute("hf:zai-org/GLM-5.3-Flash", "")


def test_startup_route_prefix_matching_pin_still_consumed(monkeypatch):
    """A prefix that normalizes to the pinned provider is not a conflict: the split still runs."""
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    route = model_switch.resolve_startup_model_route(
        "hf:zai-org/GLM-5.3-Flash", pinned_provider="huggingface")
    assert route == model_switch.StartupModelRoute("zai-org/GLM-5.3-Flash", "huggingface")


def test_startup_route_unpinned_prefix_alias_keeps_inference(monkeypatch):
    """Without an explicit pin the alias inference stays the documented quick-switch syntax."""
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    assert model_switch.resolve_startup_model_route(
        "hf:zai-org/GLM-5.3-Flash") == model_switch.StartupModelRoute(
        "zai-org/GLM-5.3-Flash", "huggingface")
    assert model_switch.resolve_startup_model_route(
        "hf:zai-org/GLM-5.3-Flash", pinned_provider="auto") == model_switch.StartupModelRoute(
        "zai-org/GLM-5.3-Flash", "huggingface")


def test_startup_route_pin_keeps_custom_qualified_syntax(monkeypatch):
    """The documented ``custom:<name>:<model>`` routing syntax still outranks the pin (#73943)."""
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    route = model_switch.resolve_startup_model_route(
        "custom:jetson-vllm:nemotron-nano-30b", pinned_provider="anthropic",
        user_providers={"jetson-vllm": {"base_url": "http://127.0.0.1:8000/v1"}})
    assert route == model_switch.StartupModelRoute("nemotron-nano-30b", "custom:jetson-vllm")


def test_startup_route_unknown_pin_still_keeps_prefix(monkeypatch):
    """A pin naming no provider (``custom:typ0``) still keeps the prefix in the model id: the
    runtime resolver then refuses the pin by name instead of the prompt going to the prefix's
    vendor (``huggingface`` here), which the user never chose."""
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    route = model_switch.resolve_startup_model_route(
        "hf:zai-org/GLM-5.3-Flash", pinned_provider="custom:typ0",
        user_providers={"synthetic": {"base_url": "https://api.synthetic.new/openai/v1"}})
    assert route == model_switch.StartupModelRoute("hf:zai-org/GLM-5.3-Flash", "")


@pytest.mark.parametrize("pin", ["custom:synthetic", "synthetic", "anthropic", "gemini", "openai"])
def test_startup_route_pin_keeps_prefix_for_every_pin_shape(monkeypatch, pin):
    """Configured entries (``custom:<name>`` or the bare key) and built-in ids alike, including
    ones outside the static catalog such as ``gemini`` / ``openai``, keep the prefix."""
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    route = model_switch.resolve_startup_model_route(
        "hf:zai-org/GLM-5.3-Flash", pinned_provider=pin,
        user_providers={"synthetic": {"base_url": "https://api.synthetic.new/openai/v1"}})
    assert route == model_switch.StartupModelRoute("hf:zai-org/GLM-5.3-Flash", "")
    assert model_switch.resolve_startup_model_route(
        "openai-api:gpt-4o", pinned_provider=pin) == model_switch.StartupModelRoute("openai-api:gpt-4o", "")


@pytest.mark.parametrize(("raw", "pin", "expected"), [
    # ``moa:<preset>`` is routing syntax, never a vendor prefix: MoA keeps it under any pin.
    ("moa:default", "openrouter", ("default", "moa")),
    # A runtime alias of the prefix's own provider (``or`` is OpenRouter's plugin alias) is no conflict.
    ("openrouter:openai/gpt-4o", "or", ("openai/gpt-4o", "openrouter")),
    # ``ollama``/``vllm``/``local`` normalize to ``custom`` but are vendor prefixes, not ``custom:`` syntax.
    ("ollama:qwen2.5:7b", "custom:synthetic", ("ollama:qwen2.5:7b", "")),
    ("vllm:qwen", "custom:synthetic", ("vllm:qwen", "")),
    ("local:qwen", "custom:synthetic", ("local:qwen", "")),
    ("custom:qwen", "custom:synthetic", ("qwen", "custom")),
])
def test_startup_route_pin_exemptions_follow_runtime_identity(monkeypatch, raw, pin, expected):
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    route = model_switch.resolve_startup_model_route(
        raw, pinned_provider=pin,
        user_providers={"synthetic": {"base_url": "https://api.synthetic.new/openai/v1"}})
    assert (route.model, route.provider) == expected


def test_bare_custom_pin_counts_only_with_an_endpoint(monkeypatch):
    """Bare ``custom`` with no endpoint is the credential ladder's OpenRouter rung, not a pinned
    endpoint: the prefix keeps routing as on main. With ``CUSTOM_BASE_URL`` it is a real pin."""
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    monkeypatch.delenv("CUSTOM_BASE_URL", raising=False)
    route = model_switch.resolve_startup_model_route("deepseek:deepseek-chat", pinned_provider="custom")
    assert (route.model, route.provider) == ("deepseek-chat", "deepseek")
    monkeypatch.setenv("CUSTOM_BASE_URL", "http://127.0.0.1:9/v1")
    route = model_switch.resolve_startup_model_route("deepseek:deepseek-chat", pinned_provider="custom")
    assert (route.model, route.provider) == ("deepseek:deepseek-chat", "")


@pytest.mark.parametrize("pin", ["ollama", "vllm", "local", "llamacpp"])
def test_local_server_pin_keeps_prefix_without_an_endpoint(monkeypatch, pin):
    """Only a pin spelled ``custom`` falls back without an endpoint. A local-server pin goes to the
    runtime as written: llamacpp's managed server, or the named missing-``base_url`` refusal."""
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    monkeypatch.delenv("CUSTOM_BASE_URL", raising=False)
    route = model_switch.resolve_startup_model_route("hf:zai-org/GLM-5.3-Flash", pinned_provider=pin)
    assert (route.model, route.provider) == ("hf:zai-org/GLM-5.3-Flash", "")


def test_bare_custom_pin_with_a_providers_custom_endpoint_holds(monkeypatch):
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    monkeypatch.delenv("CUSTOM_BASE_URL", raising=False)
    route = model_switch.resolve_startup_model_route(
        "hf:zai-org/GLM-5.3-Flash", pinned_provider="custom",
        user_providers={"custom": {"base_url": "http://127.0.0.1:9/v1"}})
    assert (route.model, route.provider) == ("hf:zai-org/GLM-5.3-Flash", "")


def test_bare_custom_pin_with_legacy_custom_providers_entry_holds(monkeypatch):
    """A legacy ``custom_providers:`` entry named ``custom`` supplies the endpoint for a bare
    ``custom`` pin just like ``providers.custom`` does (#179812)."""
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    monkeypatch.delenv("CUSTOM_BASE_URL", raising=False)
    route = model_switch.resolve_startup_model_route(
        "hf:zai-org/GLM-5.3-Flash", pinned_provider="custom",
        custom_providers=[{"name": "custom", "base_url": "http://127.0.0.1:9/v1"}])
    assert (route.model, route.provider) == ("hf:zai-org/GLM-5.3-Flash", "")


def test_builtin_alias_named_user_provider_pin_keeps_builtin_prefix(monkeypatch):
    """A ``providers:`` entry named after a built-in alias (``providers.glm``) resolves to that
    user entry, not built-in ``zai``: a ``zai:`` default stays on the user's entry (#179812)."""
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    route = model_switch.resolve_startup_model_route(
        "zai:glm-4.5", pinned_provider="glm",
        user_providers={"glm": {"base_url": "http://127.0.0.1:9/v1"}})
    assert (route.model, route.provider) == ("zai:glm-4.5", "")


def test_url_less_or_whitespace_alias_named_entry_still_matches_builtin(monkeypatch):
    """A tuning-only or whitespace-only ``base_url`` ``providers.glm`` entry does not claim the
    route at runtime, so the ``zai:`` prefix still splits for the built-in."""
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    for entry in ({"extra_body": {"x": 1}}, {"base_url": "   "}):
        route = model_switch.resolve_startup_model_route(
            "zai:glm-4.5", pinned_provider="glm", user_providers={"glm": entry})
        assert (route.model, route.provider) == ("glm-4.5", "zai")


def test_disabled_alias_named_entry_keeps_prefix_so_runtime_refuses(monkeypatch):
    """``providers.glm.enabled: false`` is refused by runtime; startup must not rewrite the pin
    to built-in ``zai`` and silently bypass ``enabled: false``."""
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    route = model_switch.resolve_startup_model_route(
        "zai:glm-4.5", pinned_provider="glm",
        user_providers={"glm": {"base_url": "http://127.0.0.1:9/v1", "enabled": False}})
    assert (route.model, route.provider) == ("zai:glm-4.5", "")


def test_bare_custom_pin_edge_cases(monkeypatch):
    """Display-named ``custom`` holds the pin; whitespace-only ``base_url`` or an unrelated
    ``custom_providers`` entry does not."""
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    monkeypatch.delenv("CUSTOM_BASE_URL", raising=False)
    held = model_switch.resolve_startup_model_route(
        "hf:zai-org/GLM-5.3-Flash", pinned_provider="custom",
        user_providers={"myproxy": {"name": "custom", "base_url": "http://127.0.0.1:9/v1"}})
    assert (held.model, held.provider) == ("hf:zai-org/GLM-5.3-Flash", "")
    for kwargs in (
        {"user_providers": {"custom": {"base_url": "   "}}},
        {"custom_providers": [{"name": "other", "base_url": "http://127.0.0.1:9/v1"}]},
    ):
        route = model_switch.resolve_startup_model_route(
            "hf:zai-org/GLM-5.3-Flash", pinned_provider="custom", **kwargs)
        assert (route.model, route.provider) == ("zai-org/GLM-5.3-Flash", "huggingface")


def test_entry_bypassing_provider_ignores_same_named_providers_block(monkeypatch):
    """Names handled by runtime shortcuts (``google-vertex``) never use ``providers:`` blocks."""
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    route = model_switch.resolve_startup_model_route(
        "vertex:gemini-2.5-pro", pinned_provider="google-vertex",
        user_providers={"google-vertex": {"base_url": "http://127.0.0.1:9/v1"}})
    assert (route.model, route.provider) == ("gemini-2.5-pro", "vertex")
