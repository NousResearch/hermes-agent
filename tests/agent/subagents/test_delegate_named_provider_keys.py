"""A named delegation provider keeps its own key on delegation.base_url, never the parent's (#150172)."""

from types import SimpleNamespace

import pytest

from agent.subagents.config import _resolve_delegation_credentials


def _parent(key="parent-provider-key"):
    return SimpleNamespace(api_key=key, request_overrides=None)


def test_reporter_config_uses_xiaomi_key_on_token_plan_url(monkeypatch):
    """The issue's exact config: provider xiaomi + token-plan URL, XIAOMI_API_KEY set, no XIAOMI_BASE_URL."""
    monkeypatch.setenv("XIAOMI_API_KEY", "xiaomi-env-key")
    monkeypatch.delenv("XIAOMI_BASE_URL", raising=False)
    config = {"provider": "xiaomi", "model": "mimo-v2.6-pro",
              "base_url": "https://token-plan-sgp.xiaomimimo.com/v1"}

    resolved = _resolve_delegation_credentials(config, _parent("minimax-parent-key"))

    assert resolved["provider"] == "xiaomi"
    assert resolved["base_url"] == "https://token-plan-sgp.xiaomimimo.com/v1"
    assert resolved["api_key"] == "xiaomi-env-key"


def test_same_provider_alternate_path_keeps_working(monkeypatch):
    """MiniMax parent delegating to MiniMax's /v1 (not its /anthropic default) gets the MiniMax key there."""
    monkeypatch.setenv("MINIMAX_API_KEY", "minimax-env-key")
    config = {"provider": "minimax", "model": "MiniMax-M2", "base_url": "https://api.minimax.io/v1"}

    resolved = _resolve_delegation_credentials(config, _parent("minimax-env-key"))

    assert (resolved["provider"], resolved["base_url"], resolved["api_key"]) == (
        "minimax", "https://api.minimax.io/v1", "minimax-env-key")
    # Without a cached models.dev catalog the resolver keeps MiniMax's declared Messages wire on /v1;
    # an explicit delegation.api_mode is the operator's override and must reach the child.
    config["api_mode"] = "chat_completions"
    assert _resolve_delegation_credentials(config, _parent())["api_mode"] == "chat_completions"


def test_parent_key_never_reaches_another_providers_base_url(monkeypatch):
    """Parent on provider A, child pinned to provider B with B's URL: B's key or a refusal, never A's key."""
    monkeypatch.setenv("XIAOMI_API_KEY", "xiaomi-env-key")
    config = {"provider": "xiaomi", "model": "mimo-v2.6-pro", "base_url": "https://api.xiaomimimo.com/v1"}
    assert _resolve_delegation_credentials(config, _parent("minimax-parent-key"))["api_key"] == "xiaomi-env-key"

    monkeypatch.delenv("XIAOMI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="XIAOMI_API_KEY|no API key"):
        _resolve_delegation_credentials(config, _parent("minimax-parent-key"))


def test_withheld_key_error_names_delegation_api_key(monkeypatch):
    """OpenRouter on a mirror: host gating withholds OPENROUTER_API_KEY, so the refusal must name the recovery."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-env-key")
    config = {"provider": "openrouter", "model": "m", "base_url": "https://or-mirror.example/api/v1"}
    with pytest.raises(ValueError, match="delegation.api_key"):
        _resolve_delegation_credentials(config, _parent())


def test_resolver_that_ignores_base_url_is_refused(monkeypatch):
    """A provider whose resolver keeps its own endpoint must not silently reroute the child off delegation.base_url."""
    from hermes_cli import runtime_provider
    monkeypatch.setattr(runtime_provider, "resolve_runtime_provider", lambda **_: {
        "provider": "minimax-oauth", "base_url": "https://api.minimax.io/anthropic", "api_key": "oauth-token"})
    for base_url in ("https://llm-proxy.example/anthropic", "https://api.minimax.io/v1"):
        config = {"provider": "minimax-oauth", "model": "MiniMax-M2", "base_url": base_url}
        with pytest.raises(ValueError, match="does not accept delegation.base_url"):
            _resolve_delegation_credentials(config, _parent())


def test_resolver_path_normalisation_is_not_a_reroute(monkeypatch):
    """LM Studio's resolver rewrites /api/v1 to /v1, and Messages-mode resolvers (Azure Foundry, OpenCode-hosted
    providers: entries) strip /v1: that is the configured endpoint, not a reroute."""
    config = {"provider": "lmstudio", "model": "m", "base_url": "http://localhost:1234/api/v1"}
    assert _resolve_delegation_credentials(config, _parent())["base_url"] == "http://localhost:1234/v1"

    from hermes_cli import runtime_provider
    monkeypatch.setattr(runtime_provider, "resolve_runtime_provider", lambda **_: {
        "provider": "azure-foundry", "base_url": "https://res.services.ai.azure.com/anthropic",
        "api_key": "foundry-key", "api_mode": "anthropic_messages"})
    config = {"provider": "azure-foundry", "model": "claude", "base_url": "https://res.services.ai.azure.com/anthropic/v1"}
    assert _resolve_delegation_credentials(config, _parent())["api_key"] == "foundry-key"


@pytest.mark.parametrize("provider", ["", "custom", "auto"])
def test_unnamed_endpoint_on_parent_origin_inherits_parent_key(provider):
    """Bare / custom base_url on the parent's own origin keeps the parent key (filled in later)."""
    config = {"provider": provider, "model": "m", "base_url": "https://llm.internal.example/v1"}
    parent = _parent()
    parent.base_url = "https://llm.internal.example:443/openai/v1"

    resolved = _resolve_delegation_credentials(config, parent)

    assert (resolved["provider"], resolved["base_url"], resolved["api_key"]) == (
        "custom", "https://llm.internal.example/v1", None)


def _child_kwargs(parent, config):
    """AIAgent kwargs for a child spawned through the delegate_task credential path."""
    from unittest.mock import MagicMock, patch

    from agent.subagents.spawn import _build_child_agent, _credential_overrides
    creds = _resolve_delegation_credentials(config, parent)
    with patch("run_agent.AIAgent") as agent_cls:
        agent_cls.return_value = MagicMock()
        _build_child_agent(task_index=0, goal="g", context=None, toolsets=None, model=None, max_iterations=1,
                           parent_agent=parent, task_count=1, **_credential_overrides(creds, config))
    return agent_cls.call_args[1]


def _codex_parent():
    from tests.tools.test_delegate import _make_mock_parent
    parent = _make_mock_parent(depth=0)
    parent.provider, parent.base_url, parent.api_key = (
        "openai-codex", "https://chatgpt.com/backend-api/codex", "tok-TEST-PARENT")
    parent._client_kwargs = {"api_key": "tok-TEST-PARENT", "base_url": "https://chatgpt.com/backend-api/codex"}
    return parent


@pytest.mark.parametrize("provider", ["", "custom", "auto"])
def test_unnamed_endpoint_on_another_origin_never_gets_parent_key(provider):
    """A keyless delegation.base_url on another origin resolves like a custom endpoint, not with the parent's key."""
    config = {"provider": provider, "model": "m", "base_url": "https://relay.example/v1"}

    kwargs = _child_kwargs(_codex_parent(), config)

    assert (kwargs["base_url"], kwargs["provider"], kwargs["api_key"]) == (
        "https://relay.example/v1", "custom", "no-key-required")


def test_unnamed_endpoint_on_another_origin_uses_its_providers_entry_key():
    """The key a providers: entry declares for that URL is what the child sends there."""
    from hermes_cli.config import load_config, save_config
    cfg = load_config()
    cfg["providers"] = {"relay": {"name": "relay", "base_url": "https://relay.example/v1", "api_key": "tok-TEST-RELAY"}}
    save_config(cfg)

    kwargs = _child_kwargs(_codex_parent(), {"model": "m", "base_url": "https://relay.example/v1"})

    assert kwargs["api_key"] == "tok-TEST-RELAY"


def test_unnamed_endpoint_on_parent_origin_reaches_child_with_parent_key():
    """Same gateway, different path or model: the child keeps calling it with the parent's key."""
    kwargs = _child_kwargs(_codex_parent(), {"model": "m", "base_url": "https://chatgpt.com/backend-api/codex"})

    assert (kwargs["provider"], kwargs["api_key"]) == ("openai-codex", "tok-TEST-PARENT")


@pytest.mark.parametrize("child_url,expected", [
    ("https://configured.example/v1", "no-key-required"), ("https://live.example/v1", "tok-TEST-LIVE")])
def test_parent_key_follows_the_url_it_is_used_on(child_url, expected):
    """The live client's key belongs to the live client's URL, not to a stale configured base_url."""
    parent = _codex_parent()
    parent.provider, parent.base_url, parent.api_key = "custom", "https://configured.example/v1", ""
    parent._client_kwargs = {"api_key": "tok-TEST-LIVE", "base_url": "https://live.example/v1"}

    assert _child_kwargs(parent, {"model": "m", "base_url": child_url})["api_key"] == expected


def test_pinned_endpoint_without_key_never_falls_back_to_parent_key(monkeypatch):
    """The actual child client must stay on the relay without a second Codex lookup."""
    from agent.subagents.spawn import _build_child_agent

    monkeypatch.setattr("agent.auxiliary_client._resolve_codex_credential_and_base",
                        lambda model: ("stored-key", "https://chatgpt.com/backend-api/codex"))
    child = _build_child_agent(task_index=0, goal="g", context=None, toolsets=None, model="m", max_iterations=1,
                               parent_agent=_codex_parent(), task_count=1, override_base_url="https://relay.example/v1")
    try:
        assert str(child.client.base_url).rstrip("/") == "https://relay.example/v1"
        assert child.provider == "custom"
        assert child.client.api_key == "no-key-required"
    finally:
        child.close()


@pytest.mark.parametrize("url, expected", [
    ("https://api.anthropic.com", "constructor-only"), ("https://relay.example/v1", "no-key-required")])
def test_native_anthropic_inherits_sdk_default_origin(monkeypatch, url, expected):
    from run_agent import AIAgent

    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    parent = AIAgent(provider="anthropic", model="claude-sonnet-4-5", api_key="constructor-only",
                     base_url=None, quiet_mode=True, enabled_toolsets=[])
    try:
        assert str(parent._anthropic_client.base_url).rstrip("/") == "https://api.anthropic.com"
        assert _child_kwargs(parent, {"base_url": url})["api_key"] == expected
    finally:
        parent.close()


def test_continue_native_anthropic_with_implicit_endpoint(monkeypatch):
    """An unpinned child saved before the upgrade must resume on the same SDK default."""
    from agent.subagents.spawn import _build_child_agent
    from run_agent import AIAgent

    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    parent = AIAgent(provider="anthropic", model="claude-sonnet-4-5", api_key="constructor-only",
                     base_url=None, quiet_mode=True, enabled_toolsets=[])
    try:
        child = _build_child_agent(task_index=0, goal="g", context=None, toolsets=None, model=None, max_iterations=1,
                                   parent_agent=parent, task_count=1, expect_endpoint=("anthropic", None))
        try:
            assert child._anthropic_client.base_url == parent._anthropic_client.base_url
        finally:
            child.close()
    finally:
        parent.close()
