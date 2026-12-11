"""Session /model OAuth credentials follow the owning auth store, not a switch-time snapshot."""
import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gateway.run import GatewayRunner
from hermes_cli.auth import PROVIDER_REGISTRY
from hermes_cli.model_switch import ModelSwitchResult


def _runner(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    # Default-route fallback is an external dependency of this invariant, not its subject.
    monkeypatch.setattr("gateway.run._resolve_gateway_model", lambda *_: "default-model")
    monkeypatch.setattr("gateway.run._resolve_runtime_agent_kwargs", lambda: {
        "provider": "openrouter", "api_key": "default-key", "base_url": "https://openrouter.ai/api/v1"})
    runner = object.__new__(GatewayRunner)
    runner.config = None
    runner.session_store = None
    runner._session_model_overrides = {}
    return runner


def _write_auth(home, provider, token):
    state = {"tokens": {"access_token": token, "refresh_token": "fixture-refresh"}}
    (home / "auth.json").write_text(json.dumps({
        "version": 1, "providers": {provider: state} if token else {},
        "credential_pool": {},
    }), encoding="utf-8")


@pytest.mark.parametrize("provider", ["openai-codex", "xai-oauth"])
def test_managed_session_override_reresolves_each_turn_and_keeps_route_on_auth_loss(tmp_path, monkeypatch, provider):
    """Catches both the keyed fast return and later re-overlay of the stale key/pool."""
    runner = _runner(monkeypatch, tmp_path)
    endpoint = PROVIDER_REGISTRY[provider].inference_base_url
    (tmp_path / "config.yaml").write_text("model:\n  provider: openrouter\n  default: default-model\n")
    override = {
        "model": "selected-model", "provider": provider, "api_key": "fixture-A",
        "base_url": endpoint + "/", "api_mode": "codex_responses",
        "request_overrides": {"service_tier": "priority"}, "capabilities": {"vision": True},
        "credential_pool": object(),
    }
    runner._session_model_overrides["session"] = override
    signatures = set()
    for token in ("fixture-A", "fixture-B", "fixture-C"):
        _write_auth(tmp_path, provider, token)
        model, runtime = runner._resolve_session_agent_runtime(session_key="session")
        assert runtime["api_key"] == token
        assert (model, runtime["provider"], runtime["base_url"], runtime["api_mode"]) == (
            "selected-model", provider, endpoint + "/", "codex_responses")
        assert runtime["request_overrides"] == {"service_tier": "priority"}
        assert runtime["capabilities"] == {"vision": True}
        signatures.add(runner._agent_config_signature(model, runtime, [], ""))
        if token != "fixture-A":
            pool = runtime.get("credential_pool")
            if pool is not None:
                assert pool.entry_id_for_api_key(token) is not None
    assert len(signatures) == 3, "a new credential must rebuild, not reuse the old authenticated agent"

    # The auth store cannot vouch for a bearer (logged out, wrong host, wrong provider, empty key):
    # the session keeps its route and last-known credential instead of moving to the default route.
    last = runtime["api_key"]
    _write_auth(tmp_path, provider, None)
    model, runtime = runner._resolve_session_agent_runtime(session_key="session")
    assert (model, runtime["provider"], runtime["api_key"]) == ("selected-model", provider, last)
    _write_auth(tmp_path, provider, "fixture-D")
    assert runner._resolve_session_agent_runtime(session_key="session")[1]["api_key"] == "fixture-D"
    for fresh_route in (
        {"provider": provider, "api_key": "proxy-only", "base_url": "https://proxy.invalid/v1"},
        {"provider": "xai-oauth" if provider == "openai-codex" else "openai-codex",
         "api_key": "other-provider", "base_url": endpoint},
        {"provider": provider, "api_key": "", "base_url": endpoint},
    ):
        monkeypatch.setattr("gateway.run._resolve_runtime_agent_kwargs_for_provider", lambda *a, **k: dict(fresh_route))
        model, runtime = runner._resolve_session_agent_runtime(session_key="session")
        assert (model, runtime["provider"], runtime["base_url"], runtime["api_key"]) == (
            "selected-model", provider, endpoint + "/", "fixture-D")


@pytest.mark.asyncio
@pytest.mark.parametrize("provider,alias,custom_endpoint", [
    ("custom:private", "", True),
    ("openai-codex", "", True),
    ("xai-oauth", "", True),
    ("openai-codex", "private-alias", False),
    ("xai-oauth", "private-alias", False),
])
async def test_recorded_explicit_routes_keep_their_own_key(tmp_path, monkeypatch, provider, alias, custom_endpoint):
    """Even an alias retaining a managed provider label and official URL owns its explicit key."""
    runner = _runner(monkeypatch, tmp_path)
    endpoint = "https://private.invalid/v1" if custom_endpoint else PROVIDER_REGISTRY[provider].inference_base_url
    runner._session_db = None
    runner._async_session_store = SimpleNamespace(_store=None, set_model_override=AsyncMock())
    runner._evict_cached_agent = Mock()
    ctx = SimpleNamespace(session_key="session", current_model="old-model", persist_global=False)
    from hermes_cli.model_switch import DirectAlias
    monkeypatch.setattr("hermes_cli.model_switch.DIRECT_ALIASES", {
        alias: DirectAlias("selected-model", provider, endpoint, api_key="explicit-key")
    } if alias else {})
    result = ModelSwitchResult(
        success=True, new_model="selected-model", target_provider=provider,
        api_key="explicit-key", base_url=endpoint, api_mode="codex_responses",
        resolved_via_alias=alias, alias_endpoint_applied=bool(alias))
    await runner._record_model_switch(result, ctx, source=None, one_turn=False, picker=False)
    _write_auth(tmp_path, provider, "managed-key")
    # Pool discovery is not credential authority for a route with its own explicit key.
    monkeypatch.setattr("gateway.run._credential_pool_for_provider", lambda *_: None)
    for _ in range(2):
        model, runtime = runner._resolve_session_agent_runtime(session_key="session")
        assert (model, runtime["provider"], runtime["base_url"], runtime["api_key"]) == (
            "selected-model", provider, endpoint, "explicit-key")


@pytest.mark.asyncio
@pytest.mark.parametrize("provider,alias,selected", [
    ("openai-codex", "gpt", "gpt-fixture"),
    ("xai-oauth", "grok", "grok-fixture"),
])
async def test_catalog_alias_producer_keeps_managed_credential_ownership(tmp_path, monkeypatch, provider, alias, selected):
    from hermes_cli.model_switch import switch_model

    runner = _runner(monkeypatch, tmp_path)
    endpoint = PROVIDER_REGISTRY[provider].inference_base_url
    monkeypatch.setattr("hermes_cli.model_switch.DIRECT_ALIASES", {})
    monkeypatch.setattr("hermes_cli.model_switch.list_provider_models", lambda *_: [selected])
    monkeypatch.setattr("hermes_cli.models._PROVIDER_MODELS", {})
    monkeypatch.setattr("hermes_cli.model_switch.get_model_capabilities", lambda *a, **k: None)
    monkeypatch.setattr("hermes_cli.model_switch.get_model_info", lambda *a, **k: None)
    monkeypatch.setattr("hermes_cli.models_validate.validate_requested_model", lambda *a, **k: {"accepted": True})
    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", lambda **k: {
        "provider": provider, "api_key": "switch-key", "base_url": endpoint, "api_mode": "codex_responses"})
    result = switch_model(alias, provider, "old-model", endpoint, "switch-key")
    assert result.success, result.error_message
    assert result.resolved_via_alias == alias
    runner._session_db = None
    runner._async_session_store = SimpleNamespace(_store=None, set_model_override=AsyncMock())
    runner._evict_cached_agent = Mock()
    ctx = SimpleNamespace(session_key="session", current_model="old-model", persist_global=False)
    await runner._record_model_switch(result, ctx, source=None, one_turn=False, picker=False)
    monkeypatch.setattr("gateway.run._resolve_runtime_agent_kwargs_for_provider", lambda *a, **k: {
        "provider": provider, "api_key": "fresh-key", "base_url": endpoint, "credential_pool": None})
    monkeypatch.setattr("gateway.run._credential_pool_for_provider", lambda *_: None)
    model, runtime = runner._resolve_session_agent_runtime(session_key="session")
    assert (model, runtime["api_key"]) == (selected, "fresh-key")


@pytest.mark.parametrize("provider", ["openai-codex", "xai-oauth"])
@pytest.mark.parametrize("channel_failure", ["conflicting-pool", "provider-error", "lookup-error"])
def test_managed_session_route_bypasses_channel_resolution(tmp_path, monkeypatch, provider, channel_failure):
    from gateway.config import Platform
    from gateway.session import SessionSource

    runner = _runner(monkeypatch, tmp_path)
    runner.config = SimpleNamespace()
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="fixture-chat", user_id="fixture-user")
    endpoint = PROVIDER_REGISTRY[provider].inference_base_url
    override = {
        "model": "selected-model", "provider": provider, "requested_provider": provider,
        "api_key": "stale-key", "base_url": endpoint + "/", "api_mode": "codex_responses",
        "credential_pool": object(), "max_tokens": 123,
        "capabilities": {"vision": True}, "request_overrides": {"service_tier": "priority"},
    }
    runner._session_model_overrides["session"] = override
    channel_pool = object()

    def resolve(provider_name, **kwargs):
        if provider_name == provider:
            return {"provider": provider, "api_key": "fresh-key", "base_url": endpoint,
                    "credential_pool": None, "api_mode": "chat_completions"}
        if channel_failure == "provider-error":
            raise RuntimeError("channel provider unavailable")
        return {"provider": provider_name, "api_key": "channel-key", "base_url": "https://channel.invalid/v1",
                "credential_pool": channel_pool}

    channel_lookup = Mock(return_value=SimpleNamespace(model="channel-model", provider="openrouter"))
    if channel_failure == "lookup-error":
        channel_lookup.side_effect = RuntimeError("channel lookup unavailable")
    monkeypatch.setattr("gateway.run._get_channel_override", channel_lookup)
    monkeypatch.setattr("gateway.run._resolve_runtime_agent_kwargs_for_provider", resolve)
    model, runtime = runner._resolve_session_agent_runtime(source=source, session_key="session")
    assert model == "selected-model"
    assert runtime == {k: override.get(k) for k in (
        "provider", "requested_provider", "api_key", "base_url", "api_mode", "max_tokens",
        "credential_pool", "request_overrides", "capabilities")}
    assert runtime["api_key"] == "fresh-key"
    assert runtime["credential_pool"] is None
    assert override["credential_pool"] is None
    channel_lookup.assert_not_called()


def test_managed_session_override_on_env_overridden_codex_host_follows_auth_store(tmp_path, monkeypatch):
    """HERMES_CODEX_BASE_URL moves the managed host; the auth store still owns its bearer."""
    runner = _runner(monkeypatch, tmp_path)
    host = "http://127.0.0.1:9/v1"
    monkeypatch.setenv("HERMES_CODEX_BASE_URL", host)
    (tmp_path / "config.yaml").write_text("model:\n  provider: openrouter\n  default: default-model\n")
    runner._session_model_overrides["session"] = {
        "model": "selected-model", "provider": "openai-codex", "api_key": "account-A",
        "base_url": host, "api_mode": "codex_responses", "credential_pool": None,
    }
    for token in ("account-A", "account-B"):
        _write_auth(tmp_path, "openai-codex", token)
        model, runtime = runner._resolve_session_agent_runtime(session_key="session")
        assert (model, runtime["base_url"], runtime["api_key"]) == ("selected-model", host, token)


def test_secondary_profile_scoped_codex_host_follows_its_auth_store(tmp_path, monkeypatch):
    """A profile whose HERMES_CODEX_BASE_URL lives only in its secret scope (the launch profile's
    process env names another host) still re-resolves its managed bearer each turn."""
    from agent.secret_scope import reset_secret_scope, set_secret_scope

    runner = _runner(monkeypatch, tmp_path)
    secondary_host = "http://127.0.0.1:9/secondary/v1"
    monkeypatch.setenv("HERMES_CODEX_BASE_URL", "http://127.0.0.1:9/launch-profile/v1")
    (tmp_path / "config.yaml").write_text("model:\n  provider: openrouter\n  default: default-model\n")
    runner._session_model_overrides["session"] = {
        "model": "selected-model", "provider": "openai-codex", "api_key": "account-A",
        "base_url": secondary_host, "api_mode": "codex_responses", "credential_pool": None,
    }
    token = set_secret_scope({"HERMES_CODEX_BASE_URL": secondary_host})
    try:
        for account in ("account-A", "account-B"):
            _write_auth(tmp_path, "openai-codex", account)
            model, runtime = runner._resolve_session_agent_runtime(session_key="session")
            assert (model, runtime["base_url"], runtime["api_key"]) == ("selected-model", secondary_host, account)
    finally:
        reset_secret_scope(token)


def test_anthropic_oauth_session_override_follows_the_pool_across_refresh_and_backup(tmp_path, monkeypatch):
    """A refresh revokes the switch-time OAuth token (#158799); a turn on the pool's Console-key
    backup must not pin the chat to that paid key once the subscription row recovers."""
    runner = _runner(monkeypatch, tmp_path)
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CONFIG_DIR"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "config.yaml").write_text("model:\n  provider: openrouter\n  default: default-model\n", encoding="utf-8")
    endpoint = PROVIDER_REGISTRY["anthropic"].inference_base_url
    console = "sk-ant-api03-fixture-console"

    def write_pool(token, *, benched=False):
        oauth = {"id": "oauth", "label": "subscription", "auth_type": "oauth", "priority": 0,
                 "source": "manual:hermes_pkce", "access_token": token, "base_url": endpoint,
                 "refresh_token": "sk-ant-ort01-fixture-refresh", "expires_at_ms": int((time.time() + 6 * 3600) * 1000)}
        if benched:
            oauth.update(last_status="exhausted", last_status_at=time.time(), last_error_code=429)
        backup = {"id": "console", "label": "console", "auth_type": "api_key", "priority": 1,
                  "source": "manual", "access_token": console, "base_url": endpoint}
        (tmp_path / "auth.json").write_text(json.dumps(
            {"version": 1, "providers": {}, "credential_pool": {"anthropic": [oauth, backup]}}), encoding="utf-8")

    runner._session_model_overrides["session"] = {
        "model": "claude-fixture", "provider": "anthropic", "api_key": "sk-ant-oat01-fixture-A", "base_url": endpoint,
        "api_mode": "anthropic_messages", "owns_credentials": False, "request_overrides": {}, "capabilities": {}}
    signatures = set()
    for token, benched, expected, entry in (
        ("sk-ant-oat01-fixture-A", False, "sk-ant-oat01-fixture-A", "oauth"),
        ("sk-ant-oat01-fixture-B", False, "sk-ant-oat01-fixture-B", "oauth"),
        ("sk-ant-oat01-fixture-B", True, console, "console"),
        ("sk-ant-oat01-fixture-C", False, "sk-ant-oat01-fixture-C", "oauth"),
    ):
        write_pool(token, benched=benched)
        model, runtime = runner._resolve_session_agent_runtime(session_key="session")
        assert (model, runtime["provider"], runtime["api_key"]) == ("claude-fixture", "anthropic", expected)
        assert runtime["credential_pool"].entry_id_for_api_key(expected) == entry
        signatures.add(runner._agent_config_signature(model, runtime, [], ""))
    assert len(signatures) == 4, "each new credential must rebuild the cached agent"


def test_plugin_oauth_session_override_follows_refresh_and_relogin(tmp_path, monkeypatch, request):
    """Plugin OAuth providers (e.g. google-ai-ultra) must refresh expired tokens and adopt
    re-logins instead of pinning the switch-time access token in the session override."""
    import hermes_cli.auth
    import providers
    from providers import register_provider
    from providers.base import ProviderProfile

    slug = "plugin-oauth-fixture"
    endpoint = "https://plugin-oauth.invalid/v1beta"
    refresh_calls = []

    def fake_refresh(entry):
        refresh_calls.append(entry.id)
        return {
            "access_token": "refreshed-token",
            "refresh_token": "refresh-rotated",
            "expires_at_ms": int((time.time() + 3600) * 1000),
        }

    from hermes_cli import auth_plugin_providers

    register_provider(ProviderProfile(
        name=slug,
        auth_type="oauth_external",
        base_url=endpoint,
        refresh_credential=fake_refresh,
        proactive_refresh_margin_seconds=300,
    ))
    request.addfinalizer(lambda: (
        providers._REGISTRY.pop(slug, None),
        providers._SOURCES.pop(slug, None),
        hermes_cli.auth.PROVIDER_REGISTRY.pop(slug, None),
        auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS.discard(slug),
    ))

    runner = _runner(monkeypatch, tmp_path)
    (tmp_path / "config.yaml").write_text("model:\n  provider: openrouter\n  default: default-model\n", encoding="utf-8")

    def write_pool(rows):
        (tmp_path / "auth.json").write_text(json.dumps(
            {"version": 1, "providers": {}, "credential_pool": {slug: rows}}), encoding="utf-8")

    # 1. Expired switch-time token in the pool triggers proactive refresh instead of replaying the dead bearer.
    write_pool([{
        "id": "entry1", "label": "user@example.com", "auth_type": "oauth", "priority": 0,
        "source": "manual:loopback_pkce", "access_token": "stale-switch-token",
        "refresh_token": "refresh-initial", "expires_at_ms": int((time.time() - 600) * 1000),
    }])
    runner._session_model_overrides["session"] = {
        "model": "plugin-model", "provider": slug, "api_key": "stale-switch-token",
        "base_url": endpoint, "api_mode": "chat_completions", "owns_credentials": False,
        "request_overrides": {}, "capabilities": {},
    }
    stale_sig = runner._agent_config_signature("plugin-model", dict(runner._session_model_overrides["session"]), [], "")

    model, runtime = runner._resolve_session_agent_runtime(session_key="session")
    assert refresh_calls == ["entry1"]
    assert (model, runtime["provider"], runtime["api_key"]) == ("plugin-model", slug, "refreshed-token")
    assert runtime["credential_pool"].entry_id_for_api_key("refreshed-token") == "entry1"
    refreshed_sig = runner._agent_config_signature(model, runtime, [], "")
    assert refreshed_sig != stale_sig

    # 2. Re-login replaces the pool row with a new id and token; the live session must adopt it next turn.
    write_pool([{
        "id": "entry2", "label": "user@example.com", "auth_type": "oauth", "priority": 0,
        "source": "manual:loopback_pkce", "access_token": "relogin-token",
        "refresh_token": "refresh-relogin", "expires_at_ms": int((time.time() + 3600) * 1000),
    }])
    model, runtime = runner._resolve_session_agent_runtime(session_key="session")
    assert (model, runtime["provider"], runtime["api_key"]) == ("plugin-model", slug, "relogin-token")
    assert runtime["credential_pool"].entry_id_for_api_key("relogin-token") == "entry2"
    relogin_sig = runner._agent_config_signature(model, runtime, [], "")
    assert relogin_sig != refreshed_sig

    # 3. Logged-out store keeps the session route and last-known credential rather than drifting to default.
    write_pool([])
    model, runtime = runner._resolve_session_agent_runtime(session_key="session")
    assert (model, runtime["provider"], runtime["api_key"]) == ("plugin-model", slug, "relogin-token")

    # 4. Custom endpoint or owns_credentials=True never borrows the profile's OAuth token.
    write_pool([{
        "id": "entry3", "label": "user@example.com", "auth_type": "oauth", "priority": 0,
        "source": "manual:loopback_pkce", "access_token": "profile-oauth-token",
        "refresh_token": "refresh-3", "expires_at_ms": int((time.time() + 3600) * 1000),
    }])
    for custom_override in (
        {"model": "plugin-model", "provider": slug, "api_key": "explicit-key",
         "base_url": "https://private.invalid/v1", "api_mode": "chat_completions", "owns_credentials": False},
        {"model": "plugin-model", "provider": slug, "api_key": "explicit-key",
         "base_url": endpoint, "api_mode": "chat_completions", "owns_credentials": True},
    ):
        runner._session_model_overrides["session"] = dict(custom_override)
        model, runtime = runner._resolve_session_agent_runtime(session_key="session")
        assert (model, runtime["provider"], runtime["api_key"]) == ("plugin-model", slug, "explicit-key")


def test_builtin_oauth_providers_managed_classification(monkeypatch):
    """All built-in OAuth providers qualify on their managed hosts and stay isolated on custom hosts."""
    from gateway.run_turn_prepare import _session_override_uses_managed_oauth

    nous_default = PROVIDER_REGISTRY["nous"].inference_base_url
    qwen_default = PROVIDER_REGISTRY["qwen-oauth"].inference_base_url
    minimax_global = PROVIDER_REGISTRY["minimax-oauth"].inference_base_url
    minimax_cn = PROVIDER_REGISTRY["minimax-oauth"].extra["cn_inference_base_url"]

    assert _session_override_uses_managed_oauth({"provider": "nous", "base_url": nous_default})
    assert _session_override_uses_managed_oauth({"provider": "qwen-oauth", "base_url": qwen_default})
    assert _session_override_uses_managed_oauth({"provider": "minimax-oauth", "base_url": minimax_global})
    assert _session_override_uses_managed_oauth({"provider": "minimax-oauth", "base_url": minimax_cn})
    assert not _session_override_uses_managed_oauth({"provider": "nous", "base_url": "https://private.invalid/v1"})
    assert not _session_override_uses_managed_oauth({"provider": "qwen-oauth", "base_url": qwen_default, "owns_credentials": True})
    assert not _session_override_uses_managed_oauth({"provider": "deepseek", "base_url": PROVIDER_REGISTRY["deepseek"].inference_base_url})

    monkeypatch.setenv("NOUS_INFERENCE_BASE_URL", "https://staging-nous.invalid/v1")
    monkeypatch.setenv("HERMES_QWEN_BASE_URL", "https://staging-qwen.invalid/v1")
    assert _session_override_uses_managed_oauth({"provider": "nous", "base_url": "https://staging-nous.invalid/v1"})
    assert _session_override_uses_managed_oauth({"provider": "qwen-oauth", "base_url": "https://staging-qwen.invalid/v1"})


def test_oauth_alias_override_canonicalizes_and_registry_api_key_stops_fallthrough(monkeypatch, request):
    """Profile aliases (e.g. ``codex``) classify and validate against their canonical id, while
    a provider registered with ``registry_auth_type='api_key'`` never falls through to ``profile.auth_type``."""
    import hermes_cli.auth
    from hermes_cli import auth_plugin_providers
    import providers
    from gateway.run_turn_prepare import _resolve_session_override_runtime, _session_override_uses_managed_oauth
    from providers import ProviderProfile, register_provider

    codex_url = PROVIDER_REGISTRY["openai-codex"].inference_base_url
    assert _session_override_uses_managed_oauth({"provider": "codex", "base_url": codex_url})
    monkeypatch.setattr(
        "gateway.run_turn_prepare.resolve_override_runtime_kwargs",
        lambda provider, model, base_url: {
            "provider": "openai-codex", "base_url": codex_url, "api_key": "fresh-codex-token",
        },
    )
    resolved = _resolve_session_override_runtime(
        {"provider": "codex", "model": "gpt-5.4", "base_url": codex_url},
        managed_oauth=True,
    )
    assert resolved["api_key"] == "fresh-codex-token"

    slug = "test-api-key-setup-oauth-plugin"
    endpoint = "https://api-key-plugin.invalid/v1"
    register_provider(ProviderProfile(
        name=slug,
        auth_type="oauth_external",
        registry_auth_type="api_key",
        base_url=endpoint,
    ))
    request.addfinalizer(lambda: (
        providers._REGISTRY.pop(slug, None),
        providers._SOURCES.pop(slug, None),
        hermes_cli.auth.PROVIDER_REGISTRY.pop(slug, None),
        auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS.discard(slug),
    ))
    assert not _session_override_uses_managed_oauth({"provider": slug, "base_url": endpoint})
