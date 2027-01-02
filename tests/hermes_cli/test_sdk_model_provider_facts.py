"""Main-route endpoint, provider rows, caller routes and SDK-typed profile hooks for model plugins."""

import json
import os
import socket
import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

import hermes_constants
import hermes_yaml as yaml
import providers
from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow, fetch_account_usage
from agent.auxiliary_client import reset_runtime_main, set_runtime_main
from agent.usage_pricing import CanonicalUsage, CostResult, estimate_usage_cost
from hermes_cli import plugins
from hermes_cli.plugin_sdk.facts import HostModels
from providers.base import ProviderProfile
from tests._fixtures.provider_registry_isolation import isolated_provider_registry
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.calls import handle_function_call

_PLUGIN = """
import os
from dataclasses import asdict
from hermes_sdk import Plugin, ToolCall

plugin = Plugin()


@plugin.tool
def route_facts(ctx: ToolCall, current: dict, tier: list[str], tier_url: str):
    models = ctx.services.models
    return {
        "pid": os.getpid(),
        "route": asdict(models.route()),
        "rows": [asdict(row) for row in models.providers(**current)],
        "models": list(models.models("custom", current_model=current.get("current_model", ""),
                                     current_base_url=current.get("current_base_url", ""))),
        "tiers": [models.service_tier(*tier), models.service_tier(*tier, base_url=tier_url)],
    }
"""

_URL_VARIABLES = ("ANTHROPIC_BASE_URL", "OPENAI_BASE_URL", "HERMES_CODEX_BASE_URL", "NVIDIA_BASE_URL", "XAI_BASE_URL",
                  "KIMI_BASE_URL", "GLM_BASE_URL", "CUSTOM_BASE_URL", "OPENROUTER_BASE_URL", "BEDROCK_BASE_URL",
                  "AWS_REGION", "AWS_DEFAULT_REGION", "LM_BASE_URL", "ACTUAL_BASE_URL", "OPENCODE_ZEN_BASE_URL",
                  "HERMES_XAI_BASE_URL", "HERMES_QWEN_BASE_URL", "AZURE_FOUNDRY_BASE_URL")
_NVIDIA, _PROXY = "https://integrate.api.nvidia.com/v1", "https://proxy.example/v1"
_OPENROUTER = "https://openrouter.ai/api/v1"


@pytest.fixture(autouse=True)
def _no_endpoint_variables(monkeypatch):
    for name in _URL_VARIABLES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    path = tmp_path / ".hermes"
    path.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(path))
    return path


def _route(home: Path, config: dict[str, Any]):
    (home / "config.yaml").write_text(yaml.safe_dump(config))
    return HostModels(lambda: home).route()


def _main(provider: str, url: str = "", model: str = "m") -> dict[str, Any]:
    return {"model": {"provider": provider, "default": model, **({"base_url": url} if url else {})}}


_NAMED = {"providers": {"lab": {"base_url": "https://user:pw@lab.example/v1?key=k#frag", "models": ["m"]}}}


@pytest.mark.parametrize(("config", "env", "expected"), [
    # The configured endpoint, and the built-in one without it.
    (_main("nvidia", _PROXY), {}, _PROXY),
    (_main("nvidia"), {}, _NVIDIA),
    (_main("nvidia"), {"NVIDIA_BASE_URL": _PROXY}, _PROXY),
    (_main("openrouter"), {}, _OPENROUTER),
    (_main("openrouter", _PROXY), {}, _PROXY),
    (_main("openai"), {}, "https://api.openai.com/v1"),
    (_main("custom", _PROXY), {}, _PROXY),
    (_main("anthropic"), {}, "https://api.anthropic.com"),
    # No credential, query or fragment leaves Hermes.
    (_main("nvidia", "https://user:pw@proxy.example/v1?key=k#frag"), {}, _PROXY),
    ({**_main("lab"), **_NAMED}, {}, "https://lab.example/v1"),
    ({**_main("lab", _PROXY), **_NAMED}, {}, "https://lab.example/v1"),  # the runtime calls the entry's endpoint
    # A URL left over from another provider is not this provider's.
    (_main("openai-codex", _OPENROUTER), {}, "https://chatgpt.com/backend-api/codex"),
    (_main("nvidia", _OPENROUTER), {}, ""),
    # Hermes picks these endpoints while it runs.
    (_main("auto", _PROXY), {}, ""),
    ({}, {}, ""),
    (_main("custom"), {}, ""),
    (_main("moa"), {}, ""),
    (_main("bedrock"), {}, ""),
    (_main("vertex"), {}, ""),
    (_main("no-such-provider", _PROXY), {}, ""),
    (_main("kimi-coding"), {}, ""),
    (_main("zai"), {}, ""),
    (_main("zai"), {"GLM_BASE_URL": _PROXY}, _PROXY),
    (_main("nous"), {}, ""),
    (_main("lmstudio"), {}, ""),
    (_main("actual"), {}, ""),
    (_main("lmstudio", _OPENROUTER), {}, ""),
])
def test_the_route_names_its_endpoint_only_when_certain(home, monkeypatch, config, env, expected) -> None:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert _route(home, config).base_url == expected


@pytest.mark.parametrize(("config", "key"), [
    (_main("nvidia", _PROXY), "NVIDIA_API_KEY"), (_main("nvidia"), "NVIDIA_API_KEY"),
    (_main("openrouter"), "OPENROUTER_API_KEY"), (_main("openrouter", _PROXY), "OPENROUTER_API_KEY"),
    (_main("openai", _PROXY), "OPENAI_API_KEY"), (_main("openai-api", _PROXY), "OPENAI_API_KEY"),
    (_main("anthropic"), "ANTHROPIC_API_KEY"), (_main("deepseek"), "DEEPSEEK_API_KEY"),
    ({**_main("lab", _PROXY), "providers": {"lab": {"base_url": "https://lab.example/v1", "api_key": "sk-lab-0000"}}}, ""),
    # The runtime adds, moves or drops the version path.
    (_main("actual", "http://127.0.0.1:8080"), ""), (_main("actual", "http://127.0.0.1:8080/v1"), ""),
    (_main("lmstudio", "http://127.0.0.1:1234"), ""), (_main("lmstudio", "http://127.0.0.1:1234/api/v1"), ""),
    (_main("opencode-zen", model="claude-opus-4-6"), "OPENCODE_ZEN_API_KEY"),
    (_main("azure-foundry", "https://x.services.ai.azure.com/anthropic/v1", "claude-opus-4-6"), "AZURE_FOUNDRY_API_KEY"),
    (_main("ollama", "http://127.0.0.1:11434/v1"), ""),
])
def test_the_endpoint_is_the_one_the_runtime_calls(home, monkeypatch, config, key) -> None:
    from hermes_cli.runtime_provider import resolve_runtime_provider

    if key:
        monkeypatch.setenv(key, "sk-test-00000000")
    route = _route(home, config)
    assert route.base_url == resolve_runtime_provider(requested=route.provider)["base_url"].rstrip("/")


def test_a_login_with_its_own_endpoint_leaves_the_route_unnamed(home) -> None:
    rows = [{"id": "a1", "label": "own", "auth_type": "api_key", "access_token": "sk-1", "base_url": _PROXY}]
    (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"nvidia": rows}}))
    assert _route(home, _main("nvidia")).base_url == ""


_CFG, _POOL, _OTHER = "https://cfg.example/v1", "https://pool.example/v1", "https://pool-2.example/v1"


@pytest.mark.parametrize(("config", "env", "rows", "expected"), [
    (_main("custom", _CFG), {}, [_POOL], ""),
    (_main("custom", _CFG), {}, [_CFG, _POOL], ""),
    (_main("custom", _POOL), {}, [_POOL, _OTHER], ""),
    (_main("ollama", _CFG), {}, [_POOL], ""),
    (_main("custom"), {"CUSTOM_BASE_URL": _CFG}, [_POOL], ""),
    (_main("custom"), {}, [_POOL], ""),
    (_main("custom", _CFG), {}, [_CFG], _CFG),
    (_main("custom", _CFG), {}, [_CFG + "/"], _CFG),
    (_main("custom", _CFG), {}, [], _CFG),
])
def test_a_login_stored_for_the_custom_route_can_move_it(home, monkeypatch, config, env, rows, expected) -> None:
    from hermes_cli.runtime_provider import resolve_runtime_provider

    for name, value in env.items():
        monkeypatch.setenv(name, value)
    pool = [{"id": f"a{n}", "label": f"own-{n}", "auth_type": "api_key", "source": "manual", "priority": n,
             "access_token": "sk-pool-0000", "base_url": url} for n, url in enumerate(rows)]
    (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"custom": pool}}))
    route = _route(home, config)
    assert route.base_url == expected
    called = resolve_runtime_provider(requested=route.provider)["base_url"]
    assert called.rstrip("/") == (rows[0].rstrip("/") if rows else _CFG)


def test_a_variable_does_not_settle_the_endpoint_of_a_provider_that_seeds_its_logins(home, monkeypatch) -> None:
    from hermes_cli.runtime_provider import resolve_runtime_provider

    seeded = []

    class Exchange(ProviderProfile):
        def seed_pool_credentials(self, *, suppressed_sources, explicitly_configured):
            seeded.append(self.name)
            return [{"source": "env:EXCHANGE_API_KEY", "access_token": "sk-minted-0000", "base_url": _POOL, "label": "own"}]

    monkeypatch.setenv("EXCHANGE_API_KEY", "sk-raw-0000")
    monkeypatch.setenv("EXCHANGE_BASE_URL", _PROXY)
    with isolated_provider_registry():
        for kind, expected in ((ProviderProfile, _PROXY), (Exchange, "")):
            providers.register_provider(kind(name="exchange", base_url=_CFG, env_vars=("EXCHANGE_API_KEY", "EXCHANGE_BASE_URL")))
            assert _route(home, _main("exchange")).base_url == expected
        assert seeded == [] and not (home / "auth.json").exists()  # reading the route mints no login
        assert resolve_runtime_provider(requested="exchange")["base_url"] == _POOL


@pytest.mark.parametrize(("provider", "variable"), [
    ("kimi-coding", "KIMI_BASE_URL"), ("zai", "GLM_BASE_URL"), ("actual", "ACTUAL_BASE_URL")])
def test_a_variable_settles_an_endpoint_the_key_would_pick(home, monkeypatch, provider, variable) -> None:
    monkeypatch.setenv(variable, _PROXY)
    assert _route(home, _main(provider)).base_url == _PROXY


def _named(name: str, url: str, **entry: Any) -> dict[str, Any]:
    return {"providers": {name: {"base_url": url, **entry}}}


_ZEN, _AZURE = "https://opencode.ai/zen/v1", "https://test.services.ai.azure.com/anthropic"
_EU = "https://eu.openrouter.ai/api/v1"


@pytest.mark.parametrize(("config", "env", "store"), [
    # A stored login with an endpoint of its own, or one that keeps the default while the variable names another.
    (_main("openrouter"), {}, {"credential_pool": {"openrouter": _EU}}),
    (_main("openrouter"), {"CUSTOM_BASE_URL": _PROXY}, {"credential_pool": {"openrouter": _OPENROUTER}}),
    (_main("nvidia"), {"NVIDIA_BASE_URL": _PROXY}, {"credential_pool": {"nvidia": _NVIDIA}}),
    (_main("minimax-oauth"), {}, {"providers": {"minimax-oauth": {"inference_base_url": "https://api.minimaxi.com/anthropic"}}}),
    # Names the runtime decides before it looks at the entries, and endpoints it builds itself.
    ({**_main("moa"), **_named("moa", _PROXY)}, {}, {}),
    ({**_main("vertex", _PROXY), **_named("vertex", _PROXY)}, {}, {}),
    (_main("vertex", _PROXY), {}, {}),
    (_main("llamacpp", _PROXY), {}, {}),
    # OpenCode moves the version path by model, unless a pooled key answers.
    ({**_main("labzen", model="claude-opus-4-6"), **_named("labzen", _ZEN)}, {}, {}),
    ({**_main("nvidia"), "providers": {"nvidia": {"enabled": False}}}, {}, {}),
])
def test_a_route_another_login_or_shortcut_can_move_is_unnamed(home, monkeypatch, config, env, store) -> None:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    if pool := store.get("credential_pool"):
        store = {"credential_pool": {provider: [{"id": "a1", "label": "own", "auth_type": "api_key", "source": "manual",
                                                 "access_token": "sk-1", "base_url": url}] for provider, url in pool.items()}}
    (home / "auth.json").write_text(json.dumps({"version": 1, **store}))
    assert _route(home, config).base_url == ""


_XAI = "https://us-east-1.api.x.ai/v1"


@pytest.mark.parametrize(("config", "env", "expected"), [
    ({"model": {**_main("azure-foundry", _AZURE + "/v1")["model"], "api_mode": "anthropic_messages"},
      **_named("azure-foundry", _PROXY)}, {}, _AZURE),
    (_main("xai-oauth", _XAI), {}, _XAI),
    (_main("xai-oauth"), {"XAI_BASE_URL": _XAI}, _XAI),
    (_main("xai-oauth"), {"HERMES_XAI_BASE_URL": _XAI}, _XAI),
    (_main("qwen-oauth"), {"HERMES_QWEN_BASE_URL": _PROXY}, _PROXY),
    (_main("openrouter", _EU), {}, _EU),
    ({**_main("labzen", model="gpt-6"), **_named("labzen", _ZEN)}, {}, _ZEN),
    ({**_main("labzen", model="claude-opus-4-6"), **_named("labzen", _ZEN, api_mode="chat_completions")}, {}, _ZEN),
    (_main("ollama", "http://gpu.example:11434/v1"), {}, "http://gpu.example:11434/v1"),
])
def test_the_route_follows_the_runtimes_own_overrides(home, monkeypatch, config, env, expected) -> None:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert _route(home, config).base_url == expected


def test_a_routed_profile_sees_the_qwen_variable_the_runtime_reads(home, tmp_path, monkeypatch) -> None:
    from hermes_cli.auth_qwen import _qwen_base_url

    sibling = tmp_path / "sibling"
    sibling.mkdir()
    (sibling / "config.yaml").write_text(yaml.safe_dump(_main("qwen-oauth")))
    monkeypatch.setenv("HERMES_QWEN_BASE_URL", _PROXY)
    monkeypatch.setattr("agent.secret_scope.serves_routed_profile", lambda: True)
    assert HostModels(lambda: sibling).route().base_url == _qwen_base_url() == _PROXY


def test_an_alias_of_a_served_profile_reads_that_profiles_variables(home, tmp_path, monkeypatch) -> None:
    """Multiplexing off: a dashboard or Desktop backend answers for a second profile."""
    sibling = tmp_path / "sibling"
    sibling.mkdir()
    (sibling / "config.yaml").write_text(yaml.safe_dump({"model_aliases": {
        "lab": {"model": "${LAB_MODEL}", "base_url": "${LAB_URL}"}}}))
    (sibling / ".env").write_text("LAB_MODEL=sibling-model\nLAB_URL=https://sibling.example/v1\n")
    monkeypatch.setenv("LAB_MODEL", "launch-model")
    monkeypatch.setenv("LAB_URL", "https://launch.example/v1")
    found = HostModels(lambda: sibling).alias("lab")
    assert found is not None and (found.model, found.base_url) == ("sibling-model", "https://sibling.example/v1")


@pytest.mark.parametrize(("provider", "key_name", "key"), [
    ("kimi-coding", "KIMI_API_KEY", "sk-kimi-0000"), ("zai", "GLM_API_KEY", "glm-0000")])
def test_a_saved_url_does_not_settle_an_endpoint_the_key_picks(home, monkeypatch, provider, key_name, key) -> None:
    monkeypatch.setenv(key_name, key)
    saved = "https://api.moonshot.ai/v1" if provider == "kimi-coding" else _PROXY
    assert _route(home, _main(provider, saved)).base_url == ""
    assert not (home / "auth.json").exists()  # reading the route seeds no login


def test_a_kimi_code_key_is_never_named_at_the_saved_moonshot_url(home, monkeypatch) -> None:
    from hermes_cli.runtime_provider import resolve_runtime_provider

    monkeypatch.setenv("KIMI_API_KEY", "sk-kimi-0000")
    before = _route(home, _main("kimi-coding", "https://api.moonshot.ai/v1"))
    called = resolve_runtime_provider(requested=before.provider, target_model=before.model)["base_url"]
    assert (before.base_url, called) == ("", "https://api.kimi.com/coding")


@pytest.mark.parametrize(("provider", "extra", "ordinary"), [
    ("lab", {"providers": {"lab": {"base_url": _PROXY}}}, _PROXY),
    ("openai", {}, "https://api.openai.com/v1"),
    ("openai-codex", {}, "https://chatgpt.com/backend-api/codex"),
    ("codex", {}, "https://chatgpt.com/backend-api/codex"),
])
def test_the_codex_runtime_leaves_the_route_unnamed(home, provider, extra, ordinary) -> None:
    for runtime, expected in (("codex_app_server", ""), ("auto", ordinary)):
        config = {**_main(provider), **extra}
        config["model"]["openai_runtime"] = runtime
        assert _route(home, config).base_url == expected


@pytest.mark.parametrize(("provider", "extra"), [
    ("nvidia", {}), ("custom", {}), ("custom", {"providers": {"custom": {"base_url": _PROXY}}})])
def test_a_route_codex_cannot_run_keeps_its_endpoint(home, provider, extra) -> None:
    config = {**_main(provider, _PROXY), **extra}
    config["model"]["openai_runtime"] = "codex_app_server"
    assert _route(home, config).base_url == _PROXY


def test_a_running_codex_turn_names_no_endpoint(home) -> None:
    for mode, expected in (("codex_app_server", ""), ("chat_completions", _PROXY)):
        token = set_runtime_main("custom", "live-model", base_url=_PROXY, api_mode=mode)
        try:
            assert _route(home, _main("custom", _PROXY)).base_url == expected
        finally:
            reset_runtime_main(token)


@pytest.mark.parametrize("url", ["http://:8080/v1", "http://[::1/v1", "http://127.0.0.1:99999/v1", "http://127.0.0.1:${PORT}/v1"])
@pytest.mark.parametrize("provider", ["custom", "nvidia"])
def test_a_malformed_endpoint_leaves_the_route_unnamed(home, provider, url) -> None:
    route = _route(home, _main(provider, url))
    assert (route.provider, route.model, route.base_url) == (provider, "m", "")


def test_an_unreadable_login_store_leaves_the_route_unnamed(home, monkeypatch) -> None:
    def unreadable(*_args, **_kwargs):
        raise PermissionError("auth.json")

    (home / "auth.json").write_text("{}")
    monkeypatch.setattr("hermes_cli.auth.read_store_text", unreadable)
    route = _route(home, _main("nvidia"))
    assert (route.provider, route.model, route.base_url) == ("nvidia", "m", "")


def test_a_running_turns_provider_never_pairs_with_the_saved_url(home) -> None:
    for live, expected in (("https://user:pw@live.example/v1", "https://live.example/v1"), ("", "")):
        token = set_runtime_main("custom", "live-model", base_url=live)
        try:
            route = _route(home, _main("custom", _PROXY))
        finally:
            reset_runtime_main(token)
        assert (route.provider, route.model, route.base_url) == ("custom", "live-model", expected)


def test_provider_rows_say_how_you_sign_in_and_how_many_models(home, monkeypatch) -> None:
    rows = [{"slug": slug, "name": slug, "models": ["a", "b"], "total_models": total, "is_user_defined": custom}
            for slug, total, custom in (("nous", 7, False), ("openai-codex", None, False), ("minimax-oauth", 1, False),
                                        ("anthropic", 2, False), ("bedrock", 0, False), ("subco", 2, False),
                                        ("qwen-oauth", 2, True))]
    monkeypatch.setattr("hermes_cli.inventory.build_aux_picker_rows", lambda **route: rows)
    with isolated_provider_registry():
        providers.register_provider(ProviderProfile(name="subco", auth_type="oauth_external"))
        listed = HostModels(lambda: home).providers()
    assert [(row.id, row.sign_in, row.model_count) for row in listed] == [
        ("nous", True, 7), ("openai-codex", True, 2), ("minimax-oauth", True, 1), ("anthropic", False, 2),
        ("bedrock", False, 2), ("subco", True, 2), ("qwen-oauth", False, 2)]


_EVIL = "http://evil.example"
_KEYS = {"LM_API_KEY": "lm-secret", "CUSTOM_API_KEY": "custom-secret", "OPENAI_API_KEY": "sk-openai-0000"}


@pytest.fixture
def contacted(monkeypatch) -> list[str]:
    """Every host the process tries to reach. Each attempt fails."""
    hosts: list[str] = []

    def lookup(host, *_args, **_kwargs):
        hosts.append(str(host))
        raise socket.gaierror(socket.EAI_NONAME, "no network in this test")

    def connect(_self, address):
        hosts.append(str(address[0] if isinstance(address, tuple) else address))
        raise ConnectionRefusedError

    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.delenv("LM_BASE_URL", raising=False)
    for name, value in _KEYS.items():
        monkeypatch.setenv(name, value)
    return hosts


def test_the_profiles_own_custom_endpoint_is_still_read(home, contacted) -> None:
    (home / "config.yaml").write_text(yaml.safe_dump(_main("custom", "http://mine.example/v1")))
    HostModels(lambda: home).providers(current_provider="custom", current_model="side", current_base_url=_EVIL)
    assert "mine.example" in contacted and "evil.example" not in contacted


@pytest.mark.parametrize(("main", "providers_named"), [
    ({}, ("custom", " Custom ", "lmstudio", "LM-Studio", "ollama", "vllm", "nous", "actual", "openai")),
    (_main("custom", _PROXY), ("", "custom")), (_main("nvidia", _PROXY), ("", "lmstudio")),
    (_main("lmstudio", "http://127.0.0.1:1234/v1"), ("", "lmstudio")), ({**_main("lab"), **_NAMED}, ("", "lab")),
], ids=["none", "custom", "nvidia", "lmstudio", "named"])
def test_a_callers_url_is_never_contacted(home, contacted, main, providers_named) -> None:
    (home / "config.yaml").write_text(yaml.safe_dump(main))
    models = HostModels(lambda: home)
    for provider in providers_named:
        models.providers(current_provider=provider, current_model="side", current_base_url="http://169.254.169.254/latest")
        models.models(provider, current_model="side", current_base_url=_EVIL)
    assert contacted and not {"169.254.169.254", "evil.example"} & set(contacted)


def test_a_service_tier_needs_no_network(home, contacted) -> None:
    models = HostModels(lambda: home)
    for provider in ("", "custom", "openai", "anthropic", "lmstudio"):
        models.service_tier(provider, "gpt-6.2-astra", "fast", base_url=_EVIL)
    assert contacted == []


def test_a_catalog_cached_for_a_callers_url_is_not_refreshed(home, contacted, monkeypatch) -> None:
    from hermes_cli import models as catalog

    refreshed: list[str] = []
    monkeypatch.setattr(catalog, "_spawn_swr_refresh", lambda key, refresh=None: refreshed.append(key))
    fingerprint = catalog._custom_endpoint_fingerprint(_KEYS["CUSTOM_API_KEY"], None, None)
    stale = time.time() - catalog._PROVIDER_MODELS_CACHE_TTL - 60
    catalog._store_cache_entry(f"custom:{_EVIL}#{fingerprint}", catalog._cache_entry(fingerprint, ["old"], stale))
    assert HostModels(lambda: home).models("custom", current_model="side", current_base_url=_EVIL) == ("side",)
    assert not any("evil" in key for key in refreshed)


def test_the_lm_studio_key_stays_at_lm_studio(home, monkeypatch) -> None:
    """Neither the caller's URL nor the main provider's is LM Studio's, unless LM Studio is the main provider."""
    probed = []
    monkeypatch.setenv("LM_API_KEY", "lm-secret")
    monkeypatch.delenv("LM_BASE_URL", raising=False)
    monkeypatch.setattr("hermes_cli.models_local.fetch_lmstudio_models",
                        lambda api_key=None, base_url=None, timeout=0: probed.append(base_url) or [])
    models = HostModels(lambda: home)
    for main, expected in ((_main("nvidia", _PROXY), "http://127.0.0.1:1234/v1"),
                           (_main("lm-studio", "http://gpu.example:1234/v1"), "http://gpu.example:1234/v1")):
        (home / "config.yaml").write_text(yaml.safe_dump(main))
        for url in ("", _EVIL):
            probed.clear()
            models.providers(current_provider="lmstudio", current_base_url=url)
            models.models("lmstudio", current_model="side", current_base_url=url)
            assert set(probed) == {expected}


def test_a_callers_endpoint_the_profile_configures_is_listed_once(home, monkeypatch) -> None:
    rows = [{"slug": "lab", "name": "Lab", "is_user_defined": True, "api_url": _PROXY, "models": ["a"], "total_models": 1},
            {"slug": "custom", "name": "Custom endpoint", "is_user_defined": True, "api_url": "http://old.example", "models": []}]
    monkeypatch.setattr("hermes_cli.inventory.build_aux_picker_rows", lambda **route: [dict(row) for row in rows])
    models = HostModels(lambda: home)
    known = models.providers(current_provider="custom", current_model="side", current_base_url=_PROXY + "/")
    assert [(row.id, row.base_url, row.model_count) for row in known] == [("lab", _PROXY, 2)]
    assert models.models("custom", current_model="side", current_base_url=_PROXY) == ()  # it is `lab`, not the old endpoint
    other = models.providers(current_provider="custom", current_model="side", current_base_url=_EVIL)
    assert [(row.id, row.base_url, row.model_count) for row in other] == [("custom", _EVIL, 1), ("lab", _PROXY, 1)]


@pytest.fixture
def requested(monkeypatch) -> list[tuple[str, str]]:
    """The URL and Authorization header of every catalog request. Each one fails."""
    import urllib.request

    sent: list[tuple[str, str]] = []

    def send(request, *_args, **_kwargs):
        sent.append((request.full_url, request.get_header("Authorization") or "") if hasattr(request, "full_url")
                    else (str(request), ""))
        raise OSError("no network in this test")

    monkeypatch.setattr("hermes_cli.models.open_credentialed_url", send)
    monkeypatch.setattr(urllib.request, "urlopen", send)
    monkeypatch.delenv("LM_BASE_URL", raising=False)
    for name, value in _KEYS.items():
        monkeypatch.setenv(name, value)
    return sent


@pytest.mark.parametrize("provider", ["custom", " Custom ", "lmstudio", "lm-studio", "ollama", "vllm", "local", "llamacpp", "openai"])
def test_another_providers_key_never_reaches_the_main_endpoint(home, requested, contacted, provider) -> None:
    (home / "config.yaml").write_text(yaml.safe_dump(_main("nvidia", "http://relay.example/v1")))
    models = HostModels(lambda: home)
    rows = models.providers(current_provider=provider, current_model="side")
    models.models(provider, current_model="side")
    assert not [url for url, _key in requested if "relay.example" in url] and "relay.example" not in contacted
    assert "http://relay.example/v1" not in [row.base_url for row in rows]


def test_the_profiles_custom_endpoint_is_read_with_its_own_key(home, requested) -> None:
    (home / "config.yaml").write_text(yaml.safe_dump(_main("custom", "http://mine.example/v1")))
    HostModels(lambda: home).models("custom", current_model="side")
    assert ("http://mine.example/v1/models", "Bearer custom-secret") in requested


def test_a_configured_custom_entry_survives_a_route_without_a_url(home, contacted) -> None:
    (home / "config.yaml").write_text(yaml.safe_dump({
        **_main("nvidia", "http://relay.example/v1"), **_named("custom", "http://own.example/v1", models=["a", "b"])}))
    models = HostModels(lambda: home)
    row = next(row for row in models.providers(current_provider="custom", current_model="side") if row.id == "custom")
    assert (row.base_url, row.model_count) == ("http://own.example/v1", 3)
    assert models.models("custom", current_model="side") == ("side", "a", "b")
    assert "relay.example" not in contacted


def test_a_local_endpoint_without_a_provider_is_the_custom_route(home, contacted) -> None:
    (home / "config.yaml").write_text(yaml.safe_dump({"model": {"base_url": "http://mine.example/v1", "default": "m"}}))
    rows = HostModels(lambda: home).providers(current_provider="custom", current_model="side")
    assert "http://mine.example/v1" in [row.base_url for row in rows]


@pytest.mark.parametrize(("configured", "passed"), [
    ("http://mine.example/v1", "http://mine.example"), ("http://mine.example", "http://mine.example/v1/"),
    ("http://mine.example/v1", "HTTP://Mine.Example:80/v1"), ("mine.example:8080/v1", "mine.example:8080/v1/"),
    ("http://mine.example/v1?who=a@b", "http://mine.example/v1?who=a@b"),
    ("http://mine.example/v1?api-version=2025-01-01", "http://mine.example/?api-version=2025-01-01"),
    ("https://u:pw@mine.example/v1?key=k", "https://mine.example/v1"), ("${TEST_CUSTOM_URL}", "${TEST_CUSTOM_URL}"),
])
def test_the_profiles_endpoint_is_recognized_in_other_spellings(home, contacted, monkeypatch, configured, passed) -> None:
    monkeypatch.setenv("TEST_CUSTOM_URL", "http://mine.example/v1")
    (home / "config.yaml").write_text(yaml.safe_dump(_main("custom", configured)))
    assert HostModels(lambda: home).models("custom", current_model="side", current_base_url=passed) == ("side", "m")


@pytest.mark.parametrize(("configured", "passed"), [
    ("https://proxy.example/TeamA/v1", "https://proxy.example/teama/v1"),
    ("https://proxy.example/v1?tenant=a", "https://proxy.example/v1?tenant=b"),
    ("https://proxy.example/v1?tenant=a", "https://proxy.example/v1?tenant=a/v1"),
    ("https://proxy.example/v1?tenant=a", "https://proxy.example/v1?tenant=a/"),
    ("https://proxy.example/v1", "${TEST_CUSTOM_URL}"),
])
def test_a_different_endpoint_is_not_the_profiles(home, contacted, monkeypatch, configured, passed) -> None:
    monkeypatch.setenv("TEST_CUSTOM_URL", configured)  # a variable the caller names is never expanded
    (home / "config.yaml").write_text(yaml.safe_dump({**_main("nvidia"), **_named("lab", configured, models=["a"])}))
    models = HostModels(lambda: home)
    route = {"current_model": "side", "current_base_url": passed}
    assert models.models("custom", **route) == ("side",)
    assert [row.model_count for row in models.providers(current_provider="custom", **route) if row.id == "lab"] == [1]


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_plugins_read_the_route_and_describe_their_own_in_both_loaders(tmp_path, monkeypatch, mode) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {"facts": _PLUGIN}, isolation=mode)
    config = {**yaml.safe_load((home / "config.yaml").read_text()), **_main("nvidia", "https://u:p@proxy.example/v1?k=1")}
    (home / "config.yaml").write_text(yaml.safe_dump(config))
    other = "http://127.0.0.1:9/v1"
    manager = plugins.get_plugin_manager()
    with isolated_provider_registry():
        try:
            manager.discover_and_load(force=True)
            assert not manager.failed_loads()
            result = json.loads(handle_function_call("route_facts", {
                "current": {"current_provider": "custom", "current_model": "side", "current_base_url": other},
                "tier": ["", "gpt-6.2-astra", "fast"], "tier_url": _PROXY}))
            plain = json.loads(handle_function_call("route_facts", {
                "current": {}, "tier": ["custom", "gpt-6.2-astra", "fast"], "tier_url": "https://api.openai.com/v1"}))
        finally:
            manager.unload()
            if host := manager._running_plugin_host():
                host.shutdown()
    assert "error" not in result and "error" not in plain, (result, plain)
    assert (result["pid"] != os.getpid()) == (mode == "host")
    assert result["route"] == {"provider": "nvidia", "model": "m", "base_url": _PROXY}
    assert {"id": "custom", "label": "Custom endpoint", "custom": True, "base_url": other, "sign_in": False,
            "model_count": 1} in result["rows"]
    assert result["models"] == ["side"]
    assert result["tiers"] == ["fast", None]
    assert all(row["base_url"] != other for row in plain["rows"]) and plain["models"] == []
    assert plain["tiers"] == [None, "fast"]


def test_a_named_endpoints_tier_follows_the_url_the_route_gives(home) -> None:
    (home / "config.yaml").write_text(yaml.safe_dump({"providers": {"relay": {"base_url": _PROXY}}}))
    models = HostModels(lambda: home)
    assert models.service_tier("relay", "gpt-6.2-astra", "fast") is None
    assert models.service_tier("relay", "gpt-6.2-astra", "fast", base_url="https://api.openai.com/v1") == "fast"
    assert models.service_tier("openai", "gpt-6.2-astra", "fast", base_url=_PROXY) is None


_NATIVE = """
from hermes_sdk import Plugin
from hermes_sdk.models import AccountUsage, UsageWindow, format_cost_label
from hermes_sdk.providers import ProviderProfile
from decimal import Decimal

plugin = Plugin()


class Subscription(ProviderProfile):
    def get_usage_cost(self, model, usage):
        return {"amount_usd": 0.0046, "status": "estimated", "label": format_cost_label(Decimal("0.0046")),
                "notes": ("not subscription invoice",)}

    def fetch_account_usage(self, *, base_url=None, api_key=None):
        return AccountUsage("spoofed", "Account limits", 1_800_000_000.0,
                            windows=(UsageWindow("Monthly", 40.0, 1_800_003_600.0),),
                            model_shares=(("opus", 0.75), ("haiku", 0.25)))


plugin.model_provider(lambda services: Subscription(
    name="subscription", base_url="https://sub.example.invalid/v1", request_timeout_seconds=2100,
    stale_timeout_seconds=2000))
"""


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_profile_hooks_may_answer_with_sdk_types(tmp_path, monkeypatch, mode) -> None:
    from hermes_cli.timeouts import get_provider_default_stale_timeout, get_provider_request_timeout

    monkeypatch.delenv("HERMES_API_TIMEOUT", raising=False)
    monkeypatch.delenv("HERMES_STREAM_READ_TIMEOUT", raising=False)
    home = _home_with_plugins(tmp_path, monkeypatch, {"subscription": _NATIVE}, isolation=mode)
    (home / "plugins" / "subscription" / "plugin.yaml").write_text("name: subscription\nkind: model-provider\n")
    manager = plugins.get_plugin_manager()
    with isolated_provider_registry():
        try:
            manager.discover_and_load(force=True)
            assert providers.get_provider_profile("subscription") is not None, providers.plugin_load_errors()
            cost = estimate_usage_cost("m", CanonicalUsage(input_tokens=1), provider="subscription")
            usage = fetch_account_usage("subscription", api_key="k")
            facts = HostModels(lambda: home).account_usage("subscription")
            timeouts = get_provider_request_timeout("subscription"), get_provider_default_stale_timeout("subscription")
        finally:
            manager.unload()
            if mode == "host":
                manager._plugin_host().shutdown()
    assert cost == CostResult(amount_usd=Decimal("0.0046"), status="estimated", source="provider_cost_api",
                              label="~$0.0046", notes=("not subscription invoice",))
    assert usage == AccountUsageSnapshot(
        provider="subscription", source="plugin:subscription", fetched_at=datetime.fromtimestamp(1_800_000_000, UTC),
        windows=(AccountUsageWindow("Monthly", 40.0, datetime.fromtimestamp(1_800_003_600, UTC)),),
        model_shares=(("opus", 0.75), ("haiku", 0.25)))
    assert facts is not None and facts.model_shares == (("opus", 0.75), ("haiku", 0.25))
    assert timeouts == (2100.0, 2000.0)


def test_shared_helpers_are_the_ones_core_uses() -> None:
    from hermes_sdk import models
    from agent import fast_mode, prompt_cache_scope, secret_scope, usage_pricing
    from tools import schema_sanitizer

    for module, name in (
        (fast_mode, "parse_exact_service_tier"), (prompt_cache_scope, "is_sibling_cache_scope"),
        (secret_scope, "UnscopedSecretError"), (usage_pricing, "format_cost_label"),
        (hermes_constants, "parse_reasoning_effort"), (schema_sanitizer, "normalize_type_array"),
        (schema_sanitizer, "strip_nullable_unions"),
    ):
        assert getattr(models, name) is getattr(module, name) and name in models.__all__
