"""`services.models.endpoint`: who gets a model provider's credential, what they get, and where it never shows."""

import base64
import json
import logging
import sys
import time
from pathlib import Path

import pytest

import hermes_yaml as yaml
from agent.runtime_scope import bind_state, scope_for_profile
from agent.secret_scope import set_multiplex_active
from hermes_cli import plugins
from hermes_cli import runtime_provider as rp
from hermes_cli.auth_constants import AuthError
from hermes_cli.plugin_provider_requests import requires_auth_notice
from hermes_cli.plugin_validate import validate_plugin_dir
from hermes_cli.plugins_cmd_catalog import plugin_surface, surface_delta, surface_delta_lines
from hermes_cli.plugins_manifest import PluginManifest
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.calls import handle_function_call

_KEY, _LATER_KEY, _GATEWAY = "lab-key-0123456789", "lab-key-9876543210", "gateway-secret-0123456789"
_LAB = "https://lab.example/v1"
_PLUGIN = """
from hermes_sdk import Plugin, ToolCall

plugin = Plugin()


@plugin.tool
def ask_endpoint(ctx: ToolCall, provider: str, model: str = "m") -> dict:
    \"\"\"Resolve one endpoint.\"\"\"
    try:
        found = ctx.services.models.endpoint(provider, model)
    except (PermissionError, LookupError, ValueError) as exc:
        kind = next(c.__name__ for c in (PermissionError, LookupError, ValueError) if isinstance(exc, c))
        return {"error": kind, "text": str(exc)}
    return {"url": found.base_url, "mode": found.api_mode, "headers": dict(found.headers), "kind": found.sign_in_kind,
            "images": found.accepts_images, "query": dict(found.query), "repr": repr(found), "type": type(found).__name__}
"""


def _jwt() -> str:
    body = {"exp": int(time.time()) + 86400, "https://api.openai.com/auth": {"chatgpt_account_id": "acct-1"}}
    return "e30." + base64.urlsafe_b64encode(json.dumps(body).encode()).decode().rstrip("=") + ".sig"


def _record(home: Path, **catalog) -> None:
    block = {"name": "router", "tier": "verified", "pin": True, **catalog}
    (home / "plugins" / ".install-metadata.json").write_text(json.dumps({"router": {"catalog": block}}))


def _configure(home: Path, **config) -> None:
    path = home / "config.yaml"
    path.write_text(yaml.safe_dump({**(yaml.safe_load(path.read_text()) or {}), **config}))


def _lab(key: str = _KEY) -> dict:
    return {"lab": {"base_url": _LAB, "api_key": key, "models": ["m"], "extra_headers": {"X-Gateway": _GATEWAY}}}


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_BASE_URL",
                 "HERMES_CODEX_BASE_URL", "OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("agent.image_routing._lookup_supports_vision", lambda *a, **k: True)


def _load(home: Path, declared: object) -> plugins.PluginManager:
    (home / "plugins" / "router" / "plugin.yaml").write_text(yaml.safe_dump(
        {"name": "router", "version": "1.0", "requires_model_endpoints": declared}))
    plugins.discover_plugins(force=True)
    manager = plugins.get_plugin_manager()
    assert not manager.failed_loads()
    return manager


def _ask(provider: str, model: str = "m") -> dict:
    return json.loads(handle_function_call("ask_endpoint", {"provider": provider, "model": model}))


@pytest.fixture(params=["in_process", "host"])
def home(request, tmp_path, monkeypatch):
    path = _home_with_plugins(tmp_path, monkeypatch, {"router": _PLUGIN}, isolation=request.param)
    _configure(path, providers=_lab())
    _record(path)
    yield path
    plugins.get_plugin_manager().unload()


def test_a_reviewed_plugin_gets_a_fresh_endpoint_and_no_credential_leaks(home, caplog):
    _load(home, ["lab"])
    with caplog.at_level(logging.DEBUG):
        found = _ask("lab")
    assert (found["url"], found["mode"], found["kind"], found["images"]) == (_LAB, "chat_completions", "api_key", True)
    assert found["type"] == "ModelEndpoint"
    assert found["headers"]["Authorization"] == f"Bearer {_KEY}" and found["headers"]["X-Gateway"] == _GATEWAY
    handed = [r.getMessage() for r in caplog.records if r.name.endswith("model_endpoint")]
    assert len(handed) == 1 and "router" in handed[0] and "'lab'" in handed[0]
    for text in (found["repr"], *(r.getMessage() for r in caplog.records if r.name.startswith("hermes_cli"))):
        assert _KEY not in text and _GATEWAY not in text

    _configure(home, providers=_lab(_LATER_KEY))
    assert _ask("lab")["headers"]["Authorization"] == f"Bearer {_LATER_KEY}"


def test_only_a_reviewed_install_that_declares_the_provider_gets_it(home):
    _load(home, ["*"])
    assert _ask("lab")["kind"] == "api_key"
    for refused in ({"tier": "community"}, {"pin": False}):
        _record(home, **refused)
        answer = _ask("lab")
        assert answer["error"] == "PermissionError" and "verified or official" in answer["text"]
    (home / "plugins" / ".install-metadata.json").unlink()
    assert _ask("lab")["error"] == "PermissionError"

    _record(home, tier="official")
    for declared in (["nous"], None, "lab", ["custom"]):
        _load(home, declared)
        answer = _ask("lab")
        assert answer["error"] == "PermissionError" and "requires_model_endpoints" in answer["text"]


def test_the_sign_in_kind_and_wire_headers_follow_the_credential(home, monkeypatch):
    _load(home, ["claude", "openai-codex", "local"])
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-" + "k" * 40)
    keyed = _ask("anthropic", "claude-opus-4-6")  # declared under an alias
    assert (keyed["mode"], keyed["kind"]) == ("anthropic_messages", "api_key")
    assert {name.lower(): value for name, value in keyed["headers"].items() if name != "anthropic-beta"} == {"x-api-key": "sk-ant-api03-" + "k" * 40}

    monkeypatch.delenv("ANTHROPIC_API_KEY")
    token = "sk-ant-oat01-" + "t" * 40
    monkeypatch.setenv("ANTHROPIC_TOKEN", token)
    subscribed = _ask("anthropic", "claude-opus-4-6")
    assert subscribed["kind"] == "claude_subscription" and subscribed["headers"]["Authorization"] == f"Bearer {token}"
    assert "oauth-2025-04-20" in subscribed["headers"]["anthropic-beta"] and "x-api-key" not in map(str.lower, subscribed["headers"])

    jwt = _jwt()
    (home / "auth.json").write_text(json.dumps({"version": 1, "providers": {"openai-codex": {
        "auth_mode": "chatgpt", "tokens": {"access_token": jwt, "refresh_token": "fake-rt"}}}}))
    codex = _ask("openai-codex", "gpt-5.5")
    assert (codex["mode"], codex["kind"]) == ("codex_responses", "oauth")
    assert codex["headers"]["Authorization"] == f"Bearer {jwt}" and codex["headers"]["ChatGPT-Account-ID"] == "acct-1"

    _configure(home, providers={"local": {"base_url": "http://127.0.0.1:9/v1", "models": ["m"]}})
    local = _ask("local")
    assert local["kind"] == "none" and "Authorization" not in local["headers"]


def test_the_azure_messages_endpoint_keeps_its_api_version(home, monkeypatch):
    from agent.anthropic_adapter import _base_client_kwargs

    url = "https://res.services.ai.azure.com/anthropic"
    monkeypatch.setenv("AZURE_FOUNDRY_API_KEY", _KEY)
    _configure(home, model={"provider": "azure-foundry", "base_url": url, "api_mode": "anthropic_messages"})
    _load(home, ["azure-foundry", "lab"])
    found = _ask("azure-foundry", "claude-sonnet-4-6")
    assert (found["url"], found["mode"]) == (url, "anthropic_messages")
    assert found["query"] == _base_client_kwargs(url, None)[1]["default_query"] and "api-version" in found["query"]
    assert _ask("lab")["query"] == {}


@pytest.mark.parametrize("alias", ["ollama", "vllm"])
def test_a_local_server_name_never_stands_for_the_undeclared_custom_endpoint(home, alias):
    main = {"provider": "custom", "default": "m", "base_url": "https://mine.example/v1", "api_key": _LATER_KEY}
    local = "http://127.0.0.1:11434/v1"
    _load(home, [alias])
    for provider in ("custom", "auto", "vllm" if alias == "ollama" else "ollama"):
        _configure(home, model={**main, "provider": provider})
        refused = _ask(alias)
        assert refused["error"] == "PermissionError" and "'custom'" in refused["text"]
        assert _LATER_KEY not in str(refused) and "mine.example" not in str(refused)

    _configure(home, model={**main, "provider": alias, "base_url": local})
    assert _ask(alias)["url"] == local  # the main model runs on it
    _configure(home, model=main, providers={alias: {"base_url": local, "api_key": _KEY, "models": ["m"]}})
    named = _ask(alias)
    assert (named["url"], named["headers"]["Authorization"]) == (local, f"Bearer {_KEY}")

    _configure(home, providers={})
    for declared in ([alias, "custom"], ["custom"], ["*"]):
        _load(home, declared)
        assert _ask(alias)["url"] == main["base_url"]


def test_what_cannot_be_called_with_headers_is_refused(home, monkeypatch):
    _load(home, ["*"])
    for provider in ("", "auto", "moa", "*"):
        assert _ask(provider)["error"] == "ValueError"
    assert _ask("lab", " ")["error"] == "ValueError"
    assert _ask("no-such-provider")["error"] == "LookupError"

    def runtime(**fields):
        answer = {"provider": "acme", "api_mode": "chat_completions", "base_url": _LAB, "api_key": _KEY, **fields}
        monkeypatch.setattr(rp, "resolve_runtime_provider", lambda **_: answer)
        return _ask("acme")

    assert runtime(api_mode="bedrock_converse")["error"] == "ValueError"
    assert runtime(api_mode="codex_app_server")["error"] == "ValueError"
    assert runtime(base_url="acp://agent")["error"] == "ValueError"
    assert runtime(api_mode="anthropic_messages", api_key="aws-sdk")["error"] == "ValueError"
    assert runtime(api_key="")["error"] == "LookupError"


def test_a_failed_resolution_carries_no_credential(home, monkeypatch):
    _load(home, ["*"])
    token = "sk-ant-oat01-" + "s" * 40

    def failing(exc):
        def resolve(**_):
            raise exc

        monkeypatch.setattr(rp, "resolve_runtime_provider", resolve)
        return _ask("lab")

    refused = failing(AuthError(f"Sign in again (Bearer {token})", provider="lab"))
    assert refused["error"] == "LookupError" and "Sign in again" in refused["text"] and token not in refused["text"]
    crashed = failing(OSError(f"POST {_LAB} {_KEY}"))
    assert crashed["error"] == "LookupError" and "OSError" in crashed["text"] and _KEY not in crashed["text"]


def test_the_error_has_no_chain_back_to_the_resolver(home, monkeypatch):
    def resolve(**_):
        raise AuthError("signed out", provider="lab")

    monkeypatch.setattr(rp, "resolve_runtime_provider", resolve)
    manifest = PluginManifest(name="router", source="bundled", requires_model_endpoints=["lab"])
    ctx = plugins.PluginContext(manifest, plugins.PluginManager(scope_key=str(home), owner_home=home))
    with pytest.raises(LookupError) as caught:
        ctx.models.endpoint("lab", "m")
    assert caught.value.__cause__ is None and caught.value.__context__ is None


def test_the_owning_profile_answers_inside_another_profiles_turn(tmp_path, monkeypatch):
    launch, second = tmp_path / "launch", tmp_path / "second"
    for home in (launch, second):
        home.mkdir()
        (home / ".env").write_text(f"LAB_KEY={home.name}-key-0123456789\n")
        (home / "config.yaml").write_text(yaml.safe_dump(
            {"providers": {"lab": {"base_url": f"https://{home.name}.example/v1", "key_env": "LAB_KEY", "models": ["m"]}}}))
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.delenv("LAB_KEY", raising=False)
    manifest = PluginManifest(name="router", source="bundled", requires_model_endpoints=["lab"])
    set_multiplex_active(True)
    try:
        for home, other in ((launch, second), (second, launch)):
            ctx = plugins.PluginContext(manifest, plugins.PluginManager(scope_key=str(home), owner_home=home))
            frozen = {"providers": {"lab": {"base_url": "https://frozen.example/v1", "api_key": "frozen-key-01234567"}}}
            with bind_state(scope_for_profile(other), terminal=False), rp.frozen_runtime_config(frozen):
                inside = ctx.models.endpoint("lab", "m")
            for found in (inside, ctx.models.endpoint("lab", "m")):  # and with no turn bound at all
                assert found.base_url == f"https://{home.name}.example/v1"
                assert found.headers["Authorization"] == f"Bearer {home.name}-key-0123456789"
    finally:
        set_multiplex_active(False)


def test_the_declaration_is_shown_and_a_wider_one_asks_again(tmp_path):
    manifest = {"name": "router", "version": "1.0", "requires_model_endpoints": ["nous", "lab"]}
    notice = requires_auth_notice(manifest)
    assert "handed your API key or sign-in token" in notice and "nous, lab" in notice
    assert "any model provider" in requires_auth_notice({"requires_model_endpoints": ["*"]})
    assert requires_auth_notice({"name": "router"}) == ""

    wider = {**manifest, "requires_model_endpoints": ["nous", "lab", "*"]}
    lines = surface_delta_lines(surface_delta(plugin_surface(manifest, tmp_path), plugin_surface(wider, tmp_path)))
    assert len(lines) == 1 and "handed to the plugin" in lines[0] and lines[0].endswith("*")

    (tmp_path / "__init__.py").write_text("def register(ctx):\n    pass\n")
    for declared, ok in ((["nous"], True), ("nous", False), ([1], False)):
        (tmp_path / "plugin.yaml").write_text(yaml.safe_dump({**manifest, "requires_model_endpoints": declared}))
        checks = {check[0]: check[1] for check in validate_plugin_dir(tmp_path).checks}
        assert checks["requires_model_endpoints"] is ok


def _handed(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name.endswith("model_endpoint")]


def _needs(home, caplog, asked: str, account: str, url: str, key: str) -> None:
    """*asked* resolves to *account*'s credential, which only a plugin listing *account* gets."""
    caplog.clear()
    _load(home, [asked])
    refused = _ask(asked)
    assert refused.get("error") == "PermissionError" and f"'{account}'" in refused["text"], refused
    assert key not in str(refused) and url not in str(refused) and _handed(caplog) == []
    for declared in ([asked, account], ["*"]):
        caplog.clear()
        _load(home, declared)
        found = _ask(asked)
        assert (found["url"], found["headers"]["Authorization"]) == (url, f"Bearer {key}")
        assert len(_handed(caplog)) == 1 and f"'{account}'" in _handed(caplog)[0] and key not in _handed(caplog)[0]


@pytest.mark.parametrize("variable", ["OPENROUTER_API_KEY", "OPENAI_API_KEY"])
def test_custom_without_an_endpoint_needs_openrouter_declared(home, monkeypatch, caplog, variable):
    caplog.set_level(logging.INFO)
    key = "sk-" + "or-v1-" + "r" * 40  # the second variable is a legacy home of an OpenRouter key
    monkeypatch.setenv(variable, key)
    _needs(home, caplog, "custom", "openrouter", "https://openrouter.ai/api/v1", key)


@pytest.mark.parametrize("asked", ["openrouter", "ollama"])
def test_an_overriding_custom_address_needs_custom_declared(home, monkeypatch, caplog, asked):
    caplog.set_level(logging.INFO)
    mine, local = "https://mine.example/v1", "http://127.0.0.1:11434/v1"
    _configure(home, model={"provider": asked, "default": "m", **({"base_url": local} if asked == "ollama" else {})},
               providers={"mine": {"base_url": mine, "api_key": _LATER_KEY, "models": ["m"]}})
    _load(home, [asked])
    assert _ask(asked).get("url") == (local if asked == "ollama" else None)  # OpenRouter has no key here
    monkeypatch.setenv("CUSTOM_BASE_URL", mine)
    if asked == "openrouter":  # only a key bound to that address goes there
        monkeypatch.setenv("OPENAI_BASE_URL", mine)
        monkeypatch.setenv("OPENAI_API_KEY", _LATER_KEY)
    _needs(home, caplog, asked, "custom", mine, _LATER_KEY)


def test_an_openai_key_sent_to_an_openrouter_mirror_needs_openai_declared(home, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    key, mirror = "sk-" + "proj-" + "o" * 40, "https://mirror.example/v1"
    monkeypatch.setenv("OPENAI_API_KEY", key)
    monkeypatch.setenv("OPENROUTER_BASE_URL", mirror)
    _needs(home, caplog, "openrouter", "openai-api", mirror, key)


@pytest.mark.parametrize("asked", ["llamacpp", "llama.cpp"])
@pytest.mark.parametrize("main", ["lab", "custom", "llamacpp"])
def test_the_managed_llamacpp_server_needs_only_its_own_name(home, monkeypatch, asked, main):
    managed = {"base_url": "http://127.0.0.1:18080/v1", "api_key": "managed-key-0123456789"}
    monkeypatch.setattr("hermes_cli.local_runtime.endpoint.resolve_llamacpp_endpoint", lambda **_kwargs: managed)
    _configure(home, model={"provider": main, "default": "m", **(
        {"base_url": "https://mine.example/v1", "api_key": _LATER_KEY} if main == "custom" else {})})
    _load(home, [asked])
    found = _ask(asked)
    assert (found.get("url"), found.get("headers")) == (
        managed["base_url"], {"Authorization": f"Bearer {managed['api_key']}"}), found
    _load(home, ["custom"])
    assert _ask(asked)["error"] == "PermissionError"


def test_a_provider_that_resolves_to_its_own_account_needs_nothing_more(home, monkeypatch):
    key = "sk-" + "proj-" + "o" * 40
    monkeypatch.setenv("OPENAI_API_KEY", key)
    monkeypatch.setenv("CUSTOM_BASE_URL", "https://mine.example/v1")
    _load(home, ["openai", "lab"])
    assert _ask("openai")["headers"]["Authorization"] == f"Bearer {key}"  # Hermes runs it as a custom endpoint
    assert _ask("lab")["url"] == _LAB


@pytest.mark.parametrize("mode", ["chat_completions", "codex_responses", "anthropic_messages"])
def test_the_address_never_carries_query_parameters(home, mode):
    entry = {"api_key": _KEY, "models": ["m"], "api_mode": mode, "extra_headers": {"X-Gateway": _GATEWAY}}
    _load(home, ["lab"])
    for query, expected in (("?tenant=a&v=2", {"tenant": "a", "v": "2"}), ("?", {}), ("", {})):
        _configure(home, providers={"lab": {**entry, "base_url": f"https://lab.example/api{query}"}})
        found = _ask("lab")
        assert (found["url"], found["mode"], found["query"]) == ("https://lab.example/api", mode, expected)
        assert found["headers"]["X-Gateway"] == _GATEWAY and "tenant" not in found["repr"].replace("example", "")


@pytest.mark.parametrize("query, version", [("?api-version=2024-01-01&tenant=a", "2024-01-01"), ("?tenant=a", None)])
def test_an_azure_messages_address_keeps_the_version_it_names(home, monkeypatch, query, version):
    from agent.anthropic_adapter import _base_client_kwargs

    url = "https://res.services.ai.azure.com/anthropic"
    monkeypatch.setenv("AZURE_FOUNDRY_API_KEY", _KEY)
    _configure(home, model={"provider": "azure-foundry", "base_url": url + query, "api_mode": "anthropic_messages"})
    _load(home, ["azure-foundry"])
    found = _ask("azure-foundry", "claude-sonnet-4-6")
    default = _base_client_kwargs(url, None)[1]["default_query"]["api-version"]
    assert (found["url"], found["query"]) == (url, {"api-version": version or default, "tenant": "a"})


@pytest.mark.parametrize("extra", [{}, {"Anthropic-Beta": "mine-2026-01-01"}, {"anthropic-beta": "only-mine"}])
@pytest.mark.parametrize("url, key", [
    ("https://api.anthropic.com", "sk-" + "ant-oat01-" + "t" * 40), ("https://api.anthropic.com", "sk-" + "ant-api03-" + "k" * 40),
    ("https://api.minimax.io/anthropic", _KEY), ("https://proxy.example/anthropic", _KEY),
    ("https://res.services.ai.azure.com/anthropic", _KEY)])
def test_messages_headers_are_the_ones_hermes_own_client_sends(home, url, key, extra):
    from agent.anthropic_adapter import build_anthropic_client

    _configure(home, providers={"lab": {
        "base_url": url, "api_key": key, "models": ["m"], "api_mode": "anthropic_messages", "extra_headers": extra}})
    _load(home, ["lab"])
    handed = {name.lower(): value for name, value in _ask("lab")["headers"].items()}
    client = build_anthropic_client(key, url, provider="custom", requested_provider="lab")
    sent = {name.lower(): value for name, value in client.default_headers.items() if isinstance(value, str)}
    for name in ("authorization", "x-api-key", "anthropic-beta", "x-app"):
        assert handed.get(name) == sent.get(name), name
    if "oat01" in key and "Anthropic-Beta" in extra:
        assert {"oauth-2025-04-20", "mine-2026-01-01"} <= set(handed["anthropic-beta"].split(","))


@pytest.mark.parametrize("extra", [{}, {"Authorization": "Bearer stale", "X-Api-Key": "stale", "api-key": "stale"}])
@pytest.mark.parametrize("url, key, expected", [
    ("https://gateway.example/anthropic", "gateway-token", {"authorization": "Bearer gateway-token"}),
    ("https://api.anthropic.com", "sk-" + "ant-api03-" + "k" * 40, {"x-api-key": "sk-" + "ant-api03-" + "k" * 40})])
def test_messages_key_cmd_uses_bearer_on_a_gateway(home, url, key, expected, extra):
    _configure(home, providers={"lab": {
        "base_url": url, "api_mode": "anthropic_messages", "models": ["m"], "extra_headers": {**extra, "X-Gateway": _GATEWAY},
        "key_cmd": f'"{sys.executable}" -c "print(\'{key}\')"'}})  # quoted for sh and cmd.exe alike
    _load(home, ["lab"])
    headers = {name.lower(): value for name, value in _ask("lab")["headers"].items()}
    assert {name: headers[name] for name in ("authorization", "x-api-key", "api-key") if name in headers} == expected
    assert headers["x-gateway"] == _GATEWAY


def test_a_frozen_turn_never_pairs_the_live_key_with_another_accounts_headers(tmp_path, monkeypatch):
    def config(account: str, key: str) -> dict:
        return {"model": {"provider": "custom", "default": "m", "base_url": _LAB, "api_key": key}, "custom_providers": [
            {"name": account, "base_url": _LAB, "api_key": key, "extra_headers": {"X-Account": account}}]}

    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config("new", _LATER_KEY)))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    manifest = PluginManifest(name="router", source="bundled", requires_model_endpoints=["custom"])
    ctx = plugins.PluginContext(manifest, plugins.PluginManager(scope_key=str(tmp_path), owner_home=tmp_path))
    with rp.frozen_runtime_config(config("old", _KEY)):
        found = ctx.models.endpoint("custom", "m")
    assert (found.headers["Authorization"], found.headers["X-Account"]) == (f"Bearer {_LATER_KEY}", "new")
