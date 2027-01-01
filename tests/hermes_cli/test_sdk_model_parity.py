"""Price breakdowns, keyed price lookups, provider ids, speed tiers and lazy model helpers for SDK plugins."""

import json
import os
import subprocess
import sys
import threading
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_args

import pytest

import hermes_yaml as yaml
from agent.api_request_hooks import ApiRequestHooksMixin
from agent.auxiliary_hooks import _usage_summary
from agent.reasoning_effort import EFFORT_LADDER
from agent.usage_pricing import CanonicalUsage, CostResult, estimate_usage_cost, normalize_usage, with_served_service_tier
from hermes_cli import plugins
from hermes_cli.plugin_host_profiles import native_result, wire_result
from hermes_cli.plugin_sdk.delivery import SdkCallback
from hermes_cli.plugin_sdk.facts import HostModels, event_cost, usage_cost
from hermes_sdk import hooks
from hermes_sdk.models import ReasoningEffort, UsageCost, provider_http_client
from providers.model import cost_result
from tests._fixtures.provider_registry_isolation import isolated_provider_registry
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.calls import handle_function_call

_KEY = "pricing-key-1111"
_USAGE = {"input_tokens": 1000, "output_tokens": 100}

_PLUGIN = """
import os
from hermes_sdk import Plugin, ToolCall, hooks

plugin = Plugin()
COSTS = []


@plugin.on(hooks.model.request.finished)
def priced(ctx, event):
    COSTS.append(event.cost)


def tier(models, *route):
    try:
        return models.service_tier(*route)
    except ValueError as error:
        return str(error)


@plugin.tool
def model_parity(ctx: ToolCall):
    models = ctx.services.models
    return {
        "pid": os.getpid(),
        "costs": COSTS,
        "ids": [models.normalize_provider(name) for name in (" Claude ", "chatgpt", "ollama", "NoSuch", "")],
        "tiers": [tier(models, *route) for route in (
            ("anthropic", "claude-opus-5", "fast"), ("anthropic", "claude-opus-5", "ultrafast"),
            ("keyed", "claude-opus-5", "fast"), ("keyed", "m", "off"),
            ("anthropic", "claude-opus-5", "warp"), ("anthropic", "claude-opus-5", "auto"))],
        "efforts": list(models.efforts("no-such-provider", "m")),
    }
"""

_LOOKUP_PLUGIN = """
import os
from hermes_sdk import Plugin, ToolCall

plugin = Plugin()


@plugin.tool
def model_lookup(ctx: ToolCall, names: list[str], routes: list[list[str]], efforts: list[list[str]] | None = None):
    models = ctx.services.models
    return {
        "pid": os.getpid(),
        "ids": [models.normalize_provider(name) for name in names],
        "tiers": [models.service_tier(*route) for route in routes],
        "efforts": [list(models.efforts(*route)) for route in (efforts or ())],
    }
"""


class _KeyedEndpoint(BaseHTTPRequestHandler):
    """Lists prices per token only to a caller with the key, and records the credentials it was sent."""

    seen: list[str | None] = []

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        sent = self.headers.get("Authorization")
        self.seen.append(sent)
        if self.path != "/v1/models":
            self.send_error(404)
            return
        allowed = sent == f"Bearer {_KEY}"
        body = json.dumps({"object": "list", "data": [
            {"id": "m", "object": "model", "pricing": {"prompt": "0.000002", "completion": "0.000008"}},
        ]} if allowed else {"error": "key required"}).encode()
        self.send_response(200 if allowed else 401)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def keyed():
    _KeyedEndpoint.seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _KeyedEndpoint)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()


def _configure(home: Path, **config: object) -> None:
    path = home / "config.yaml"
    path.write_text(yaml.safe_dump({**(yaml.safe_load(path.read_text()) if path.exists() else {}), **config}))


def _home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **config: object) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    _configure(home, **config)
    return home


_PRICED: UsageCost = {"amount_usd": 0.0028, "status": "estimated", "label": "~$0.0028",
                      "breakdown": {"input": 0.002, "output": 0.0008}}


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_plugins_read_costs_ids_and_tiers_in_both_loaders(tmp_path, monkeypatch, keyed, mode) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {"parity": _PLUGIN}, isolation=mode)
    _configure(home, model={"provider": "keyed", "default": "m"}, providers={
        "keyed": {"base_url": keyed, "api_key": _KEY, "models": ["m"]},
        "ollama": {"base_url": "http://127.0.0.1:9/v1", "models": ["o"]}})
    manager = plugins.get_plugin_manager()
    with isolated_provider_registry():
        try:
            manager.discover_and_load(force=True)
            assert not manager.failed_loads()
            call = dict(
                session_id="s1", api_call_count=1, started_at=1.0, ended_at=2.0, api_duration=1.0, message_count=1,
                assistant_message={"role": "assistant", "content": "hi"}, assistant_content_chars=2,
                assistant_tool_call_count=0, usage=_USAGE)
            plugins.invoke_hook(
                "post_api_request", model="m", response_model="m", provider="keyed", base_url=keyed, **call)
            plugins.invoke_hook(
                "post_api_request", model="review", response_model="claude-opus-4-8", provider="moa",
                base_url="moa://local", moa_aggregator={"provider": "anthropic", "model": "claude-opus-4-8"}, **call)
            result = json.loads(handle_function_call("model_parity", {}))
        finally:
            manager.unload()
            if host := manager._running_plugin_host():
                host.shutdown()
    assert "error" not in result, result
    assert (result["pid"] != os.getpid()) == (mode == "host")
    aggregator = usage_cost("claude-opus-4-8", _USAGE, "anthropic", None)
    assert aggregator["amount_usd"]
    assert result["costs"] == [_PRICED, aggregator]
    assert _KEY not in json.dumps(result)
    assert result["ids"] == ["anthropic", "openai-codex", "ollama", "nosuch", ""]
    assert result["tiers"] == ["fast", None, None, "normal", "unknown service tier: warp", "unknown service tier: auto"]
    assert "ultra" in result["efforts"] and "persistent" not in result["efforts"]


_URL_VARIABLES = ("ANTHROPIC_BASE_URL", "OPENAI_BASE_URL", "HERMES_CODEX_BASE_URL", "XAI_BASE_URL",
                  "HERMES_XAI_BASE_URL", "CUSTOM_BASE_URL", "OPENROUTER_BASE_URL", "AWS_REGION", "AWS_DEFAULT_REGION")
_OPENAI, _PROXY = "https://api.openai.com/v1", "https://proxy.example/v1"


@pytest.fixture(params=["in_process", "host"])
def lookup(request, tmp_path, monkeypatch):
    """Ask a loaded plugin for provider ids and tiers under a given config and environment."""
    for name in _URL_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    home = _home_with_plugins(tmp_path, monkeypatch, {"lookup": _LOOKUP_PLUGIN}, isolation=request.param)
    base = yaml.safe_load((home / "config.yaml").read_text())
    manager = plugins.get_plugin_manager()

    def ask(config, names=(), routes=(), efforts=(), env=None):
        (home / "config.yaml").write_text(yaml.safe_dump({**base, **config}))
        with pytest.MonkeyPatch.context() as patch:
            for name, value in (env or {}).items():
                patch.setenv(name, value)
            result = json.loads(handle_function_call(
                "model_lookup", {
                    "names": list(names), "routes": [list(route) for route in routes],
                    "efforts": [list(route) for route in efforts],
                }))
        assert "error" not in result, result
        assert (result["pid"] != os.getpid()) == (request.param == "host")
        return result

    with isolated_provider_registry():
        try:
            manager.discover_and_load(force=True)
            assert not manager.failed_loads()
            yield ask
        finally:
            manager.unload()
            if host := manager._running_plugin_host():
                host.shutdown()


def test_a_configured_endpoint_keeps_its_name(lookup) -> None:
    aliases = ["ollama", "claude", "kimi", "chatgpt", "local"]
    legacy = {"custom_providers": [{"name": name, "base_url": f"https://{name}.example/v1"} for name in aliases]}
    assert lookup(legacy, [*aliases, " Claude ", "custom:claude", "grok"])["ids"] == [
        *aliases, "claude", "custom:claude", "xai"]
    named = {"providers": {"lab": {"name": "claude", "base_url": "https://lab.example/v1"},
                           "openai": {"base_url": _PROXY}, "ollama": {"models": ["o"]}}}
    assert lookup(named, ["claude", "lab", "openai", "ollama", "", "  "])["ids"] == [
        "claude", "lab", "openai", "custom", "", ""]
    assert lookup({}, aliases)["ids"] == ["custom", "anthropic", "kimi-coding", "openai-codex", "custom"]


def test_named_endpoints_offer_the_tiers_of_the_host_they_name(lookup) -> None:
    config = {
        "providers": {"myoai": {"base_url": _OPENAI}, "relay": {"base_url": _PROXY},
                      "anthropic": {"base_url": "https://proxy.example/anthropic"}},
        "custom_providers": [{"name": "legacy", "base_url": "https://us.api.openai.com/v1"},
                             {"name": "claude", "base_url": _OPENAI}],
    }
    names = ("myoai", "custom:myoai", "legacy", "custom:legacy", "claude", "relay", "custom:relay")
    routes = [*((name, "gpt-6.2-astra", "fast") for name in names), ("myoai", "gpt-6.2-astra", "ultrafast"),
              ("anthropic", "claude-opus-5", "fast")]
    assert lookup(config, routes=routes)["tiers"] == [*["fast"] * 5, None, None, "ultrafast", None]


def test_efforts_match_explicit_per_model_declarations(lookup) -> None:
    from agent.reasoning_effort import offered_effort_levels

    config = {
        "providers": {
            "relay-a": {
                "base_url": "http://127.0.0.1:8081/v1",
                "models": {"demo": {"reasoning_efforts": ["high", "low"]}, "off-only": {"reasoning_efforts": ["none"]}},
            },
            "relay-b": {
                "base_url": "http://127.0.0.1:8082/v1",
                "models": {"demo": {"reasoning_efforts": ["medium", "high"]}},
            },
        },
        "custom_providers": [
            {"name": "legacy-relay", "base_url": "http://127.0.0.1:8083/v1",
             "models": {"demo": {"reasoning_efforts": ["low", "xhigh"]}}},
        ],
    }
    routes = (
        ("relay-a", "demo"), ("custom:relay-a", "demo"), ("relay-b", "demo"),
        ("relay-a", "off-only"), ("legacy-relay", "demo"), ("unknown-xyz", "demo"),
    )
    got = lookup(config, efforts=routes)["efforts"]
    assert got[:5] == [["low", "high"], ["low", "high"], ["medium", "high"], [], ["low", "xhigh"]]
    assert got[:5] == [[lv for lv in offered_effort_levels(p, m) if lv != "none"] for p, m in routes[:5]]
    assert "ultra" in got[5] and "persistent" not in got[5]


_CLAUDE, _GPT, _GROK = ("claude-opus-5", "fast"), ("gpt-6.2-astra", "fast"), ("grok-4.6", "fast")
_MANTLE = ("openai.gpt-6.1-sol", "ultrafast")
_AZURE = "https://lab.services.ai.azure.com/anthropic"


def _main(provider: str, url: str) -> dict[str, object]:
    return {"model": {"provider": provider, "default": "m", "base_url": url}}


# (config, environment, provider, (model, tier), expected tier)
_ENDPOINTS = [
    ({"bedrock": {"region": "us-east-1"}}, {"AWS_REGION": "eu-west-1"}, "bedrock", _MANTLE, "ultrafast"),
    ({"bedrock": {"region": "us-east-1"}}, {}, "aws", _MANTLE, "ultrafast"),
    ({}, {"AWS_REGION": "us-east-1"}, "bedrock", _MANTLE, "ultrafast"),
    ({"bedrock": {"region": "eu-west-1"}}, {"AWS_REGION": "us-east-1"}, "bedrock", _MANTLE, None),
    ({"bedrock": {"region": "us-east-1"}}, {}, "bedrock", ("us.openai.gpt-6.1-sol", "ultrafast"), None),
    ({"bedrock": {"region": "us-east-1"}}, {}, "bedrock", ("openai.gpt-6.1-sol", "fast"), None),
    ({}, {}, "anthropic", _CLAUDE, "fast"),
    (_main("anthropic", "https://api.anthropic.com"), {}, "claude", _CLAUDE, "fast"),
    (_main("anthropic", _AZURE), {}, "anthropic", _CLAUDE, None),
    (_main("anthropic", _AZURE), {}, "claude", _CLAUDE, None),
    (_main("anthropic", "https://proxy.example/anthropic"), {}, "anthropic", _CLAUDE, None),
    ({}, {"ANTHROPIC_BASE_URL": "https://proxy.example/anthropic"}, "anthropic", _CLAUDE, None),
    # The runtime ignores another provider's URL, and one that does not speak the Messages protocol.
    (_main("openai-api", _PROXY), {}, "anthropic", _CLAUDE, "fast"),
    (_main("anthropic", _PROXY), {}, "anthropic", _CLAUDE, "fast"),
    ({}, {}, "openai", _GPT, "fast"),
    ({}, {"OPENAI_BASE_URL": _PROXY}, "openai", _GPT, None),
    ({}, {}, "openai-api", _GPT, "fast"),
    (_main("openai-api", _PROXY), {}, "openai-api", _GPT, None),
    (_main("openai-api", _PROXY), {"OPENAI_BASE_URL": "https://us.api.openai.com/v1"}, "openai-api", _GPT, "fast"),
    ({}, {"OPENAI_BASE_URL": _PROXY}, "openai-api", _GPT, None),
    ({}, {}, "openai-codex", _GPT, "fast"),
    ({}, {"HERMES_CODEX_BASE_URL": _PROXY}, "chatgpt", _GPT, None),
    (_main("openai-codex", _PROXY), {}, "openai-codex", _GPT, None),
    (_main("openai-codex", "https://openrouter.ai/api/v1"), {}, "openai-codex", _GPT, "fast"),
    ({}, {}, "xai", _GROK, "fast"),
    ({}, {"XAI_BASE_URL": _PROXY}, "grok", _GROK, None),
    (_main("xai", _PROXY), {}, "xai", _GROK, None),
    ({"model": {"default": {"provider": "anthropic", "model": "m"}, "base_url": _AZURE}}, {}, "anthropic", _CLAUDE, None),
    (_main("custom", _OPENAI), {}, "custom", _GPT, "fast"),
    (_main("custom", _PROXY), {}, "custom", _GPT, None),
    ({}, {}, "custom", _GPT, None),
    ({}, {}, "openrouter", _GPT, None),
]


def test_builtin_providers_offer_the_tiers_of_the_endpoint_in_use(lookup) -> None:
    for config, env, provider, (model, tier), expected in _ENDPOINTS:
        answer = lookup(config, routes=[(provider, model, tier)], env=env)["tiers"]
        assert answer == [expected], (config, env, provider, model)


@pytest.mark.parametrize(("config", "env", "provider", "choice", "expected"), [
    case for case in _ENDPOINTS if case[2] not in ("openai-codex", "chatgpt", "openrouter") and case[:3] != ({}, {}, "custom")])
def test_tiers_match_the_route_the_runtime_resolves(tmp_path, monkeypatch, config, env, provider, choice, expected) -> None:
    from agent.fast_mode import parse_service_tier
    from hermes_cli.models import resolve_fast_mode_overrides
    from hermes_cli.runtime_provider import resolve_runtime_provider

    home = _home(tmp_path, monkeypatch, **config)
    for name in _URL_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    keys = {name: "sk-test-key-000000000000" for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "XAI_API_KEY")}
    for name, value in {**keys, **env}.items():
        monkeypatch.setenv(name, value)
    model, tier = choice
    runtime = resolve_runtime_provider(requested=provider, target_model=model)
    served = resolve_fast_mode_overrides(
        model, provider=runtime["provider"], base_url=runtime["base_url"], tier=parse_service_tier(tier))
    assert (tier if served else None) == expected
    assert HostModels(lambda: home).service_tier(provider, model, tier) == expected


@pytest.mark.parametrize("default", [{}, {"default": ""}, {"default": "m"}])
def test_tiers_never_ask_a_local_server_for_its_model(lookup, keyed, default) -> None:
    for main in ("custom", "anthropic", "openai-codex", "xai"):
        config = {"model": {"provider": main, "base_url": keyed, **default}}
        lookup(config, routes=[("anthropic", *_CLAUDE), ("openai-codex", *_GPT), ("openai-api", *_GPT), ("xai", *_GROK),
                               ("custom", *_GPT), ("bedrock", *_MANTLE)])
    assert _KeyedEndpoint.seen == []


def test_a_served_profile_reads_its_own_endpoint_variables(tmp_path, monkeypatch) -> None:
    _home(tmp_path, monkeypatch)
    for name in _URL_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    served = tmp_path / "served"
    served.mkdir()
    models = HostModels(lambda: served)
    monkeypatch.setenv("HERMES_CODEX_BASE_URL", _PROXY)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://proxy.example/anthropic")
    assert models.service_tier("openai-codex", *_GPT) == "fast"
    assert models.service_tier("anthropic", *_CLAUDE) == "fast"
    (served / ".env").write_text(f"OPENAI_BASE_URL={_PROXY}\n")
    assert models.service_tier("openai", *_GPT) is None


@pytest.mark.parametrize("config", [
    {"model": {"provider": "custom", "default": "m", "base_url": "URL", "api_key": _KEY}},
    {"model": {"provider": "openrouter", "default": "x"}, "providers": {"keyed": {"base_url": "URL", "api_key": _KEY}}},
])
def test_prices_behind_a_key_use_the_key_configured_for_that_endpoint(tmp_path, monkeypatch, keyed, config) -> None:
    _home(tmp_path, monkeypatch, **json.loads(json.dumps(config).replace("URL", keyed)))
    provider = "keyed" if "providers" in config else "custom"
    payload = {"usage": _USAGE, "model": "m", "provider": provider, "base_url": keyed}
    assert event_cost(payload) == _PRICED
    # A completion names only its provider. Bare `custom` may have been served by any endpoint, so it has no price.
    completed = HostModels(lambda: tmp_path / ".hermes").usage_cost(provider, "m", _USAGE)
    assert completed == (_PRICED if provider == "keyed" else {"amount_usd": None, "status": "unknown", "label": "n/a"})


def test_a_configured_key_never_reaches_another_endpoint(tmp_path, monkeypatch, keyed) -> None:
    _home(tmp_path, monkeypatch, model={"provider": "custom", "default": "m", "base_url": "http://127.0.0.1:9/v1",
                                        "api_key": _KEY},
          providers={"other": {"base_url": "http://127.0.0.1:9/v2", "api_key": _KEY}})
    assert usage_cost("m", _USAGE, "custom", keyed) == {"amount_usd": None, "status": "unknown", "label": "n/a"}
    assert _KeyedEndpoint.seen and not any(_KEY in (sent or "") for sent in _KeyedEndpoint.seen)


def test_a_main_endpoint_with_a_minted_credential_gets_no_saved_key(tmp_path, monkeypatch, keyed) -> None:
    _home(tmp_path, monkeypatch, model={"provider": "azure-foundry", "default": "m", "base_url": keyed,
                                        "auth_mode": "entra_id"},
          providers={"twin": {"base_url": keyed, "api_key": _KEY}})
    assert usage_cost("m", _USAGE, "twin", keyed)["amount_usd"] is None
    assert not any(_KEY in (sent or "") for sent in _KeyedEndpoint.seen)


@pytest.mark.parametrize(("provider", "model", "reported"), [
    ("anthropic", "claude-opus-5-5", {"speed": "fast"}),
    ("openai", "gpt-6-astra", {"service_tier": "ultrafast"}),
])
@pytest.mark.parametrize("auxiliary", [False, True])
def test_a_call_is_priced_at_the_speed_that_served_it(provider, model, reported, auxiliary) -> None:
    native = provider == "anthropic" and not auxiliary  # auxiliary adapters translate usage to chat completions
    api_mode = "anthropic_messages" if native else "chat_completions"
    usage = _USAGE if native else {"prompt_tokens": 1000, "completion_tokens": 100}
    response = SimpleNamespace(
        usage={**usage, "speed": reported.get("speed"), "vendor_note": "PRIVATE"},
        service_tier=reported.get("service_tier"))
    agent = ApiRequestHooksMixin()
    agent.provider, agent.api_mode = provider, api_mode
    summary = _usage_summary(response) if auxiliary else agent._usage_summary_for_api_request_hook(response)
    # As session accounting prices the same response.
    counted = with_served_service_tier(normalize_usage(response.usage, api_mode=api_mode), response)
    booked = estimate_usage_cost(model, counted, provider=provider).amount_usd
    standard = estimate_usage_cost(model, CanonicalUsage(**_USAGE), provider=provider).amount_usd
    assert booked is not None and standard is not None and booked > standard

    events: list[Any] = []
    hook = hooks.model.auxiliary.finished if auxiliary else hooks.model.request.finished
    call = {"aux_task": "vision", "streaming": False, "retry_count": 0} if auxiliary else {
        "assistant_message": {"role": "assistant", "content": "hi"}}
    SdkCallback(lambda event, _session_id: events.append(event), hook)(
        session_id="s", model=model, provider=provider, api_call_count=1, started_at=1.0, ended_at=2.0,
        api_duration=1.0, message_count=1, assistant_content_chars=2, assistant_tool_call_count=0,
        usage=summary, **call)
    [event] = events
    assert event.cost["amount_usd"] == pytest.approx(float(booked))
    # Only what the provider reported reaches the plugin, never its whole usage object.
    assert {key: event.usage[key] for key in ("service_tier", "speed") if key in event.usage} == reported
    assert not {"raw_usage", "vendor_note"} & set(event.usage)


def test_breakdown_adds_up_and_merges_cache_write_tiers() -> None:
    usage = CanonicalUsage(input_tokens=1000, output_tokens=200, cache_read_tokens=5000, cache_write_tokens=3000,
                           reasoning_tokens=150, cache_write_by_ttl=(("1h", 1000),))
    cost = estimate_usage_cost("claude-sonnet-4-6", usage, provider="anthropic")
    parts = dict(cost.breakdown)
    # $3 input, $15 output, $0.30 read, $3.75 five-minute write and $6 one-hour write per million tokens.
    assert parts == {"input": Decimal("0.003"), "output": Decimal("0.003"), "cache_read": Decimal("0.0015"),
                     "cache_write": Decimal("0.0135")}
    assert sum(parts.values()) == cost.amount_usd
    assert estimate_usage_cost("gpt-6.1-sol", usage, provider="openai-codex").breakdown == ()


def test_a_provider_hooks_breakdown_is_checked_and_crosses_the_host_wire() -> None:
    priced: Any = {"amount_usd": 0.25, "status": "actual", "label": "$0.25"}
    assert cost_result(priced).breakdown == ()
    native = cost_result({**priced, "breakdown": {"input": 0.2, "request": 0.05}})
    assert isinstance(native, CostResult)
    assert native.breakdown == (("input", Decimal("0.2")), ("request", Decimal("0.05")))
    wire = json.loads(json.dumps(wire_result("get_usage_cost", native)))
    assert native_result("get_usage_cost", wire) == native
    with pytest.raises(ValueError, match="Unknown cost breakdown"):
        cost_result({**priced, "breakdown": {"reasoning": 0.1}})
    for bad in (-1, float("nan"), True, "0.1"):
        with pytest.raises(TypeError, match="breakdown"):
            cost_result({**priced, "breakdown": {"input": bad}})


def test_reasoning_effort_names_every_level_core_accepts() -> None:
    assert get_args(ReasoningEffort) == EFFORT_LADDER


def test_provider_http_client_applies_the_endpoints_tls_settings(tmp_path, monkeypatch) -> None:
    from agent import process_bootstrap

    _home(tmp_path, monkeypatch, providers={"lab": {"base_url": "https://lab.invalid/v1", "ssl_verify": False}})
    seen = []
    build = process_bootstrap.build_keepalive_http_client
    monkeypatch.setattr(process_bootstrap, "build_keepalive_http_client",
                        lambda url, verify: seen.append(verify) or build(url, verify=verify))
    for url in ("https://lab.invalid/v1", "https://elsewhere.invalid/v1"):
        with provider_http_client(url) as client:
            assert client.timeout.read is None
            shared_timeout = client.timeout
    assert seen[0] is False and seen[1] is not False
    monkeypatch.setattr(process_bootstrap, "build_keepalive_http_client", lambda url, verify: None)
    with provider_http_client("https://lab.invalid/v1") as client:
        assert client.timeout.read is None
        assert client.timeout == shared_timeout


def test_model_and_gemini_helpers_load_on_first_use_only(tmp_path) -> None:
    script = """
import importlib, sys
import hermes_sdk.gemini as gemini, hermes_sdk.models as models, hermes_sdk.testing
CORE = ("agent", "gateway", "hermes_cli", "providers", "tools", "persistence", "hermes_dir_acl", "httpx")
eager = [name for name in sys.modules if name.split(".")[0] in CORE]
assert not eager, eager
for module, exports in ((gemini, gemini._EXPORTS), (models, models._exports())):
    assert len(set(module.__all__)) == len(module.__all__)
    assert set(exports) <= set(module.__all__) <= set(dir(module))
    assert not hasattr(module, "NotARealExport")
    for name in module.__all__:
        value = getattr(module, name)
        if name in exports:
            assert value is getattr(importlib.import_module(exports[name]), name), name
assert set(gemini.__all__) == set(gemini._EXPORTS)
assert issubclass(models.OAuthLoginCancelled, models.AuthError)
assert gemini.gemini_version("google/gemini-3.8-flash") == (3, 8)
"""
    env = {**os.environ, "HERMES_HOME": str(tmp_path / "home")}
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
